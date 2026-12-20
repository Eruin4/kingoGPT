"""Caller function histories must preserve call/result identity before inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app


def call(call_id):
    return {'id': call_id, 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}


def assistant(*ids):
    return {'role': 'assistant', 'content': None, 'tool_calls': [call(i) for i in ids]}


def tool(call_id):
    return {'role': 'tool', 'tool_call_id': call_id, 'content': 'lookup result'}


def response_call(call_id):
    return {'type': 'function_call', 'call_id': call_id, 'name': 'lookup', 'arguments': '{}'}


def response_output(call_id):
    return {'type': 'function_call_output', 'call_id': call_id, 'output': 'lookup result'}


class Provider:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.prompts.append(prompt)
        if on_chunk:
            on_chunk('done')
        return 'done'


class ToolHistoryTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / 'responses.sqlite3'
        self.provider = Provider()
        self.client = self.enterContext(TestClient(create_app(
            settings=ServerSettings(response_store_path=self.path), provider=self.provider)))

    def post(self, route, **body):
        return self.client.post(route, json={'model': 'kingogpt', **body})

    def test_chat_rejects_orphan_wrong_duplicate_and_incomplete_results(self):
        cases = [
            ([tool('orphan')], 'messages.0.tool_call_id'),
            ([assistant('a'), tool('wrong')], 'messages.1.tool_call_id'),
            ([assistant('a'), tool('a'), tool('a')], 'messages.2.tool_call_id'),
            ([assistant('a', 'a'), tool('a')], 'messages.0.tool_calls.1.id'),
            ([assistant('a', 'b'), tool('a')], 'messages.0.tool_calls'),
            ([assistant('a'), {'role': 'user', 'content': 'next'}], 'messages.1'),
            ([assistant('a'), assistant('b'), tool('a'), tool('b')], 'messages.1'),
        ]
        for messages, param in cases:
            for stream in (False, True):
                with self.subTest(messages=messages, stream=stream):
                    response = self.post('/v1/chat/completions', messages=messages, stream=stream, store=True)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json()['error']['param'], param)
        self.assertEqual(self.provider.prompts, [])
        self.assertFalse(self.path.exists())

    def test_chat_parallel_results_can_arrive_in_any_order_and_continue(self):
        messages = [{'role': 'user', 'content': 'lookup both'}, assistant('a', 'b'),
                    tool('b'), tool('a'), {'role': 'assistant', 'content': 'previous summary'},
                    {'role': 'user', 'content': 'lookup again'}, assistant('a'), tool('a')]
        response = self.post('/v1/chat/completions', messages=messages)
        self.assertEqual(response.status_code, 200, response.text)
        prompt = self.provider.prompts[0]
        self.assertLess(prompt.index('TOOL RESULT b'), prompt.index('TOOL RESULT a'))
        self.assertEqual(prompt.count('TOOL RESULT a'), 2)

    def test_invalid_history_never_downloads_images(self):
        messages = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'https://example.com/image.png'}}]}, tool('orphan')]
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as download:
            response = self.post('/v1/chat/completions', messages=messages)
        self.assertEqual(response.status_code, 400)
        download.assert_not_awaited()
        self.assertEqual(self.provider.prompts, [])

    def test_responses_rejects_unknown_forward_duplicate_and_reused_ids(self):
        cases = [
            ([response_output('orphan')], 'input.0.call_id'),
            ([response_output('a'), response_call('a')], 'input.0.call_id'),
            ([response_call('a'), response_output('wrong')], 'input.1.call_id'),
            ([response_call('a'), response_output('a'), response_output('a')], 'input.2.call_id'),
            ([response_call('a'), response_call('a')], 'input.1.call_id'),
            ([response_call('a'), response_output('a'), response_call('a')], 'input.2.call_id'),
        ]
        for items, param in cases:
            for stream in (False, True):
                with self.subTest(items=items, stream=stream):
                    response = self.post('/v1/responses', input=items, stream=stream)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json()['error']['param'], param)
        self.assertEqual(self.provider.prompts, [])
        self.assertFalse(self.path.exists())

    def test_responses_parallel_items_and_delayed_results_keep_their_grammar(self):
        items = [response_call('a'), response_call('b'), response_output('b'),
                 {'role': 'user', 'content': 'some independent context'}, response_output('a')]
        response = self.post('/v1/responses', input=items, store=False)
        self.assertEqual(response.status_code, 200, response.text)
        prompt = self.provider.prompts[0]
        self.assertIn('some independent context', prompt)
        self.assertLess(prompt.index('TOOL RESULT b'), prompt.index('TOOL RESULT a'))

    def test_responses_pending_calls_survive_stored_turns_and_resolve_once(self):
        first = self.post('/v1/responses', input=[{**response_call('a'), 'async': True}, {**response_call('b'), 'async': True}]).json()
        second = self.post('/v1/responses', previous_response_id=first['id'], input=[response_output('b')])
        self.assertEqual(second.status_code, 200, second.text)
        second = second.json()
        bad = self.post('/v1/responses', previous_response_id=second['id'], input=[response_output('b')])
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()['error']['param'], 'input.0.call_id')
        third = self.post('/v1/responses', previous_response_id=second['id'], input=[response_output('a')])
        self.assertEqual(third.status_code, 200, third.text)
        self.assertEqual(len(self.provider.prompts), 3)
        self.assertIn('TOOL RESULT a', self.provider.prompts[-1])
        self.assertIn('TOOL RESULT b', self.provider.prompts[-1])
        records = self.client.get('/v1/responses/' + third.json()['id'] + '/input_items', params={'order': 'asc'}).json()['data']
        self.assertEqual([item['call_id'] for item in records if item['type'] == 'function_call_output'], ['b', 'a'])

    def test_responses_sibling_call_is_not_visible_to_another_branch(self):
        parent = self.post('/v1/responses', input='parent').json()
        branch = self.post('/v1/responses', previous_response_id=parent['id'], input=[{**response_call('branch-call'), 'async': True}]).json()
        bad = self.post('/v1/responses', previous_response_id=parent['id'], input=[response_output('branch-call')])
        self.assertEqual(bad.status_code, 400)
        valid = self.post('/v1/responses', previous_response_id=branch['id'], input=[response_output('branch-call')])
        self.assertEqual(valid.status_code, 200, valid.text)
        self.assertEqual(len(self.provider.prompts), 3)

    def test_generated_function_calls_accept_only_the_returned_id(self):
        self.provider.complete = lambda *args, **kwargs: json.dumps({'type': 'tool_call', 'name': 'lookup', 'arguments': {}})
        tools = [{'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}]
        # Use the real decision parser/output conversion, not a manually stored record.
        first = self.post('/v1/responses', input='lookup', tools=tools, tool_choice='required')
        self.assertEqual(first.status_code, 200, first.text)
        first = first.json()
        actual = first['output'][0]['call_id']
        self.provider.complete = Provider().complete
        wrong = self.post('/v1/responses', previous_response_id=first['id'], input=[response_output('different')])
        self.assertEqual(wrong.status_code, 400)
        valid = self.post('/v1/responses', previous_response_id=first['id'], input=[response_output(actual)])
        self.assertEqual(valid.status_code, 200, valid.text)


if __name__ == '__main__':
    unittest.main()
