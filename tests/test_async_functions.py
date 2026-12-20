"""Async function semantics are caller-owned and validated before publication."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app


def function(name='lookup', asynchronous=True):
    return {'type': 'function', 'name': name, 'async': asynchronous,
            'parameters': {'type': 'object', 'properties': {'key': {'type': 'string'}},
                           'required': ['key'], 'additionalProperties': False}}


def decision(answer='Independent result: 42', **extra):
    return json.dumps({'operation': 'op_1', 'parameters': {'key': 'sample'}, 'answer': answer, **extra})


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


class Provider:
    def __init__(self):
        self.answer = decision()
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append((prompt, instruction))
        if on_chunk:
            on_chunk(self.answer)
        return self.answer


class AsyncFunctionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'responses.sqlite3'
        self.provider = Provider()
        self.settings = ServerSettings(response_store_path=self.path, tool_attempts=1, upstream_mode='playground')
        self.client = self.enterContext(TestClient(create_app(settings=self.settings, provider=self.provider)))

    def post(self, **kwargs):
        return self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': 'lookup and calculate 6*7',
                                                      'tools': [function()], **kwargs})

    def test_call_and_independent_answer_are_both_returned_and_stored(self):
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        call, message = payload['output']
        self.assertIs(call['async'], True)
        self.assertEqual(json.loads(call['arguments']), {'key': 'sample'})
        self.assertEqual(message['content'][0]['text'], 'Independent result: 42')
        self.assertNotEqual(call['id'], message['id'])
        self.assertEqual(self.client.get('/v1/responses/' + payload['id']).json()['output'], payload['output'])
        prompt, instruction = self.provider.calls[0]
        self.assertIn('Execution: ASYNC', prompt)
        self.assertIn('independent', instruction)

    def test_stream_preserves_mixed_output_indices_ids_and_completed_items(self):
        result = events(self.post(stream=True))
        self.assertEqual([e['sequence_number'] for e in result], list(range(len(result))))
        added = [e for e in result if e['type'] == 'response.output_item.added']
        done = [e for e in result if e['type'] == 'response.output_item.done']
        self.assertEqual([e['output_index'] for e in added], [0, 1])
        self.assertIs(added[0]['item']['async'], True)
        self.assertEqual(added[0]['item']['arguments'], '')
        self.assertEqual(added[1]['item']['content'], [])
        self.assertEqual([e['item']['id'] for e in added], [e['item']['id'] for e in done])
        completed = result[-1]['response']
        self.assertEqual([e['item'] for e in done], completed['output'])
        deltas = [e for e in result if e['type'] == 'response.output_text.delta']
        self.assertEqual([(e['output_index'], e['delta']) for e in deltas], [(1, 'Independent result: 42')])
        self.assertEqual(self.client.get('/v1/responses/' + completed['id']).json()['output'], completed['output'])

    def test_invalid_async_and_programmatic_options_fail_before_download_or_inference(self):
        image = [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://example.com/photo.png'}]}]
        bad_tools = [function(asynchronous=value) for value in ('true', 1, None, [], {})]
        bad_tools += [{**function(), 'allowed_callers': ['code_interpreter']}, {**function(), 'defer_loading': True}]
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as download:
            for tool in bad_tools:
                for stream in (False, True):
                    with self.subTest(tool=tool, stream=stream):
                        response = self.post(tools=[tool], input=image, stream=stream)
                        self.assertEqual(response.status_code, 400, response.text)
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_sync_call_cannot_be_upgraded_by_model_metadata(self):
        self.provider.answer = decision(**{'async': True})
        for tools in ([function(asynchronous=False)], [{k: v for k, v in function().items() if k != 'async'}]):
            response = self.post(tools=tools, store=False)
            self.assertEqual(response.status_code, 502, response.text)
        self.assertFalse(self.path.exists())

    def test_valid_sync_call_without_answer_retains_ordinary_shape(self):
        self.provider.answer = json.dumps({'operation': 'op_1', 'parameters': {'key': 'x'}})
        result = self.post(tools=[function(asynchronous=False)], store=False).json()
        self.assertEqual(len(result['output']), 1)
        self.assertNotIn('async', result['output'][0])

    def test_invalid_call_or_independent_answer_publishes_no_call_and_stores_nothing(self):
        for answer in (decision(answer=''), decision(answer=42),
                       json.dumps({'operation': 'op_1', 'parameters': {'key': 1}, 'answer': '42'}),
                       json.dumps({'operations': [{'operation': 'op_1', 'parameters': {'key': 'x'}},
                                                  {'operation': 'op_2', 'parameters': {'key': 'y'}}], 'answer': '42'})):
            self.provider.answer = answer
            response = self.post(stream=True, tools=[function(), function('sync', False)])
            result = events(response)
            self.assertFalse(any(e['type'] in ('response.output_item.added', 'response.completed') for e in result))
            self.assertEqual(result[-1]['type'], 'error')
        self.assertFalse(self.path.exists())

    def test_independent_answer_must_satisfy_requested_json_schema(self):
        text = {'format': {'type': 'json_schema', 'name': 'calculation', 'strict': True,
                          'schema': {'type': 'object', 'properties': {'result': {'type': 'integer'}},
                                     'required': ['result'], 'additionalProperties': False}}}
        self.provider.answer = decision(answer='{"result":"wrong"}')
        self.assertEqual(self.post(text=text).status_code, 502)
        self.assertFalse(self.path.exists())
        self.provider.answer = decision(answer='{"result":42}')
        response = self.post(text=text)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(json.loads(response.json()['output'][1]['content'][0]['text']), {'result': 42})

    def test_pending_async_survives_restart_independent_turn_then_late_result(self):
        first = self.post().json()
        call_id = first['output'][0]['call_id']
        # A second app/connection observes durable state rather than in-memory history.
        self.provider.answer = 'Independent follow-up: 81'
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted:
            second = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': first['id'],
                                                          'input': 'calculate 9*9; the lookup is still pending'})
            self.assertEqual(second.status_code, 200, second.text)
            self.assertIn(call_id, self.provider.calls[-1][1])
            self.assertIn('have not arrived', self.provider.calls[-1][1])
            self.provider.answer = 'Actual lookup result: 73'
            output = {'type': 'function_call_output', 'call_id': call_id, 'output': '73'}
            third = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': second.json()['id'], 'input': [output]})
            self.assertEqual(third.status_code, 200, third.text)
            self.assertIn('TOOL RESULT ' + call_id, self.provider.calls[-1][0])
            self.assertNotIn('Unresolved ASYNC', self.provider.calls[-1][1])
            duplicate = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': third.json()['id'], 'input': [output]})
            self.assertEqual(duplicate.status_code, 400)
        self.assertEqual(len(self.provider.calls), 3)

    def test_only_async_calls_may_remain_pending_in_a_mixed_history(self):
        calls = [{'type': 'function_call', 'call_id': name, 'name': 'lookup', 'arguments': '{}', 'async': asynchronous}
                 for name, asynchronous in [('background', True), ('normal', False)]]
        self.provider.answer = 'Independent continuation'
        bad = self.post(tools=[], input=calls)
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.provider.calls, [])
        good = self.post(tools=[], input=[*calls, {'type': 'function_call_output', 'call_id': 'normal', 'output': 'done'}])
        self.assertEqual(good.status_code, 200, good.text)
        self.assertIn('background', self.provider.calls[0][1])
        self.assertNotIn('normal', self.provider.calls[0][1])

    def test_sync_generated_call_requires_result_before_a_new_request(self):
        self.provider.answer = json.dumps({'operation': 'op_1', 'parameters': {'key': 'x'}})
        first = self.post(tools=[function(asynchronous=False)]).json()
        response = self.post(previous_response_id=first['id'], input='independent question', tools=[])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(self.provider.calls), 1)

    def test_parallel_async_batch_obeys_parallel_flag_atomically(self):
        self.provider.answer = json.dumps({'operations': [{'operation': 'op_1', 'parameters': {'key': 'a'}},
                                                         {'operation': 'op_1', 'parameters': {'key': 'b'}}], 'answer': '42'})
        failed = events(self.post(parallel_tool_calls=False, stream=True))
        self.assertEqual(failed[-1]['type'], 'error')
        self.assertFalse(any(e['type'] == 'response.output_item.added' for e in failed))
        good = self.post().json()['output']
        self.assertEqual([item['type'] for item in good], ['function_call', 'function_call', 'message'])
        self.assertEqual(len({item['call_id'] for item in good[:2]}), 2)
        self.assertTrue(all(item['async'] for item in good[:2]))

    def test_async_input_flag_is_strict_and_not_valid_on_result_items(self):
        call = {'type': 'function_call', 'call_id': 'a', 'name': 'lookup', 'arguments': '{}'}
        for value in ('true', 1, None):
            response = self.post(input=[{**call, 'async': value}], tools=[])
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()['error']['param'], 'input.0.async')
        response = self.post(input=[{**call, 'async': True}, {'type': 'function_call_output', 'call_id': 'a', 'output': 'x', 'async': True}], tools=[])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.provider.calls, [])

    def test_chat_rejects_responses_only_async_definition(self):
        tool = function()
        response = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': [{'role': 'user', 'content': 'hello'}],
                                   'tools': [{'type': 'function', 'function': {k: v for k, v in tool.items() if k != 'type'}}]})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['code'], 'unsupported_parameter')
        self.assertEqual(self.provider.calls, [])
