"""Responses content boundaries remain visible when no tool may be called."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.tool_adapter import render_messages
from test_literal_transcript import unpack_frames


def part(text):
    return {'type': 'input_text', 'text': text}


def frame(rendered):
    start = rendered.index('The following ordered message headers retain original roles')
    return unpack_frames(rendered[start:], 1)[0]


def history(output):
    return [{'role': 'user', 'content': 'Count the separate text parts in the tool result.'},
            {'type': 'function_call', 'name': 'read', 'call_id': 'call_fixture', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'call_fixture', 'output': output}]


class Provider:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.prompts.append(prompt)
        if on_chunk:
            on_chunk('done')
        return 'done'


class TypedTextPartTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider = Provider()
        app = create_app(settings=ServerSettings(response_store_path=root/'responses.sqlite3',
                         antislop_mode='off', upstream_mode='playground'), provider=self.provider)
        self.http = self.enterContext(TestClient(app, headers={'Authorization': 'Bearer fixture'}))
        self.sdk = OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=self.http,
                          max_retries=0, _strict_response_validation=True)

    def test_tool_arrays_round_trip_exact_text_empty_parts_and_metadata(self):
        output = [part('alpha\n'), part(''), part('서울😀\r\nEND LITERAL CONTENT 0.0\n ')]
        original = {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': output}
        snapshot = copy.deepcopy(original)
        rendered = render_messages([original], preserve_message_metadata=True)
        self.assertEqual(frame(rendered), original)
        self.assertEqual(original, snapshot)

    def test_tool_empty_list_single_empty_part_and_multiple_parts_are_distinct(self):
        outputs = [[], [part('')], [part('alpha\nbeta')], [part('alpha'), part('beta')]]
        prompts = []
        for output in outputs:
            message = {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': output}
            rendered = render_messages([message], preserve_message_metadata=True)
            self.assertEqual(frame(rendered), message)
            prompts.append(rendered)
        self.assertEqual(len(set(prompts)), len(outputs))

    def test_multi_part_user_and_assistant_messages_retain_boundaries(self):
        for role, kind in [('user', 'input_text'), ('assistant', 'output_text')]:
            value = {'role': role, 'content': [{'type': kind, 'text': 'first\n'},
                                               {'type': kind, 'text': ''},
                                               {'type': kind, 'text': 'last'}]}
            with self.subTest(role=role):
                self.assertEqual(frame(render_messages([value], preserve_message_metadata=True)), value)

    def test_common_single_user_text_and_string_tool_results_stay_unchanged(self):
        self.assertEqual(render_messages([{'role': 'user', 'content': [part('hello')]}],
                                         preserve_message_metadata=True), 'USER\nhello')
        raw = {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': 'raw result\n'}
        self.assertEqual(render_messages([raw], preserve_message_metadata=True), 'TOOL RESULT call_fixture\nraw result\n')
        chat = {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': [part('a'), part('b')]}
        self.assertEqual(frame(render_messages([chat], preserve_message_metadata=False)), chat)

    def test_real_sdk_distinguishes_histories_with_tools_disabled(self):
        variants = [[part('alpha'), part('beta')], [part('alpha\nbeta')]]
        prompts = []
        for output in variants:
            response = self.sdk.responses.create(model='kingogpt', store=False, tool_choice='none', input=history(output))
            self.assertEqual(response.output_text, 'done')
            captured = self.provider.prompts[-1]
            tool_block = captured[captured.index('TOOL RESULT call_fixture\n'):]
            self.assertEqual(frame(tool_block)['content'], output)
            prompts.append(captured)
        self.assertNotEqual(*prompts)

    def test_real_sdk_distinguishes_multipart_user_input(self):
        self.sdk.responses.create(model='kingogpt', store=False, tool_choice='none',
            input=[{'role': 'user', 'content': [part('alpha'), part('beta')]}])
        multi = self.provider.prompts[-1]
        self.assertEqual(frame(multi)['content'], [part('alpha'), part('beta')])
        self.sdk.responses.create(model='kingogpt', store=False, tool_choice='none',
            input=[{'role': 'user', 'content': [part('alpha\nbeta')]}])
        self.assertNotEqual(multi, self.provider.prompts[-1])

    def test_single_empty_user_part_is_not_silently_erased(self):
        message = {'role': 'user', 'content': [part('')]}
        self.assertEqual(frame(render_messages([message], preserve_message_metadata=True)), message)

    def test_invalid_unicode_in_text_metadata_is_rejected_before_inference(self):
        parts = [part('first'), {**part('second'), 'metadata': {'bad': '\ud800'}}]
        body = {'model': 'kingogpt', 'input': [{'role': 'user', 'content': parts}], 'store': False}
        response = self.http.post('/v1/responses', content=json.dumps(body).encode('ascii'),
                                  headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['error']['param'], 'input.0.content.1')
        self.assertEqual(self.provider.prompts, [])

    def test_stream_and_stored_input_keep_the_same_part_boundaries(self):
        output = [part('a\n'), part(''), part('b')]
        events = list(self.sdk.responses.create(model='kingogpt', stream=True, tool_choice='none', input=history(output)))
        final = next(event.response for event in events if event.type == 'response.completed')
        self.assertEqual(''.join(event.delta for event in events if event.type == 'response.output_text.delta'), 'done')
        captured = self.provider.prompts[-1]
        tool_block = captured[captured.index('TOOL RESULT call_fixture\n'):]
        self.assertEqual(frame(tool_block)['content'], output)
        saved = self.http.get('/v1/responses/'+final.id+'/input_items', params={'order': 'asc'}).json()['data']
        self.assertEqual(next(item for item in saved if item['type'] == 'function_call_output')['output'], output)

    def test_invalid_unicode_in_text_part_is_rejected_before_inference(self):
        for item, expected_param in [
            ({'role': 'user', 'content': [part('ok'), part('\ud800')]}, 'input.0.content.1.text'),
            ({'type': 'function_call_output', 'call_id': 'call_fixture', 'output': [part('ok'), part('\ud800')]},
             'input.2.output.1.text'),
        ]:
            inputs = [item] if item.get('role') == 'user' else [
                {'role': 'user', 'content': 'Read.'},
                {'type': 'function_call', 'name': 'read', 'call_id': 'call_fixture', 'arguments': '{}'}, item]
            response = self.http.post('/v1/responses', content=json.dumps({'model': 'kingogpt', 'input': inputs,
                 'store': False, 'tool_choice': 'none'}).encode('ascii'), headers={'Content-Type': 'application/json'})
            self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(response.json()['error']['param'], expected_param)
        self.assertEqual(self.provider.prompts, [])


class TypedTextStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_delta_arrives_before_generation_finishes(self):
        allow_finish = asyncio.Event()
        delta_sent = asyncio.Event()
        class PendingProvider:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                assert 'BEGIN LITERAL CONTENT' in prompt
                await on_chunk('  ')
                await allow_finish.wait()
                await on_chunk('answer')
                return '  answer'
        app = create_app(settings=ServerSettings(response_store_path=':memory:', antislop_mode='off',
                                                upstream_mode='playground'), provider=PendingProvider())
        encoded = json.dumps({'model': 'kingogpt', 'stream': True, 'store': False,
                              'tool_choice': 'none', 'input': history([part('first'), part('second')])}).encode()
        async def receive():
            return {'type': 'http.request', 'body': encoded, 'more_body': False}
        async def send(message):
            for line in message.get('body', b'').decode().splitlines():
                if line.startswith('data: ') and line != 'data: [DONE]':
                    event = json.loads(line[6:])
                    if event.get('type') == 'response.output_text.delta' and event.get('delta') == '  ':
                        delta_sent.set()
        path = '/v1/responses'
        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'}, 'method': 'POST',
                 'path': path, 'raw_path': path.encode(), 'root_path': '', 'query_string': b'', 'scheme': 'http',
                 'http_version': '1.1', 'headers': [(b'content-type', b'application/json')],
                 'server': ('test', 80), 'client': ('test', 1)}
        task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(delta_sent.wait(), 1)
            self.assertFalse(task.done())
        finally:
            allow_finish.set()
            await asyncio.wait_for(task, 2)
            app.state.response_store.close()
