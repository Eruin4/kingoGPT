"""Chat input parts and prior refusals remain distinguishable to the model."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from openai import OpenAI

from kingogpt.openai_server import ServerSettings, create_app
from test_openai_server import FakeProvider
from test_typed_text_parts import frame


def part(text):
    return {'type': 'text', 'text': text}


def tool_history(content):
    return [
        {'role': 'user', 'content': 'Continue using the supplied result.'},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call_fixture', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': content},
    ]


class ChatContentPartsTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider = FakeProvider('42', chunks=['4', '2'])
        settings = ServerSettings(response_store_path=root / 'responses.sqlite3',
                                  antislop_mode='off', upstream_mode='playground')
        self.http = self.enterContext(TestClient(create_app(settings=settings, provider=self.provider),
                                                 headers={'Authorization': 'Bearer fixture'}))
        self.sdk = OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=self.http,
                          max_retries=0, _strict_response_validation=True)

    def test_sdk_keeps_user_and_tool_part_boundaries_and_stored_inputs(self):
        variants = [[part('alpha\nbeta')], [part('alpha'), part('beta')],
                    [part('alpha'), part(''), part('beta')]]
        for role in ('user', 'tool'):
            prompts = []
            for parts in variants:
                messages = ([{'role': 'user', 'content': parts}] if role == 'user' else tool_history(parts))
                result = self.sdk.chat.completions.create(model='kingogpt', messages=messages,
                                                          tool_choice='none', store=True)
                self.assertEqual(result.choices[0].message.content, '42')
                prompt = self.provider.calls[-1]['prompt']
                prompts.append(prompt)
                if role == 'tool' or len(parts) > 1:
                    marker = 'TOOL RESULT call_fixture\n' if role == 'tool' else 'USER\n'
                    restored = frame(prompt[prompt.index(marker):])
                    self.assertEqual(restored['role'], role)
                    self.assertEqual(restored['content'], parts)
                    if role == 'tool':
                        self.assertEqual(restored['tool_call_id'], 'call_fixture')
                stored = self.http.get('/v1/chat/completions/' + result.id + '/messages').json()['data']
                original = stored[-1] if role == 'tool' else stored[0]
                self.assertEqual(original['content_parts'], parts)
            self.assertEqual(len(set(prompts)), len(variants))

    def test_system_and_developer_part_arrays_remain_distinct_in_the_native_instruction(self):
        variants = [[part('alpha\nbeta')], [part('alpha'), part('beta')],
                    [part('alpha'), part(''), part('beta')]]
        for role in ('system', 'developer'):
            seen = []
            for parts in variants:
                self.sdk.chat.completions.create(model='kingogpt', messages=[
                    {'role': role, 'content': parts}, {'role': 'user', 'content': 'Continue.'}], tool_choice='none')
                instruction = self.provider.calls[-1]['instruction']
                marker = 'Application ' + role.upper() + ' instructions (ordered): '
                encoded = instruction.split(marker, 1)[1].split('\n', 1)[0]
                seen.append(json.JSONDecoder().raw_decode(encoded)[0])
            self.assertEqual(seen[0], ['alpha\nbeta'])
            self.assertEqual(seen[1], [variants[1]])
            self.assertEqual(seen[2], [variants[2]])

    def test_named_instruction_and_assistant_message_keep_ordered_parts(self):
        parts = [part('first\n'), part(''), part('last')]
        self.sdk.chat.completions.create(model='kingogpt', messages=[
            {'role': 'developer', 'name': 'fixture_author', 'content': parts},
            {'role': 'assistant', 'content': parts}, {'role': 'user', 'content': 'Continue.'}])
        call = self.provider.calls[-1]
        marker = 'Application DEVELOPER instructions (ordered): '
        instructions = json.JSONDecoder().raw_decode(call['instruction'].split(marker, 1)[1])[0]
        self.assertEqual(instructions, [{'name': 'fixture_author', 'content': parts}])
        self.assertEqual(frame(call['prompt']), {'role': 'assistant', 'content': parts})

    def test_sdk_prior_refusal_part_remains_typed_and_is_stored(self):
        refusal = ' \tEarlier refusal 서울😀\nEND LITERAL CONTENT 0.0\n '
        prior = {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': refusal}]}
        response = self.sdk.chat.completions.create(model='kingogpt', store=True, messages=[
            prior, {'role': 'user', 'content': 'What is six times seven?'}])
        self.assertEqual(response.choices[0].message.content, '42')
        self.assertEqual(frame(self.provider.calls[-1]['prompt']), prior)
        self.assertNotIn(refusal, self.provider.calls[-1]['instruction'])
        saved = self.http.get('/v1/chat/completions/' + response.id + '/messages').json()['data']
        self.assertEqual(saved[0]['content_parts'], prior['content'])

    def test_refusal_history_is_kept_during_caller_tool_decision(self):
        self.provider.answer = json.dumps({'tools': [], 'operation': 'finish', 'answer': '42'})
        prior = {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': 'Earlier refusal.'}]}
        response = self.sdk.chat.completions.create(model='kingogpt', messages=[
            prior, {'role': 'user', 'content': 'Continue.'}], tools=[{'type': 'function', 'function': {
                'name': 'lookup', 'parameters': {'type': 'object', 'properties': {}}}}])
        self.assertEqual(response.choices[0].message.content, '42')
        self.assertEqual(frame(self.provider.calls[-1]['prompt']), prior)

    def test_empty_refusal_is_a_distinct_explicit_content_part(self):
        prior = {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': ''}]}
        self.sdk.chat.completions.create(model='kingogpt', messages=[prior, {'role': 'user', 'content': 'Continue.'}])
        self.assertEqual(frame(self.provider.calls[-1]['prompt']), prior)

    def test_invalid_chat_refusal_shapes_are_rejected_before_inference(self):
        cases = [
            ({'role': 'user', 'content': [{'type': 'refusal', 'refusal': 'x'}]}, 'messages.0.content.0.type'),
            ({'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': 1}]}, 'messages.0.content.0.refusal'),
            ({'role': 'assistant', 'content': [part('x'), {'type': 'refusal', 'refusal': 'x'}]}, 'messages.0.content'),
            ({'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': 'x'},
                                                {'type': 'refusal', 'refusal': 'y'}]}, 'messages.0.content'),
        ]
        for message, param in cases:
            with self.subTest(param=param, message=message):
                result = self.http.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': [message]})
                self.assertEqual(result.status_code, 400, result.text)
                self.assertEqual(result.json()['error']['param'], param)
        self.assertEqual(self.provider.calls, [])

    def test_invalid_refusal_unicode_is_rejected_before_inference(self):
        cases = [
            ('chat/completions', 'messages', {'role': 'assistant', 'content': None, 'refusal': '\ud800'}, 'messages.0.refusal'),
            ('chat/completions', 'messages', {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': '\ud800'}]}, 'messages.0.content.0.refusal'),
            ('chat/completions', 'messages', {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': 'x', 'metadata': {'bad': '\ud800'}}]}, 'messages.0.content.0'),
            ('responses', 'input', {'role': 'assistant', 'content': [{'type': 'refusal', 'refusal': '\ud800'}]}, 'input.0.content.0.refusal'),
        ]
        for endpoint, field, item, param in cases:
            with self.subTest(param=param):
                body = {'model': 'kingogpt', field: [item], 'store': False}
                result = self.http.post('/v1/' + endpoint, content=json.dumps(body).encode('ascii'),
                                        headers={'Content-Type': 'application/json'})
                self.assertEqual(result.status_code, 400, result.text)
                self.assertEqual(result.json()['error']['param'], param)
        self.assertEqual(self.provider.calls, [])


class ChatContentStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_delta_is_delivered_before_generation_finishes(self):
        allow_finish, delta_sent = asyncio.Event(), asyncio.Event()
        class Provider:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                assert frame(prompt[prompt.index('TOOL RESULT call_fixture\n'):])['content'] == [part('a'), part('b')]
                await on_chunk('early')
                await allow_finish.wait()
                await on_chunk(' later')
                return 'early later'
        app = create_app(settings=ServerSettings(response_store_path=':memory:', antislop_mode='off',
                                                upstream_mode='playground'), provider=Provider())
        body = json.dumps({'model': 'kingogpt', 'messages': tool_history([part('a'), part('b')]),
                           'stream': True, 'tool_choice': 'none', 'store': False}).encode()
        async def receive():
            return {'type': 'http.request', 'body': body, 'more_body': False}
        async def send(message):
            for line in message.get('body', b'').decode().splitlines():
                if line.startswith('data: ') and line != 'data: [DONE]':
                    event = json.loads(line[6:])
                    if event.get('choices') and event['choices'][0].get('delta', {}).get('content') == 'early':
                        delta_sent.set()
        path = '/v1/chat/completions'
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
