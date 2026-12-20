"""Verify error semantics used by ordinary OpenAI SDK clients and Hermes."""
import json
import unittest

import httpx
from fastapi.testclient import TestClient

from kingogpt.exceptions import ContextLengthError
from kingogpt.limits import QUERY_TEXT_LIMIT, utf16_length, validate_query
from kingogpt.openai_server import ServerSettings, create_app


class RecordingProvider:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append(prompt)
        if self.error:
            raise self.error
        if on_chunk:
            on_chunk('ok')
        return 'ok'


class ContextContractTests(unittest.TestCase):
    def test_upstream_length_uses_utf16_and_accepts_the_exact_boundary(self):
        validate_query('📚' * (QUERY_TEXT_LIMIT // 2))
        with self.assertRaises(ContextLengthError):
            validate_query('📚' * (QUERY_TEXT_LIMIT // 2) + 'x')

    def test_both_endpoints_reject_oversize_before_streaming_or_inference(self):
        for stream in (False, True):
            for endpoint,field in (('chat/completions','messages'), ('responses','input')):
                with self.subTest(endpoint=endpoint,stream=stream):
                    provider = RecordingProvider()
                    body = {'model':'kingogpt','stream':stream,field:[{'role':'user','content':'📚'*75_000}]}
                    with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                        response = client.post('/v1/'+endpoint, json=body)
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()['error']['code'], 'context_length_exceeded')
                    self.assertIn('Maximum context length', response.json()['error']['message'])
                    self.assertNotIn('📚', response.text)
                    self.assertTrue(response.headers.get('x-request-id'))
                    self.assertEqual(provider.calls, [])

    def test_opt_in_trims_older_chat_results_and_keeps_full_reference_sources(self):
        old_output = json.dumps({'head': 'H' * 20_000, 'answer': 'original value', 'tail': '📚' * 20_000},
                                ensure_ascii=False)
        latest = 'latest batch data ' + 'L' * 105_000

        def batch(call_id, result):
            return [{'role': 'assistant', 'tool_calls': [{'id': call_id, 'type': 'function',
                    'function': {'name': 'read', 'arguments': '{}'}}]},
                    {'role': 'tool', 'tool_call_id': call_id, 'content': result}]

        messages = [{'role': 'system', 'content': 'Keep the user request intact.'},
                    {'role': 'user', 'content': 'Copy the prior answer value.'}]
        messages += batch('old', old_output) + batch('latest', latest)
        body = {'model': 'kingogpt', 'messages': messages, 'tools': [{'type': 'function',
                'function': {'name': 'read', 'parameters': {'type': 'object'}}}]}

        class ReferenceProvider(RecordingProvider):
            def complete(self, prompt, instruction=None, on_chunk=None):
                validate_query(prompt + (instruction or ''))
                self.calls.append(prompt)
                return json.dumps({'tools': [], 'operation': 'finish',
                                   'answer_reference': {'call_id': 'old', 'json_path': ['answer']}})

        provider = ReferenceProvider()
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            rejected = client.post('/v1/chat/completions', json=body)
            self.assertEqual(rejected.json()['error']['code'], 'context_length_exceeded')
            self.assertEqual(provider.calls, [])

            enabled = {**body, 'kingogpt_trim_tool_results': True}
            reply = client.post('/v1/chat/completions', json=enabled)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json()['choices'][0]['message']['content'], 'original value')
            [prompt] = provider.calls
            self.assertIn('Middle of older tool result omitted', prompt)
            self.assertIn('"original_result_available_for_exact_copy":true', prompt)
            self.assertIn(latest, prompt)
            self.assertIn('Copy the prior answer value.', prompt)
            self.assertNotIn(old_output, prompt)

            messages[-1]['content'] = 'short latest result'
            reply = client.post('/v1/chat/completions', json=enabled)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertIn(old_output, provider.calls[-1])

            messages[-1]['content'] = 'L' * QUERY_TEXT_LIMIT
            rejected = client.post('/v1/chat/completions', json=enabled)
            self.assertEqual(rejected.json()['error']['code'], 'context_length_exceeded')
            self.assertEqual(len(provider.calls), 2)

    def test_structured_retry_fits_remaining_context_without_shortening_input(self):
        valid = '{"result":42,"literal":"ok"}'
        invalid = '{"literal":' + json.dumps('📚\n' * 4500, ensure_ascii=False) + ',"result":"42"}'
        excerpt_label = 'Previous response (quoted data): '

        class BoundedProvider:
            def __init__(self, *answers):
                self.answers = iter(answers)
                self.calls = []

            def complete(self, prompt, instruction=None, on_chunk=None):
                self.calls.append((prompt, instruction))
                validate_query(prompt + (instruction or ''))
                return next(self.answers)

        body = {'model': 'kingogpt', 'input': 'Keep the input intact.', 'store': False,
                'text': {'format': {'type': 'json_schema', 'name': 'answer', 'schema': {
                    'type': 'object', 'properties': {'result': {'type': 'integer'}, 'literal': {'type': 'string'}},
                    'required': ['result', 'literal'],
                }}}}
        settings = ServerSettings(antislop_mode='off')
        probe = BoundedProvider(valid)
        with TestClient(create_app(settings=settings, provider=probe)) as client:
            self.assertEqual(client.post('/v1/responses', json=body).status_code, 200)
        baseline = utf16_length(''.join(probe.calls[0]))
        for remaining in (600, 0):
            with self.subTest(remaining=remaining):
                provider = BoundedProvider(invalid, valid)
                request = {**body, 'input': body['input'] + 'x' * (QUERY_TEXT_LIMIT - baseline - remaining)}
                with TestClient(create_app(settings=settings, provider=provider)) as client:
                    reply = client.post('/v1/responses', json=request)
                self.assertEqual(reply.status_code, 200, reply.text)
                self.assertEqual(json.loads(reply.json()['output'][0]['content'][0]['text']), json.loads(valid))
                (first, instruction), (retry, retry_instruction) = provider.calls
                self.assertIn(request['input'], first)
                self.assertTrue(retry.startswith(first))
                self.assertEqual(instruction, retry_instruction)
                if remaining:
                    self.assertIn('Value at the failing field (quoted JSON): "42"', retry)
                    excerpt = json.loads(retry.split(excerpt_label, 1)[1].splitlines()[0])
                    self.assertTrue(excerpt)
                    self.assertTrue(invalid.startswith(excerpt))
                    self.assertLessEqual(utf16_length(retry + instruction), QUERY_TEXT_LIMIT)
                    self.assertLess(QUERY_TEXT_LIMIT - utf16_length(retry + instruction), 3)
                else:
                    self.assertEqual(retry, first)

    def test_upstream_errors_have_matching_safe_http_and_sse_contracts(self):
        request = httpx.Request('POST','https://example.invalid')
        failures = [
            (ValueError('private-provider-credential'),502,'upstream_error'),
            (httpx.ReadTimeout('private-provider-credential'),504,'upstream_timeout'),
            (httpx.HTTPStatusError('private-provider-credential',request=request,
                                  response=httpx.Response(429,request=request)),429,'rate_limit_exceeded'),
        ]
        for error,status,code in failures:
            for endpoint,field in (('chat/completions','messages'), ('responses','input')):
                for stream in (False,True):
                    with self.subTest(error=type(error).__name__,endpoint=endpoint,stream=stream):
                        body={'model':'kingogpt','stream':stream,field:[{'role':'user','content':'hello'}]}
                        with TestClient(create_app(settings=ServerSettings(), provider=RecordingProvider(error))) as client:
                            response=client.post('/v1/'+endpoint,json=body)
                        self.assertNotIn('private-provider-credential',response.text)
                        self.assertIn(code,response.text)
                        self.assertEqual(response.status_code,200 if stream else status)
                        self.assertTrue(response.headers.get('x-request-id'))
