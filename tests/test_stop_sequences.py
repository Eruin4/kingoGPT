import asyncio
import itertools
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openai import OpenAI
import httpx

from kingogpt.openai_server import KingoGPTProvider, ServerSettings, create_app
from kingogpt.stop_sequences import StopSequences
from tests.test_openai_server import FakeProvider
from kingogpt.limits import CHARACTERS_PER_TOKEN


def content(response):
    return response.json()['choices'][0]['message']['content']


def stream_content(response):
    events = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith('data: ') and line != 'data: [DONE]']
    return ''.join(e['choices'][0]['delta'].get('content', '') for e in events if e['choices']), events


class StopMatchingTests(unittest.TestCase):
    def test_every_chunk_boundary_matches_independent_first_completed_oracle(self):
        for text in ('xxabcdtail', 'aaaaabtail', '한글🐦끝그다음', 'abxabc', 'abcab'):
            for stops in (['abcd', 'b'], ['abc', 'bc'], ['aab', 'END'], ['🐦끝'], ['absent'], ['abcabc']):
                matches = [(i + len(s), i) for s in stops for i in range(len(text)) if text.startswith(s, i)]
                expected = text[:min(matches)[1]] if matches else text
                for cuts in itertools.combinations(range(1, len(text)), min(2, len(text) - 1)):
                    matcher = StopSequences(stops)
                    boundaries = (0, *cuts, len(text))
                    actual = ''.join(matcher.feed(text[a:b]) for a, b in zip(boundaries, boundaries[1:]))
                    actual += matcher.feed('', final=True)
                    self.assertEqual(actual, expected, (text, stops, cuts))

    def test_large_repeated_prefix_retains_only_unresolved_suffix(self):
        matcher = StopSequences(['a' * 10000 + 'b'])
        emitted = 0
        for _ in range(20):
            emitted += len(matcher.feed('a' * 10000))
            self.assertLessEqual(len(matcher.pending), 10000)
        self.assertEqual(emitted, 190000)
        self.assertEqual(matcher.feed('bdiscarded'), '')
        self.assertTrue(matcher.stopped)


class StopAPITests(unittest.TestCase):
    def test_plain_chat_stream_nonstream_and_buffered_enforcement(self):
        for mode in ('off', 'detect', 'enforce'):
            for stream in (False, True):
                for stop, answer, expected in [
                    ('<END>', '  before<END>after', '  before'),
                    (['NEVER', '한글끝'], 'first한글끝after', 'first'),
                    ('END', 'ENDtrailing', ''),
                    ('END', 'beforeEN', 'beforeEN'),
                    ([], '  literal  ', '  literal  '),
                ]:
                    with self.subTest(mode=mode, stream=stream, stop=stop):
                        provider = FakeProvider(answer, chunks=list(answer))
                        with TestClient(create_app(settings=ServerSettings(antislop_mode=mode), provider=provider)) as client:
                            response = client.post('/v1/chat/completions', json={
                                'model':'kingogpt', 'messages':[{'role':'user','content':'test'}],
                                'stop':stop, 'stream':stream, **({'stream_options':{'include_usage':True}} if stream else {}),
                            })
                        self.assertEqual(response.status_code, 200, response.text)
                        if stream:
                            actual, events = stream_content(response)
                            self.assertEqual(next(e['choices'][0]['finish_reason'] for e in events if e['choices'] and e['choices'][0]['finish_reason']), 'stop')
                            self.assertEqual(events[-1]['usage']['completion_tokens'], -(-len(expected)//CHARACTERS_PER_TOKEN))
                        else:
                            actual = content(response)
                            self.assertEqual(response.json()['choices'][0]['finish_reason'], 'stop')
                        self.assertEqual(actual, expected)

    def test_done_only_provider_and_legacy_cleaner(self):
        class DoneOnly:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                return 'before<END>after'
        for mode in ('chat', 'playground'):
            with TestClient(create_app(settings=ServerSettings(upstream_mode=mode), provider=DoneOnly())) as client:
                response = client.post('/v1/chat/completions', json={'model':'kingogpt','messages':[{'role':'user','content':'test'}], 'stream':True,'stop':'<END>'})
            self.assertEqual(stream_content(response)[0], 'before')

    def test_invalid_and_incompatible_controls_rejected_before_provider(self):
        provider = FakeProvider()
        base = {'model':'kingogpt','messages':[{'role':'user','content':'test'}]}
        tool = {'type':'function','function':{'name':'lookup','parameters':{'type':'object','properties':{}}}}
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            for value in ('', [''], ['a'] * 5, [7], {}, True):
                response = client.post('/v1/chat/completions', json={**base,'stop':value})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()['error']['param'], 'stop')
            for extra in ({'tools':[tool]}, {'response_format':{'type':'json_object'}}):
                response = client.post('/v1/chat/completions', json={**base,'stop':'END',**extra})
                self.assertEqual(response.status_code, 400, response.text)
            response = client.post('/v1/responses', json={'model':'kingogpt','input':'test','stop':'END'})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(provider.calls, [])
            response = client.post('/v1/chat/completions', json={**base,'stop':'END','tools':[tool],'tool_choice':'none'})
            self.assertEqual(response.status_code, 200, response.text)

    def test_actual_sdk_assembles_stop_stream(self):
        with TestClient(create_app(settings=ServerSettings(), provider=FakeProvider('kept<END>lost', chunks=['kept<','EN','D>lost']))) as client:
            with OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=client) as sdk:
                chunks = list(sdk.chat.completions.create(model='kingogpt', messages=[{'role':'user','content':'test'}],stop=['<END>'],stream=True))
                self.assertEqual(''.join(c.choices[0].delta.content or '' for c in chunks), 'kept')
                self.assertEqual(chunks[-1].choices[0].finish_reason, 'stop')

    def test_match_cancels_active_provider_and_releases_slot_before_next_request(self):
        class PendingProvider:
            def __init__(self):
                self.calls = 0
                self.cancelled = False
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                self.calls += 1
                if self.calls > 1:
                    return 'second request'
                try:
                    await on_chunk('prefix<EN')
                    await on_chunk('D>must not leak')
                    await asyncio.Event().wait()
                finally:
                    self.cancelled = True
        provider = PendingProvider()
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            base = {'model':'kingogpt','messages':[{'role':'user','content':'test'}]}
            response = client.post('/v1/chat/completions',json={**base,'stream':True,'stop':'<END>'})
            self.assertEqual(stream_content(response)[0], 'prefix')
            self.assertTrue(provider.cancelled)
            second = client.post('/v1/chat/completions',json=base)
            self.assertEqual(content(second), 'second request')

    def test_api_match_closes_actual_transport_and_only_stops_real_chat_thread(self):
        class NativeStream(httpx.AsyncByteStream):
            closed = False
            async def __aiter__(self):
                yield ('data: ' + json.dumps({'data':{'documents':[{
                    'replies':{'text':'prefix<END>'+'discarded'*20}, 'chat_threads_id':123,
                }]}}) + '\n\n').encode()
                await asyncio.Event().wait()
            async def aclose(self):
                self.closed = True
        for mode in ('chat', 'playground'):
            source = NativeStream()
            stop_calls = []
            def route(request):
                if request.url.path.endswith('/stop'):
                    stop_calls.append(json.loads(request.content))
                    return httpx.Response(200,json={'code':200})
                return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=source)
            upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(route))
            settings = ServerSettings(upstream_mode=mode, request_timeout=3)
            provider = KingoGPTProvider(settings)
            with patch.object(provider, '_credentials', return_value=({},'fixture-token',{}, {'id':7})), \
                 patch('kingogpt.async_transport.httpx.AsyncClient',return_value=upstream_client), \
                 TestClient(create_app(settings=settings,provider=provider)) as client:
                response = client.post('/v1/chat/completions',json={
                    'model':'kingogpt','messages':[{'role':'user','content':'test'}],
                    'stream':True,'stop':'<END>',
                })
            self.assertEqual(stream_content(response)[0], 'prefix')
            self.assertTrue(source.closed)
            self.assertEqual(len(stop_calls), 1 if mode=='chat' else 0)
            if stop_calls:
                self.assertEqual(stop_calls[0]['chat_threads_id'], 123)
