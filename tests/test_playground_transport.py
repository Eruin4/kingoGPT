"""Native Playground boundaries and API text/instruction fidelity."""
import argparse
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient

from kingogpt import api_solver, async_transport
from kingogpt.exceptions import BackendError, ContextLengthError
from kingogpt.openai_server import KingoGPTProvider, ServerSettings, _prepare_chat_request, create_app
from test_media import URL
from test_openai_server import FakeProvider
from test_upstream_stop import PendingGeneration


def frames(text):
    return [('data: '+json.dumps({'code':'200','data':{'documents':[{
        'replies':{'type':'text','text':text}, 'chat_threads_id':1,'chat_logs_id':1,
        'is_sse_finished':True,'finish_reason':'stop',
    }]}})+'\n\n').encode()]


ERROR_REPLY = '<div cls="error" attr="10000"></div>\n\n'


def terminal_reply(*, finish_reason=None):
    doc = {'replies': {'type': 'text', 'text': ERROR_REPLY},
           'is_sse_finished': True, 'chat_threads_id': 1}
    if finish_reason is not None:
        doc['finish_reason'] = finish_reason
    return ('data: ' + json.dumps({'code': '200', 'data': {'documents': [doc]}}) + '\n\n').encode()


class PlaygroundPayloadTests(unittest.TestCase):
    def test_sync_treats_native_failure_marker_as_error_before_emitting_output(self):
        response = Mock(status_code=200, headers={'Content-Type': 'text/event-stream'})
        response.iter_lines.return_value = [terminal_reply()]
        on_chunk = Mock()
        with patch('kingogpt.api_solver.requests.post', return_value=response), self.assertRaises(BackendError):
            api_solver.chat_via_api('fixture', {'id': 7}, 'hello', argparse.Namespace(request_timeout=10),
                                   upstream_mode='playground', verbose=False, on_chunk=on_chunk)
        on_chunk.assert_not_called()
        response.close.assert_called_once()

    def test_playground_sends_explicit_empty_instruction_when_omitted(self):
        for mode in ('playground', 'playground_vision'):
            with self.subTest(mode=mode):
                payload = api_solver.build_payload({'id': 7}, 'hello', argparse.Namespace(), upstream_mode=mode)
                self.assertEqual(payload['instruction'], '')

    def test_payload_follows_ui_contract_without_room_profile_style_or_builtin_tools(self):
        payload=api_solver.build_payload({'id':7,'email':'private-fixture'},'hello',argparse.Namespace(),
            instruction='  application rule  ',chat_room_id=77,chat_thread_id=88,upstream_mode='playground')
        self.assertEqual(payload['instruction'],'  application rule  ')
        self.assertEqual(payload['tools'],[])
        self.assertEqual(payload['queries'],{'type':'text','text':'hello'})
        self.assertNotIn('reply_style_prompt',payload['llms'])
        self.assertNotIn('param_filters',payload)
        self.assertNotIn('scenarios_id',payload)
        self.assertNotIn('chat_rooms_id',payload)
        self.assertNotIn('chat_threads_id',payload)
        self.assertNotIn('private-fixture',json.dumps(payload))

    def test_native_instruction_and_query_share_context_budget(self):
        with self.assertRaises(ContextLengthError):
            api_solver.build_payload({'id':7},'x'*100000,argparse.Namespace(),
                                     instruction='📚'*25001,upstream_mode='playground')

    def test_sync_transport_uses_playground_and_does_not_return_synthetic_ids(self):
        response=Mock(status_code=200,headers={'Content-Type':'text/event-stream'})
        response.iter_lines.return_value=frames('  literal <!-- tools: none -->  \n')
        with patch('kingogpt.api_solver.requests.post',return_value=response) as post:
            answer,room,thread=api_solver.chat_via_api('synthetic-token',{'id':7},'hello',argparse.Namespace(request_timeout=10),
                instruction='application rule',chat_room_id=77,chat_thread_id=88,upstream_mode='playground',verbose=False)
        self.assertEqual(answer,'  literal <!-- tools: none -->  \n')
        self.assertEqual((room,thread),(None,None))
        self.assertTrue(post.call_args.args[0].endswith('/queries/playgrounds'))
        self.assertEqual(post.call_args.kwargs['json']['instruction'],'application rule')
        response.close.assert_called_once()

    def test_api_moves_high_priority_content_out_of_user_transcript(self):
        prepared=_prepare_chat_request({'model':'kingogpt','messages':[
            {'role':'system','content':'fixed owl rule'},
            {'role':'developer','content':'application spelling rule'},
            {'role':'user','content':'user request'},
        ]},ServerSettings())
        self.assertEqual(prepared['upstream_mode'],'playground')
        self.assertIn('fixed owl rule',prepared['instruction'])
        self.assertIn('application spelling rule',prepared['instruction'])
        self.assertNotIn('fixed owl rule',prepared['prompt'])
        self.assertNotIn('application spelling rule',prepared['prompt'])
        self.assertIn('user request',prepared['prompt'])

    def test_auto_mode_preserves_existing_image_path_and_forced_mode_is_honest(self):
        body={'model':'kingogpt','messages':[{'role':'system','content':'application rule'},
            {'role':'user','content':[{'type':'image_url','image_url':{'url':URL}}]}]}
        prepared=_prepare_chat_request(body,ServerSettings())
        self.assertEqual(prepared['upstream_mode'],'chat')
        self.assertIsNone(prepared['instruction'])
        self.assertIn('application rule',prepared['prompt'])
        provider=FakeProvider('unused')
        with patch('kingogpt.media.download_image') as download, TestClient(create_app(settings=ServerSettings(upstream_mode='playground'),provider=provider)) as client:
            response=client.post('/v1/chat/completions',json=body)
        self.assertEqual(response.status_code,400)
        self.assertEqual(provider.calls,[])
        download.assert_not_called()

    def test_plain_outputs_preserve_every_literal_character_on_both_apis_and_streams(self):
        literal='  first line\n<!-- tools: literal source -->\n\tlast line  \n'
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                with self.subTest(endpoint=endpoint,stream=stream),TestClient(create_app(settings=ServerSettings(),provider=FakeProvider(literal,chunks=list(literal)))) as client:
                    body={'model':'kingogpt','stream':stream}
                    body.update({'input':'return literal'} if endpoint=='responses' else {'messages':[{'role':'user','content':'return literal'}]})
                    response=client.post('/v1/'+endpoint,json=body)
                    self.assertEqual(response.status_code,200,response.text)
                    if stream:
                        events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
                        actual=''.join(event['delta'] for event in events if event.get('type')=='response.output_text.delta') if endpoint=='responses' else ''.join(event['choices'][0]['delta'].get('content','') for event in events)
                    else:
                        payload=response.json()
                        actual=payload['output'][0]['content'][0]['text'] if endpoint=='responses' else payload['choices'][0]['message']['content']
                    self.assertEqual(actual,literal)

    def test_input_usage_and_overflow_include_native_instruction_content(self):
        provider=FakeProvider('answer')
        with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[
                {'role':'system','content':'x'*4000},{'role':'user','content':'hello'}]})
            self.assertGreaterEqual(response.json()['usage']['prompt_tokens'],1000)
            response=client.post('/v1/chat/completions',json={'model':'kingogpt','stream':True,'messages':[
                {'role':'system','content':'📚'*74000},{'role':'user','content':'x'*3000}]})
            self.assertEqual(response.status_code,400)
            self.assertEqual(response.json()['error']['code'],'context_length_exceeded')
            self.assertEqual(len(provider.calls),1)

    def test_model_metadata_distinguishes_native_text_instruction_from_image_delivery(self):
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider())) as client:
            metadata=client.get('/v1/models').json()['data'][0]['kingogpt']
        self.assertEqual(metadata['upstream_mode'],'auto')
        self.assertEqual(metadata['instruction_delivery']['text'],'native_instruction')
        self.assertEqual(metadata['instruction_delivery']['images'],'serialized_chat_history')
        self.assertIn('image',metadata['modalities'])

    def test_forced_text_only_mode_does_not_advertise_image_inputs(self):
        with TestClient(create_app(settings=ServerSettings(upstream_mode='playground'),provider=FakeProvider())) as client:
            metadata=client.get('/v1/models/kingogpt').json()['kingogpt']
        self.assertEqual(metadata['modalities'],['text'])
        self.assertEqual(metadata['image_input'],[])


class PlaygroundAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_checks_terminal_metadata_before_treating_markup_as_failure(self):
        for reason in (None, 'error', 'stop'):
            with self.subTest(reason=reason):
                def route(request):
                    return httpx.Response(200, headers={'Content-Type': 'text/event-stream'},
                                          content=terminal_reply(finish_reason=reason))
                client = httpx.AsyncClient(transport=httpx.MockTransport(route))
                on_chunk = AsyncMock()
                with patch('kingogpt.async_transport.httpx.AsyncClient', return_value=client):
                    async def complete():
                        return await async_transport.chat_via_api(
                            'fixture', {'id': 7}, 'hello', argparse.Namespace(request_timeout=10),
                            upstream_mode='playground', on_chunk=on_chunk,
                        )
                    if reason == 'stop':
                        self.assertEqual(await complete(), ERROR_REPLY)
                        on_chunk.assert_awaited_once_with(ERROR_REPLY)
                    else:
                        with self.assertRaises(BackendError):
                            await complete()
                        on_chunk.assert_not_awaited()

    async def test_cancellation_closes_playground_stream_without_stopping_placeholder_thread_one(self):
        source=PendingGeneration(1)
        calls=[]
        def route(request):
            calls.append(request)
            return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=source)
        client=httpx.AsyncClient(transport=httpx.MockTransport(route))
        with patch('kingogpt.async_transport.httpx.AsyncClient',return_value=client):
            task=asyncio.create_task(async_transport.chat_via_api('synthetic-token',{'id':7},'hello',
                argparse.Namespace(scenario_id='scenario',request_timeout=10),upstream_mode='playground'))
            await asyncio.wait_for(source.waiting.wait(),1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await asyncio.wait_for(task,2)
        self.assertTrue(source.closed)
        self.assertTrue(client.is_closed)
        self.assertEqual(len(calls),1)
        self.assertTrue(calls[0].url.path.endswith('/queries/playgrounds'))

    async def test_provider_chooses_playground_for_text_without_mutating_shared_settings(self):
        provider=KingoGPTProvider(ServerSettings())
        provider._credentials=Mock(return_value=({},'synthetic-token',{}, {'id':7}))
        with patch('kingogpt.async_transport.chat_via_api',new=AsyncMock(return_value='literal')) as query:
            self.assertEqual(await provider.complete_async('hello','application rule'),'literal')
        self.assertEqual(query.call_args.kwargs['upstream_mode'],'playground')
        self.assertEqual(query.call_args.kwargs['instruction'],'application rule')
        self.assertEqual(provider.settings.upstream_mode,'auto')

    async def test_first_short_text_delta_is_sent_before_generation_completes(self):
        for endpoint in ('chat/completions','responses'):
            allow_finish=asyncio.Event()
            delta_sent=asyncio.Event()
            class PendingProvider:
                async def complete_async(self,prompt,instruction=None,on_chunk=None):
                    await on_chunk('  ')
                    await allow_finish.wait()
                    await on_chunk('answer')
                    return '  answer'
            app=create_app(settings=ServerSettings(),provider=PendingProvider())
            body={'model':'kingogpt','stream':True}
            body.update({'input':'hello'} if endpoint=='responses' else {'messages':[{'role':'user','content':'hello'}]})
            encoded=json.dumps(body).encode()
            async def receive():return {'type':'http.request','body':encoded,'more_body':False}
            async def send(message):
                for line in message.get('body',b'').decode().splitlines():
                    if not line.startswith('data: ') or line=='data: [DONE]':continue
                    event=json.loads(line[6:])
                    delta=event.get('delta') if endpoint=='responses' else (event.get('choices') or [{}])[0].get('delta',{}).get('content')
                    if delta=='  ':delta_sent.set()
            path='/v1/'+endpoint
            scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.4'},'method':'POST','path':path,'raw_path':path.encode(),
                   'root_path':'','query_string':b'','scheme':'http','http_version':'1.1','headers':[(b'content-type',b'application/json')],
                   'server':('test',80),'client':('test',1)}
            task=asyncio.create_task(app(scope,receive,send))
            try:
                await asyncio.wait_for(delta_sent.wait(),1)
                self.assertFalse(task.done())
            finally:
                allow_finish.set()
                await asyncio.wait_for(task,2)
                app.state.response_store.close()
