"""Explicit native terminal metadata is incomplete, never a guessed success/error."""
import argparse,json,tempfile,unittest
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from unittest.mock import Mock,patch
import httpx
from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt import api_solver,async_transport,session_cli
from kingogpt.exceptions import BackendError,NativeIncompleteError
from kingogpt.openai_server import ServerSettings,create_app
from test_transport import frame

TEXT='  서울😀\\t\t\r\nunfinished  '
def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
class Provider:
    def __init__(self,reason='length',text=TEXT,emit=True):self.reason=reason;self.text=text;self.emit=emit;self.calls=0
    def complete(self,prompt,instruction=None,on_chunk=None,**kwargs):
        self.calls+=1
        if on_chunk and self.emit:
            for chunk in [self.text[:4],self.text[4:]]:
                if chunk:on_chunk(chunk)
        raise NativeIncompleteError(self.reason,self.text)

class NativeTransportTests(unittest.TestCase):
    def test_sync_terminal_metadata_preserves_partial_text_and_closes(self):
        for reason in ['length','content_filter']:
            for text in [TEXT,'']:
                response=Mock(status_code=200,headers={'Content-Type':'text/event-stream'})
                response.iter_lines.return_value=iter(frame(text,is_sse_finished=True,finish_reason=reason));chunks=[]
                with patch.object(api_solver.requests,'post',return_value=response),self.assertRaises(NativeIncompleteError) as captured:
                    api_solver.chat_via_api('fixture',{'id':1},'query',argparse.Namespace(scenario_id='fixture',request_timeout=3),on_chunk=chunks.append,verbose=False,max_attempts=1)
                self.assertEqual(captured.exception.finish_reason,reason);self.assertEqual(captured.exception.partial_text,text)
                self.assertNotIn(text,str(captured.exception)) if text else None
                self.assertEqual(''.join(chunks),text);response.close.assert_called_once()
    def test_no_terminal_event_is_still_an_error_without_finish_inference(self):
        response=Mock(status_code=200,headers={'Content-Type':'text/event-stream'});response.iter_lines.return_value=iter(frame('I cannot comply.'))
        with patch.object(api_solver.requests,'post',return_value=response),self.assertRaises(BackendError) as captured:
            api_solver.chat_via_api('fixture',{'id':1},'query',argparse.Namespace(scenario_id='fixture',request_timeout=3),verbose=False,max_attempts=1)
        self.assertNotIsInstance(captured.exception,NativeIncompleteError)

class NativeAsyncTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_terminal_metadata_empty_or_unicode_is_explicit_and_closed(self):
        for reason in ['length','content_filter']:
            for text in ['',TEXT]:
                raw=('\n'.join(frame(text,is_sse_finished=True,finish_reason=reason))+'\n').encode()
                client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request:httpx.Response(200,headers={'content-type':'text/event-stream'},content=raw)))
                chunks=[]
                async def emit(value):chunks.append(value)
                with patch('kingogpt.async_transport.httpx.AsyncClient',return_value=client),self.assertRaises(NativeIncompleteError) as captured:
                    await async_transport.chat_via_api('fixture',{'id':1},'query',argparse.Namespace(scenario_id='fixture',request_timeout=3),on_chunk=emit)
                self.assertEqual(captured.exception.finish_reason,reason);self.assertEqual(captured.exception.partial_text,text)
                self.assertEqual(''.join(chunks),text);self.assertTrue(client.is_closed)

class IncompleteAPITests(unittest.TestCase):
    def test_plain_chat_stream_and_nonstream_preserve_every_partial_character(self):
        for reason in ['length','content_filter']:
            for stream in [False,True]:
                for emit in [False,True]:
                    provider=Provider(reason,emit=emit)
                    with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                        response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'query'}],'stream':stream,'store':True})
                        self.assertEqual(response.status_code,200,response.text)
                        if stream:
                            items=events(response);self.assertFalse(any('error'in e for e in items))
                            text=''.join(e['choices'][0]['delta'].get('content','') for e in items if e.get('choices'))
                            self.assertEqual(items[-1]['choices'][0]['finish_reason'],reason)
                        else:
                            payload=response.json();text=payload['choices'][0]['message']['content']
                            self.assertEqual(payload['choices'][0]['finish_reason'],reason)
                            self.assertNotIn('_native',json.dumps(payload));stored=client.get('/v1/chat/completions/'+payload['id']).json();self.assertEqual(stored,payload)
                        self.assertEqual(text,TEXT);self.assertEqual(provider.calls,1)
    def test_responses_stream_store_and_continue_keep_incomplete_identity(self):
        for reason in ['length','content_filter']:
            for stream in [False,True]:
                provider=Provider(reason)
                with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                    response=client.post('/v1/responses',json={'model':'kingogpt','input':'query','stream':stream})
                    self.assertEqual(response.status_code,200,response.text)
                    if stream:
                        items=events(response);self.assertEqual(items[-1]['type'],'response.incomplete')
                        self.assertFalse(any(e['type'] in ['error','response.completed'] for e in items))
                        self.assertEqual(''.join(e['delta'] for e in items if e['type']=='response.output_text.delta'),TEXT)
                        payload=items[-1]['response']
                    else:payload=response.json()
                    self.assertEqual(payload['status'],'incomplete');self.assertIsNone(payload['completed_at']);self.assertIsNone(payload['error'])
                    self.assertEqual(payload['incomplete_details']['reason'],'max_output_tokens' if reason=='length' else reason)
                    self.assertEqual(payload['output'][0]['status'],'incomplete');self.assertEqual(payload['output'][0]['content'][0]['text'],TEXT)
                    self.assertEqual(client.get('/v1/responses/'+payload['id']).json(),payload)
                    continued=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':payload['id'],'input':'Continue.'})
                    self.assertEqual(continued.status_code,200,continued.text)
                    self.assertEqual(provider.calls,2)
    def test_empty_content_filter_is_incomplete_not_empty_upstream_error(self):
        with TestClient(create_app(settings=ServerSettings(),provider=Provider('content_filter',text=''))) as client:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':'query','stream':True})
        payload=events(response)[-1]['response'];self.assertEqual(payload['status'],'incomplete')
        self.assertEqual(payload['output'][0]['content'][0]['text'],'');self.assertEqual(payload['incomplete_details']['reason'],'content_filter')
    def test_partial_structured_json_is_text_but_private_tool_decisions_are_never_calls(self):
        schema={'type':'object','properties':{'value':{'type':'integer'}},'required':['value'],'additionalProperties':False}
        tool={'type':'function','name':'record','parameters':schema}
        for stream in [False,True]:
            for tools in [False,True]:
                raw='{"operation":"op_1","parameters":{"value":' if tools else '{"value":'
                provider=Provider(text=raw)
                with TestClient(create_app(settings=ServerSettings(tool_attempts=3,antislop_mode='enforce'),provider=provider)) as client:
                    body={'model':'kingogpt','input':'query','stream':stream}
                    if tools:body.update(tools=[tool],tool_choice='required')
                    else:body['text']={'format':{'type':'json_schema','name':'Partial','schema':schema,'strict':True}}
                    response=client.post('/v1/responses',json=body);self.assertEqual(response.status_code,200,response.text)
                    payload=events(response)[-1]['response'] if stream else response.json()
                    self.assertEqual(payload['status'],'incomplete');self.assertEqual(provider.calls,1)
                    if tools:self.assertEqual(payload['output'],[]);self.assertNotIn('op_1',response.text)
                    else:self.assertEqual(payload['output'][0]['content'][0]['text'],raw)
    def test_real_refusal_text_with_normal_stop_is_not_reclassified(self):
        from test_openai_server import FakeProvider
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider('I can’t comply with that request.'))) as client:
            payload=client.post('/v1/responses',json={'model':'kingogpt','input':'query'}).json()
        self.assertEqual(payload['status'],'completed');self.assertIsNone(payload['incomplete_details'])
    def test_strict_sdk_accepts_incomplete_terminal_without_fabricated_completion(self):
        with TestClient(create_app(settings=ServerSettings(),provider=Provider())) as http:
            sdk=OpenAI(api_key='fixture',base_url='http://testserver/v1',http_client=http,_strict_response_validation=True,max_retries=0)
            with sdk.responses.stream(model='kingogpt',input='query') as stream:
                items=list(stream)
                # Several supported SDK releases expose the terminal event but
                # their helper's get_final_response() requires completed only.
                final=next(e.response for e in items if e.type=='response.incomplete')
            self.assertEqual(final.status,'incomplete');self.assertEqual(final.output_text,TEXT)
            self.assertTrue(any(e.type=='response.incomplete' for e in items));self.assertFalse(any(e.type=='response.completed' for e in items))

class BackgroundIncompleteTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_replay_conversation_and_next_turn_survive_incomplete(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()));settings=ServerSettings(response_store_path=root/'api.sqlite3')
        app=create_app(settings=settings,provider=Provider());await self.enterAsyncContext(app.router.lifespan_context(app))
        client=await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test'))
        conversation=(await client.post('/v1/conversations',json={})).json()['id']
        response=await client.post('/v1/responses',json={'model':'kingogpt','input':'query','background':True,'stream':True,'conversation':conversation})
        self.assertEqual(response.status_code,200,response.text);items=events(response);terminal=items[-1]
        self.assertEqual(terminal['type'],'response.incomplete');payload=terminal['response'];rid=payload['id']
        self.assertEqual((await client.get('/v1/responses/'+rid)).json(),payload)
        replay=events(await client.get('/v1/responses/'+rid,params={'stream':'true','starting_after':'2'}));self.assertEqual(replay,items[3:])
        membership=(await client.get('/v1/conversations/'+conversation+'/items')).json()['data']
        partial=next(i for i in membership if i.get('role')=='assistant');self.assertEqual(partial['status'],'incomplete');self.assertEqual(partial['content'][0]['text'],TEXT)
        continued=await client.post('/v1/responses',json={'model':'kingogpt','input':'Continue.','conversation':conversation})
        self.assertEqual(continued.status_code,200,continued.text)
        self.assertEqual((await client.delete('/v1/responses/'+rid)).status_code,200)


class SessionPartialTests(unittest.TestCase):
    def test_cli_continues_from_an_opted_in_partial_in_each_generation_mode(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = ServerSettings(upstream_mode='playground', response_store_path=':memory:', antislop_mode='off')

        class ThenComplete(Provider):
            def complete(self, prompt, instruction=None, on_chunk=None, **kwargs):
                if 'Continue with the last paragraph.' in prompt:
                    return 'Last paragraph.'
                return super().complete(prompt, instruction, on_chunk, **kwargs)

        provider = ThenComplete()
        with TestClient(create_app(settings=settings, provider=provider)) as gateway:
            requests = []

            def forward(request):
                if request.method == 'POST' and request.url.path == '/v1/responses':
                    requests.append(json.loads(request.content))
                response = gateway.request(request.method, request.url.raw_path.decode(), content=request.read())
                return httpx.Response(response.status_code, headers={'content-type': response.headers['content-type']},
                                      content=response.content)

            def client(**kwargs):
                return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(forward)))

            def invoke(session, *args, status=0, stdin=''):
                output = io.BytesIO()
                with (patch.object(session_cli, 'OpenAI', side_effect=client),
                      patch.dict('os.environ', {'KINGOGPT_BASE_URL': 'http://testserver/v1',
                                               'KINGOGPT_MODEL_ID': 'kingogpt', 'KINGOGPT_SERVER_API_KEY': 'local'}),
                      patch('sys.argv', ['kingogpt-session', '--session', str(session), *args]),
                      patch('sys.stdin', io.StringIO(stdin)), redirect_stdout(io.TextIOWrapper(output, encoding='utf-8')) as stdout,
                      redirect_stderr(io.StringIO()) as stderr):
                    if status:
                        with self.assertRaises(SystemExit) as exc:
                            session_cli.main()
                        self.assertEqual(exc.exception.code, status, stderr.getvalue())
                    else:
                        session_cli.main()
                    stdout.flush()
                    return output.getvalue().decode('utf-8'), stderr.getvalue()

            for mode in ['plain', 'stream', 'background']:
                with self.subTest(mode=mode):
                    session = root / f'{mode}.json'
                    options = [] if mode == 'plain' else ['--' + mode]
                    if mode == 'background':
                        invoke(session, '--keep-partial', *options, 'Draft the article.')
                        self.assertIsNone(json.loads(session.read_text())['response_id'])
                        text, error = invoke(session, '--resume', status=1)
                    else:
                        text, error = invoke(session, '--keep-partial', *options, 'Draft the article.', status=1)
                    self.assertEqual(text, TEXT + '\n')
                    self.assertIn('Saved the partial text', error)
                    partial_id = json.loads(session.read_text())['response_id']
                    record = gateway.get(f'/v1/responses/{partial_id}').json()
                    self.assertEqual(record['status'], 'incomplete')
                    self.assertEqual(invoke(session, '--last')[0], TEXT)
                    self.assertEqual(invoke(session, 'Continue with the last paragraph.')[0], 'Last paragraph.\n')
                    self.assertEqual(requests[-1]['previous_response_id'], partial_id)

            session = root / 'interactive.json'
            text, error = invoke(session, '--keep-partial', '--interactive',
                                 stdin='Draft the article.\nContinue with the last paragraph.\n')
            self.assertEqual(text, TEXT + '\nLast paragraph.\n')
            self.assertIn('Saved the partial text', error)
            partial_id = requests[-1]['previous_response_id']
            self.assertEqual(gateway.get(f'/v1/responses/{partial_id}').json()['status'], 'incomplete')

            session = root / 'without-partial.json'
            invoke(session, 'Draft the article.', status=1)
            self.assertFalse(session.exists())
            provider.reason = 'content_filter'
            text, _ = invoke(session, '--keep-partial', 'Draft the article.', status=1)
            self.assertEqual(text, '')
            self.assertFalse(session.exists())
            before = len(requests)
            invoke(session, '--keep-partial', '--json-schema', str(root / 'schema.json'), 'Draft JSON.', status=2)
            self.assertEqual(len(requests), before)
