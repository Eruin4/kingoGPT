"""Raw caller tool inputs remain typed, byte-preserving and fully validated."""
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from kingogpt.custom_tools import CustomToolError, normalize_custom_format, validate_custom_input
from kingogpt.openai_server import ServerSettings, create_app
from test_media import ImageProvider, png

RAW = ' \tprint("서울\\n42")\n<!-- tools: literal -->\n```raw```\n  '
LARK = 'start: "서울" " " expr\nexpr: INT | "(" expr ")"\n%import common.INT'


def custom(name='writer', **options):
    return {'type':'custom', 'name':name, **options}


def decision(text=RAW, **options):
    return json.dumps({'operation':'op_1','input':text, **options}, ensure_ascii=False)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


class Provider:
    def __init__(self):
        self.answers = [decision()]
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append((prompt, instruction))
        answer = self.answers.pop(0) if len(self.answers)>1 else self.answers[0]
        if on_chunk:
            on_chunk(answer)
        return answer


class CustomGrammarTests(unittest.TestCase):
    def test_rust_unicode_regex_is_a_whole_string_match(self):
        spec = {'format':normalize_custom_format({'type':'grammar','syntax':'regex','definition':r'\p{L}+-[0-9]{2}'})}
        self.assertEqual(validate_custom_input('서울-42',spec), '서울-42')
        for value in ('서울-42x',' 서울-42','서울-42\n','서울-4','',42):
            with self.subTest(value=value), self.assertRaises(CustomToolError):
                validate_custom_input(value,spec)

    def test_recursive_lark_and_builtin_import_preserve_input(self):
        spec = {'format':normalize_custom_format({'type':'grammar','syntax':'lark','definition':LARK})}
        self.assertEqual(validate_custom_input('서울 ((42))',spec),'서울 ((42))')
        for value in ('서울 (42','서울 ((42)))','서울 42x','서울  42','서울 42\n'):
            with self.subTest(value=value), self.assertRaises(CustomToolError):
                validate_custom_input(value,spec)

    def test_invalid_grammars_are_rejected_without_diagnostics(self):
        for syntax, definition in (
            ('regex','(?=SECRET).*'),('regex',r'(a)\1'),
            ('lark','start: SECRET'),('lark','%import pathlib.Path\nstart: Path'),
            ('lark','start: "x"\n%declare SECRET'),
        ):
            with self.subTest(syntax=syntax,definition=definition):
                with self.assertRaises(CustomToolError) as error:
                    normalize_custom_format({'type':'grammar','syntax':syntax,'definition':definition})
                self.assertNotIn('SECRET',str(error.exception))

    def test_parser_does_not_backtrack_exponentially_on_nested_regex(self):
        spec = {'format':normalize_custom_format({'type':'grammar','syntax':'regex','definition':'(a+)+b'})}
        started = time.monotonic()
        with self.assertRaises(CustomToolError):
            validate_custom_input('a'*10000+'x',spec)
        self.assertLess(time.monotonic()-started,3)

    def test_grammar_and_text_byte_bounds_and_valid_unicode(self):
        for definition in ('é'*8193, '\ud800'):
            with self.assertRaises(CustomToolError):
                normalize_custom_format({'type':'grammar','syntax':'regex','definition':definition})
        for value in ('é'*131073,'\ud800'):
            with self.assertRaises(CustomToolError):
                validate_custom_input(value,{'format':{'type':'text'}})
        self.assertEqual(validate_custom_input('',{'format':{'type':'text'}}),'')


class CustomToolsTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider=Provider()
        self.settings=ServerSettings(response_store_path=self.root/'responses.sqlite3',tool_attempts=1,upstream_mode='playground')
        self.client=self.enterContext(TestClient(create_app(settings=self.settings,provider=self.provider)))

    def post(self, **options):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Write exact caller data.',
                                                     'tools':[custom()],**options})

    def test_response_call_raw_text_is_stored_verbatim_and_never_executed(self):
        target=self.root/'must-not-exist'
        raw=f'from pathlib import Path\nPath({str(target)!r}).touch()\n'+RAW
        self.provider.answers=[decision(raw)]
        response=self.post(tool_choice={'type':'custom','name':'writer'})
        self.assertEqual(response.status_code,200,response.text)
        payload=response.json()
        call=payload['output'][0]
        self.assertEqual(call['type'],'custom_tool_call')
        self.assertEqual(call['input'],raw)
        self.assertTrue(call['id'].startswith('ctc_'))
        self.assertNotIn('arguments',call)
        self.assertNotIn('content',call)
        self.assertFalse(target.exists())
        self.assertEqual(self.client.get('/v1/responses/'+payload['id']).json(),payload)

    def test_chat_raw_call_and_stream_have_actual_custom_shapes(self):
        tool={'type':'custom','custom':{'name':'writer','format':{'type':'text'}}}
        for stream in (False,True):
            with self.subTest(stream=stream):
                response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'write'}],
                    'tools':[tool],'tool_choice':{'type':'custom','custom':{'name':'writer'}},'stream':stream})
                self.assertEqual(response.status_code,200,response.text)
                if stream:
                    chunks=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
                    call=next(c['choices'][0]['delta']['tool_calls'][0] for c in chunks if c['choices'][0]['delta'].get('tool_calls'))
                else:
                    call=response.json()['choices'][0]['message']['tool_calls'][0]
                self.assertEqual(call['type'],'custom')
                self.assertEqual(call['custom'],{'name':'writer','input':RAW})
                self.assertNotIn('function',call)

    def test_stream_custom_events_preserve_stable_item_identity(self):
        result=events(self.post(stream=True))
        self.assertEqual([e['sequence_number'] for e in result],list(range(len(result))))
        added=next(e for e in result if e['type']=='response.output_item.added')
        delta=next(e for e in result if e['type']=='response.custom_tool_call_input.delta')
        done=next(e for e in result if e['type']=='response.custom_tool_call_input.done')
        final=result[-1]['response']['output'][0]
        self.assertEqual(added['item']['input'],'')
        self.assertNotIn('content',added['item'])
        self.assertEqual(delta['delta'],RAW)
        self.assertEqual(done['input'],RAW)
        self.assertEqual({added['item']['id'],delta['item_id'],done['item_id'],final['id']},{final['id']})

    def test_invalid_input_is_never_published_and_bounded_repair_can_succeed(self):
        tool=custom(format={'type':'grammar','syntax':'regex','definition':'[0-9]{2}'})
        self.provider.answers=[decision('bad')]
        result=events(self.post(tools=[tool],stream=True))
        self.assertEqual(result[-1]['type'],'error')
        self.assertFalse(any(e['type']=='response.output_item.added' for e in result))
        settings=ServerSettings(response_store_path=self.root/'repair.sqlite3',tool_attempts=2)
        provider=Provider()
        provider.answers=[decision('SECRET-invalid'),decision('42')]
        with TestClient(create_app(settings=settings,provider=provider)) as client:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':'42','tools':[tool],'stream':True})
        self.assertNotIn('SECRET-invalid',response.text)
        self.assertEqual(events(response)[-1]['response']['output'][0]['input'],'42')
        self.assertEqual(len(provider.calls),2)

    def test_chat_and_responses_grammar_shapes_both_enforce_format(self):
        grammar={'syntax':'lark','definition':LARK}
        self.provider.answers=[decision('서울 ((42))')]
        response=self.post(tools=[custom(format={'type':'grammar',**grammar})])
        self.assertEqual(response.status_code,200,response.text)
        response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'expression'}],
            'tools':[{'type':'custom','custom':{'name':'writer','format':{'type':'grammar','grammar':grammar}}}]})
        self.assertEqual(response.status_code,200,response.text)
        self.provider.answers=[decision('서울 ((42)))')]
        self.assertEqual(self.post(tools=[custom(format={'type':'grammar',**grammar})]).status_code,502)

    def test_invalid_options_fail_before_download_and_inference(self):
        invalid=[custom(format=value) for value in (42,[],{'type':'invalid'}, {'type':'text','grammar':'ignored'},
            {'type':'grammar','syntax':'regex','definition':'['}, {'type':'grammar','grammar':{'syntax':'regex','definition':'x'}})]
        invalid += [custom(**{'async':'true'}),custom(allowed_callers=['programmatic']),custom(defer_loading=True)]
        with patch('kingogpt.media.download_image',new_callable=AsyncMock) as download:
            for tool in invalid:
                for stream in (False,True):
                    with self.subTest(tool=tool,stream=stream):
                        response=self.post(tools=[tool],stream=stream,input=[{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/x.png'}]}])
                        self.assertEqual(response.status_code,400,response.text)
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls,[])

    def test_named_choice_and_duplicate_names_keep_tool_types_distinct(self):
        function={'type':'function','name':'lookup','parameters':{'type':'object'}}
        for tools,choice in (([custom()],{'type':'function','name':'writer'}),
                             ([custom(),{**function,'name':'writer'}],None)):
            response=self.post(tools=tools,tool_choice=choice)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_mixed_function_custom_batch_and_parallel_policy(self):
        self.provider.answers=[json.dumps({'operations':[{'operation':'op_1','input':RAW},{'operation':'op_2','parameters':{'x':42}}]})]
        tools=[custom(),{'type':'function','name':'lookup','parameters':{'type':'object'}}]
        response=self.post(tools=tools)
        self.assertEqual(response.status_code,200,response.text)
        first,second=response.json()['output']
        self.assertEqual((first['type'],second['type']),('custom_tool_call','function_call'))
        self.assertEqual(first['input'],RAW)
        self.assertEqual(json.loads(second['arguments']),{'x':42})
        rejected=events(self.post(tools=tools,parallel_tool_calls=False,stream=True))
        self.assertFalse(any(e['type']=='response.output_item.added' for e in rejected))
        self.assertEqual(rejected[-1]['type'],'error')

    def test_result_type_ids_pending_and_forks_are_validated_before_inference(self):
        first=self.post().json()
        call=first['output'][0]
        before=len(self.provider.calls)
        bad=[[],[{'type':'function_call_output','call_id':call['call_id'],'output':'wrong kind'}],
             [{'type':'custom_tool_call_output','call_id':'orphan','output':'unknown'}],
             [{'type':'custom_tool_call_output','call_id':call['call_id'],'output':'x'}]*2]
        for input in bad:
            response=self.post(previous_response_id=first['id'],input=input)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(len(self.provider.calls),before)
        self.provider.answers=['complete']
        result={'type':'custom_tool_call_output','call_id':call['call_id'],'output':' actual 42 <!-- result --> '}
        child=self.post(previous_response_id=first['id'],tools=[],input=[result]).json()
        items=self.client.get('/v1/responses/'+child['id']+'/input_items',params={'order':'asc'}).json()['data']
        self.assertEqual(next(i for i in items if i['type']=='custom_tool_call')['input'],RAW)
        self.assertEqual(next(i for i in items if i['type']=='custom_tool_call_output')['output'],result['output'])
        self.assertEqual(self.post(previous_response_id=child['id'],tools=[],input=[result]).status_code,400)
        self.assertEqual(self.post(previous_response_id=first['id'],tools=[],input=[result]).status_code,200)

    def test_async_custom_call_and_independent_answer_survive_restart(self):
        self.provider.answers=[decision(answer='Independent answer 42')]
        first=self.post(tools=[custom(**{'async':True})]).json()
        call,message=first['output']
        self.assertTrue(call['async'])
        self.assertEqual(message['content'][0]['text'],'Independent answer 42')
        provider=Provider()
        provider.answers=['independent 81','done']
        with TestClient(create_app(settings=self.settings,provider=provider)) as client:
            pending=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first['id'],'input':'independent work'})
            self.assertEqual(pending.status_code,200,pending.text)
            final=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':pending.json()['id'],
                'input':[{'type':'custom_tool_call_output','call_id':call['call_id'],'output':'actual result 42'}]})
            self.assertEqual(final.status_code,200,final.text)
        self.assertIn(call['call_id'],provider.calls[0][1] or provider.calls[0][0])

    def test_chat_custom_history_and_store_retain_raw_input(self):
        messages=[{'role':'assistant','content':None,'tool_calls':[{'id':'call_x','type':'custom','custom':{'name':'writer','input':RAW}}]},
                  {'role':'tool','tool_call_id':'call_x','content':'actual caller result'}]
        self.provider.answers=['complete']
        response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':messages,'store':True})
        self.assertEqual(response.status_code,200,response.text)
        stored=self.client.get('/v1/chat/completions/'+response.json()['id']+'/messages').json()['data']
        self.assertEqual(stored[0]['tool_calls'][0]['custom']['input'],RAW)
        self.assertEqual(self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':messages[:1]}).status_code,400)

    def test_custom_result_uploaded_image_is_snapshotted_with_call_identity(self):
        provider=ImageProvider()
        settings=ServerSettings(response_store_path=self.root/'media.sqlite3', upstream_mode='auto')
        with TestClient(create_app(settings=settings,provider=provider)) as client:
            upload=client.post('/v1/files',data={'purpose':'user_data'},files={'file':('result.png',png(),'image/png')}).json()
            items=[{'type':'custom_tool_call','call_id':'custom-image','name':'capture','input':RAW},
                   {'type':'custom_tool_call_output','call_id':'custom-image','output':[
                       {'type':'input_text','text':'actual captured image'}, {'type':'input_image','file_id':upload['id']}]}]
            response=client.post('/v1/responses',json={'model':'kingogpt','input':items})
            self.assertEqual(response.status_code,200,response.text)
            client.delete('/v1/files/'+upload['id'])
            saved=client.get('/v1/responses/'+response.json()['id']+'/input_items',params={'order':'asc'}).json()['data']
        image=saved[1]['output'][1]
        self.assertEqual(base64.b64decode(image['image_url'].split(',',1)[1]),png())
        self.assertNotIn('file_id',image)
        self.assertEqual(saved[1]['call_id'],'custom-image')
        self.assertIn('TOOL RESULT custom-image',provider.calls[0][0])
        self.assertEqual(provider.calls[0][1][0]['data'],png())

    def test_invalid_unicode_custom_history_is_an_api_error(self):
        body={'model':'kingogpt','input':[{'type':'custom_tool_call','call_id':'unicode','name':'writer','input':'\ud800'},
              {'type':'custom_tool_call_output','call_id':'unicode','output':'x'}]}
        response=self.client.post('/v1/responses',content=json.dumps(body,ensure_ascii=True),headers={'Content-Type':'application/json'})
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_background_custom_stream_is_replayable_and_completed_parent_works(self):
        response=self.post(background=True,stream=True)
        result=events(response)
        final=result[-1]['response']
        replay=self.client.get('/v1/responses/'+final['id']+'?stream=true&starting_after=0')
        self.assertEqual(events(replay),result[1:])
        self.assertEqual(final['output'][0]['input'],RAW)
        self.provider.answers=['complete']
        child=self.post(previous_response_id=final['id'],tools=[],input=[{
            'type':'custom_tool_call_output','call_id':final['output'][0]['call_id'],'output':'actual caller result'}])
        self.assertEqual(child.status_code,200,child.text)

    def test_actual_sdk_parses_both_custom_apis_and_stream_event_types(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('SDK is a client-side test dependency')
        def send(request):
            response=self.client.request(request.method,request.url.raw_path.decode(),
                content=request.content,headers=dict(request.headers))
            return httpx.Response(response.status_code,headers=response.headers,content=response.content,request=request)
        with OpenAI(base_url='http://test/v1',api_key='fixture',max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(send))) as sdk:
            response=sdk.responses.create(model='kingogpt',input='raw input',tools=[custom()])
            self.assertEqual(response.output[0].type,'custom_tool_call')
            self.assertEqual(response.output[0].input,RAW)
            stream=sdk.responses.create(model='kingogpt',input='raw input',tools=[custom()],stream=True)
            result=list(stream)
            self.assertEqual(next(e for e in result if e.type=='response.custom_tool_call_input.delta').delta,RAW)
            self.assertEqual(result[-1].response.output[0].input,RAW)
            chat=sdk.chat.completions.create(model='kingogpt',messages=[{'role':'user','content':'raw'}],
                                            tools=[{'type':'custom','custom':{'name':'writer'}}])
            self.assertEqual(chat.choices[0].message.tool_calls[0].type,'custom')
            self.assertEqual(chat.choices[0].message.tool_calls[0].custom.input,RAW)

    def test_cancelled_background_custom_item_keeps_exact_incomplete_input(self):
        app=create_app(settings=ServerSettings(response_store_path=self.root/'cancel.sqlite3'),provider=Provider())
        store=app.state.background_manager.store
        original=store.append
        paused,released=threading.Event(),threading.Event()
        def append(owner,response_id,event):
            result=original(owner,response_id,event)
            if event['type']=='response.custom_tool_call_input.delta':
                paused.set()
                if not released.wait(3):
                    raise AssertionError('Test reader did not release event writer')
            return result
        with patch.object(store,'append',side_effect=append), TestClient(app) as client:
            try:
                response=client.post('/v1/responses',json={'model':'kingogpt','input':'write','tools':[custom()],'background':True})
                self.assertTrue(paused.wait(3))
                cancelled=client.post('/v1/responses/'+response.json()['id']+'/cancel').json()
                self.assertEqual(cancelled['status'],'cancelled')
                self.assertEqual(cancelled['output'][0]['type'],'custom_tool_call')
                self.assertEqual(cancelled['output'][0]['status'],'incomplete')
                self.assertEqual(cancelled['output'][0]['input'],RAW)
            finally:
                released.set()

    def test_mixed_stream_events_satisfy_required_sdk_schemas(self):
        try:
            from openai.types.responses import (
                ResponseCustomToolCallInputDeltaEvent,ResponseCustomToolCallInputDoneEvent,
                ResponseFunctionCallArgumentsDeltaEvent,ResponseFunctionCallArgumentsDoneEvent,
            )
        except ImportError:
            self.skipTest('SDK is a client-side test dependency')
        self.provider.answers=[json.dumps({'operations':[
            {'operation':'op_1','input':RAW},{'operation':'op_2','parameters':{'total':42}}]})]
        response=self.post(tools=[custom(),{'type':'function','name':'record_result','parameters':{'type':'object'}}],stream=True)
        schemas={
            'response.custom_tool_call_input.delta':ResponseCustomToolCallInputDeltaEvent,
            'response.custom_tool_call_input.done':ResponseCustomToolCallInputDoneEvent,
            'response.function_call_arguments.delta':ResponseFunctionCallArgumentsDeltaEvent,
            'response.function_call_arguments.done':ResponseFunctionCallArgumentsDoneEvent,
        }
        checked=[]
        for event in events(response):
            if event['type'] in schemas:
                schemas[event['type']].model_validate(event)
                if event['type']=='response.function_call_arguments.done':
                    # SDK 2.24 requires name; SDK 3.13 no longer declares it.
                    self.assertEqual(event['name'],'record_result')
                checked.append(event['type'])
        self.assertEqual(set(checked),set(schemas))
