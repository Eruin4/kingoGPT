"""Deprecated Chat wire fields reuse validated decisions without caller execution."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from openai import OpenAI

from kingogpt import legacy_chat
from kingogpt.exceptions import NativeIncompleteError
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.response_store import ResponseStore


def settings(**kw):
    return ServerSettings(response_store_path=':memory:',upstream_mode='playground',antislop_mode='off',**kw)


def function():
    return {'name':'record','parameters':{'type':'object','properties':{'key':{'type':'string'}},
        'required':['key'],'additionalProperties':False}}


def request(**kw):
    return {'model':'kingogpt','messages':[{'role':'user','content':'Propose a caller record.'}],
        'functions':[function()],'function_call':{'name':'record'},**kw}


def decision(key='left'):
    return json.dumps({'operation':'op_1','parameters':{'key':key}})


class Provider:
    def __init__(self,answers):self.answers=list(answers);self.calls=[]
    async def complete_async(self,prompt,instruction=None,on_chunk=None):
        self.calls.append((prompt,instruction))
        result=self.answers.pop(0)
        if isinstance(result,Exception):raise result
        if on_chunk:await on_chunk(result)
        return result


def sdk(http):
    return OpenAI(api_key='local',base_url='http://testserver/v1',http_client=http,max_retries=0,_strict_response_validation=True)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']


class LegacyChatTests(unittest.TestCase):
    def test_original_sdk_named_functions_return_independent_legacy_choices(self):
        provider=Provider([decision('left'),decision('right')])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            result=sdk(http).chat.completions.create(**request(n=2,logprobs=False,logit_bias={}))
        self.assertEqual([c.index for c in result.choices],[0,1])
        self.assertEqual([json.loads(c.message.function_call.arguments)['key'] for c in result.choices],['left','right'])
        self.assertTrue(all(c.finish_reason=='function_call' and c.message.tool_calls is None and c.logprobs is None for c in result.choices))
        self.assertEqual(len(provider.calls),2)
        self.assertIn('record',provider.calls[0][0])

    def test_sdk_stream_helper_accumulates_function_call_and_all_stored_choices(self):
        provider=Provider([decision('left'),decision('right')])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            client=sdk(http)
            with client.chat.completions.stream(**request(n=2,store=True,stream_options={'include_usage':True})) as stream:
                items=list(stream);result=stream.get_final_completion()
            self.assertEqual([json.loads(c.message.function_call.arguments)['key'] for c in result.choices],['left','right'])
            chunks=[e.chunk for e in items if e.type=='chunk']
            self.assertEqual(chunks[-1].choices,[])
            self.assertIsNotNone(chunks[-1].usage)
            deltas=[c.delta for chunk in chunks for c in chunk.choices if c.delta.function_call]
            self.assertEqual(len(deltas),2)
            self.assertTrue(all(d.tool_calls is None and d.function_call.name=='record' for d in deltas))
            stored=client.chat.completions.retrieve(result.id)
            self.assertEqual([c.message.function_call for c in stored.choices],[c.message.function_call for c in result.choices])
            self.assertEqual([c.finish_reason for c in stored.choices],['function_call']*2)
            raw=http.get('/v1/chat/completions/'+result.id,headers={'Authorization':'Bearer local'}).json()
            self.assertNotIn('call_legacy_',json.dumps(raw))

    def test_auto_default_can_choose_function_or_finish_with_one_operation(self):
        for answer,calling in [(decision(),True),(json.dumps({'operation':'finish','answer':'already known'}),False)]:
            provider=Provider([answer])
            body=request();body.pop('function_call')
            with self.subTest(calling=calling),TestClient(create_app(settings=settings(),provider=provider)) as http:
                choice=sdk(http).chat.completions.create(**body).choices[0]
                self.assertEqual(choice.finish_reason,'function_call' if calling else 'stop')
                self.assertEqual(choice.message.function_call is not None,calling)
                if not calling:self.assertEqual(choice.message.content,'already known')

    def test_none_choice_removes_callable_catalog_without_inventing_a_function(self):
        provider=Provider(['caller controlled'])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            result=sdk(http).chat.completions.create(**request(function_call='none'))
        self.assertEqual(result.choices[0].message.content,'caller controlled')
        self.assertIsNone(result.choices[0].message.function_call)
        self.assertNotIn('op_1',provider.calls[0][0])

    def test_default_none_and_explicit_auto_without_functions_remain_text_only(self):
        for choice in ['none','auto']:
            provider=Provider(['no function'])
            body=request(function_call=choice);body.pop('functions')
            with self.subTest(choice=choice),TestClient(create_app(settings=settings(),provider=provider)) as http:
                result=sdk(http).chat.completions.create(**body)
                self.assertEqual(result.choices[0].message.content,'no function')
                self.assertIsNone(result.choices[0].message.function_call)

    def test_legacy_history_roundtrip_preserves_caller_body_and_function_results(self):
        history=[{'role':'user','name':'author_17','content':'Record.'},
            {'role':'assistant','content':None,'function_call':{'name':'record','arguments':'{"key":"서울\\t"}'}},
            {'role':'function','name':'record','content':'  REC_서울😀\\t\t\n  '},
            {'role':'user','content':'Read the actual result.'}]
        body=request(messages=history,function_call='none',store=True);before=copy.deepcopy(body)
        provider=Provider(['REC_서울'])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            result=sdk(http).chat.completions.create(**body)
            raw=http.get('/v1/chat/completions/'+result.id+'/messages',headers={'Authorization':'Bearer local'},params={'order':'asc'}).json()['data']
        self.assertEqual(body,before)
        self.assertEqual([m['role'] for m in raw],[m['role'] for m in history])
        self.assertEqual(raw[1]['function_call'],history[1]['function_call'])
        self.assertEqual(raw[2]['content'],history[2]['content'])
        self.assertIn(history[2]['content'],provider.calls[0][0])
        self.assertIn('call_legacy_1',provider.calls[0][0])

    def test_legacy_history_can_continue_with_modern_tools_and_modern_output(self):
        history=[{'role':'assistant','content':None,'function_call':{'name':'record','arguments':'{}'}},
            {'role':'function','name':'record','content':'actual old result'},{'role':'user','content':'Choose next.'}]
        provider=Provider([decision()])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            result=sdk(http).chat.completions.create(model='kingogpt',messages=history,
                tools=[{'type':'function','function':function()}],tool_choice='required')
        choice=result.choices[0]
        self.assertEqual(choice.finish_reason,'tool_calls')
        self.assertIsNone(choice.message.function_call)
        self.assertEqual(choice.message.tool_calls[0].function.name,'record')
        self.assertIn('actual old result',provider.calls[0][0])

    def test_private_history_ids_avoid_all_modern_call_ids_without_mutation(self):
        messages=[{'role':'user','content':'start'},
            {'role':'assistant','function_call':{'name':'record','arguments':'{}'}},
            {'role':'function','name':'record','content':'first'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'call_legacy_1','type':'function','function':{'name':'record','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'call_legacy_1','content':'second'}]
        body={'messages':messages};before=copy.deepcopy(body)
        normalized,_=legacy_chat.normalize(body)
        self.assertEqual(body,before)
        self.assertEqual(normalized['messages'][1]['tool_calls'][0]['id'],'call_legacy_1_')
        self.assertEqual(normalized['messages'][2]['tool_call_id'],'call_legacy_1_')
        self.assertEqual(normalized['messages'][3]['tool_calls'][0]['id'],'call_legacy_1')

    def test_null_function_result_is_empty_in_context_and_null_in_stored_input(self):
        history=[{'role':'assistant','function_call':{'name':'record','arguments':'{}'}},
            {'role':'function','name':'record','content':None},{'role':'user','content':'Continue.'}]
        provider=Provider(['empty result'])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            response=http.post('/v1/chat/completions',json=request(messages=history,function_call='none',store=True))
            self.assertEqual(response.status_code,200,response.text)
            stored=http.get('/v1/chat/completions/'+response.json()['id']+'/messages',params={'order':'asc'}).json()['data']
            self.assertIsNone(stored[1]['content'])

    def test_invalid_legacy_history_rejects_before_media_inference_and_storage(self):
        assistant={'role':'assistant','function_call':{'name':'record','arguments':'{}'}}
        cases=[([assistant],'messages.0.function_call'),
            ([assistant,{'role':'user','content':'skip'}],'messages.1'),
            ([assistant,{'role':'function','name':'wrong','content':'x'}],'messages.1.name'),
            ([{'role':'function','name':'record','content':'orphan'}],'messages.0.name'),
            ([{'role':'user','content':'x','function_call':{'name':'record','arguments':'{}'}}],'messages.0.function_call'),
            ([{'role':'assistant','function_call':{'name':'record','arguments':{}}}],'messages.0.function_call.arguments'),
            ([assistant,{'role':'function','name':'record','content':[]}],'messages.1.content'),
            ([{**assistant,'tool_calls':[]}],'messages.0.function_call')]
        provider=Provider([]);app=create_app(settings=settings(),provider=provider)
        with TestClient(app) as http,patch('kingogpt.openai_server.prepare_images') as media:
            for history,param in cases:
                with self.subTest(param=param):
                    response=http.post('/v1/chat/completions',json=request(messages=history,store=True))
                    self.assertEqual(response.status_code,400,response.text)
                    self.assertEqual(response.json()['error']['param'],param)
            media.assert_not_called();self.assertEqual(provider.calls,[]);self.assertIsNone(app.state.response_store._db)

    def test_bad_definitions_choices_and_modern_legacy_conflicts_have_public_params(self):
        cases=[({'functions':None},'functions'),({'functions':[None]},'functions.0'),
            ({'functions':[{'name':'bad name'}]},'functions.0.name'),
            ({'functions':[function(),function()]},'functions.1.name'),
            ({'functions':[{**function(),'description':None}]},'functions.0.description'),
            ({'function_call':None},'function_call'),({'function_call':'required'},'function_call'),
            ({'function_call':{'name':'missing'}},'function_call.name'),
            ({'tools':[]},'functions'),({'tool_choice':'none'},'functions'),
            ({'functions':[{**function(),'parameters':{'$ref':'https://invalid/schema'}}]},'functions.0.parameters')]
        provider=Provider([])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            for extra,param in cases:
                response=http.post('/v1/chat/completions',json=request(**extra))
                self.assertEqual(response.status_code,400,(extra,response.text))
                self.assertEqual(response.json()['error']['param'],param)
        self.assertEqual(provider.calls,[])

    def test_omitted_parameters_define_empty_list_and_repair_extra_arguments(self):
        provider=Provider([decision(),json.dumps({'operation':'op_1','parameters':{}})])
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            result=sdk(http).chat.completions.create(**request(functions=[{'name':'record'}]))
        self.assertEqual(json.loads(result.choices[0].message.function_call.arguments),{})
        self.assertEqual(len(provider.calls),2)
        self.assertIn('could not validate',provider.calls[1][0])

    def test_auto_multiple_decisions_are_repaired_to_one_legacy_call(self):
        multi=json.dumps({'operations':[{'operation':'op_1','parameters':{'key':'a'}},{'operation':'op_1','parameters':{'key':'b'}}]})
        provider=Provider([multi,decision()]);body=request();body.pop('function_call')
        with TestClient(create_app(settings=settings(),provider=provider)) as http:
            choice=sdk(http).chat.completions.create(**body).choices[0]
        self.assertEqual(choice.finish_reason,'function_call');self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(len(provider.calls),2)

    def test_explicit_native_incomplete_never_projects_a_partial_function_call(self):
        for streaming in [False,True]:
            provider=Provider([NativeIncompleteError('length','{"operation":"op_1",')])
            with self.subTest(stream=streaming),TestClient(create_app(settings=settings(),provider=provider)) as http:
                response=http.post('/v1/chat/completions',json=request(stream=streaming,store=True))
                if streaming:
                    chunks=events(response);rid=chunks[0]['id']
                    self.assertFalse(any(c['delta'].get('function_call') for e in chunks for c in e['choices']))
                    payload=http.get('/v1/chat/completions/'+rid).json()
                else:payload=response.json()
                self.assertEqual(payload['choices'][0]['finish_reason'],'length')
                self.assertIsNone(payload['choices'][0]['message'].get('function_call'))
                self.assertNotIn('op_1',response.text)

    def test_all_legacy_choices_and_raw_history_survive_database_reopen(self):
        with tempfile.TemporaryDirectory() as root:
            config=ServerSettings(response_store_path=Path(root)/'state.sqlite3',upstream_mode='playground',antislop_mode='off')
            history=[{'role':'assistant','function_call':{'name':'record','arguments':'{}'}},
                {'role':'function','name':'record','content':'REC_123'},{'role':'user','content':'Next.'}]
            with TestClient(create_app(settings=config,provider=Provider([decision('left'),decision('right')]))) as http:
                record=http.post('/v1/chat/completions',json=request(messages=history,n=2,stream=False,store=True)).json()
                original=http.get('/v1/chat/completions/'+record['id']+'/messages',params={'order':'asc'}).json()
            provider=Provider([])
            with TestClient(create_app(settings=config,provider=provider)) as http:
                self.assertEqual(http.get('/v1/chat/completions/'+record['id']).json(),record)
                self.assertEqual(http.get('/v1/chat/completions/'+record['id']+'/messages',params={'order':'asc'}).json(),original)
                self.assertEqual(http.delete('/v1/chat/completions/'+record['id']).status_code,200)
                self.assertEqual(http.get('/v1/chat/completions/'+record['id']).status_code,404)
            self.assertEqual(provider.calls,[])

    def test_sdk_disabled_logprobs_and_empty_bias_are_noops_for_both_delivery_modes(self):
        for streaming in [False,True]:
            for extra in [{'logprobs':False},{'logit_bias':{}},{'logprobs':False,'logit_bias':{}}]:
                provider=Provider(['exact answer','second answer'])
                with self.subTest(stream=streaming,extra=extra),TestClient(create_app(settings=settings(),provider=provider)) as http:
                    client=sdk(http);body={'model':'kingogpt','messages':[{'role':'user','content':'answer'}],'n':2,**extra}
                    if streaming:
                        with client.chat.completions.stream(**body) as stream:
                            list(stream);result=stream.get_final_completion()
                    else:result=client.chat.completions.create(**body)
                    self.assertEqual([c.message.content for c in result.choices],['exact answer','second answer'])
                    self.assertTrue(all(c.logprobs is None for c in result.choices))
                self.assertEqual(len(provider.calls),2)

    def test_requested_logprobs_bias_and_responses_unknown_controls_remain_rejected(self):
        provider=Provider([]);app=create_app(settings=settings(),provider=provider)
        with TestClient(app) as http,patch('kingogpt.openai_server.prepare_images') as media:
            for name,values in [('logprobs',[True,0,'false',[],{}]),('logit_bias',[False,[],{'17':1},{'17':0}])]:
                for value in values:
                    response=http.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'no dispatch'}],name:value})
                    self.assertEqual(response.status_code,400,response.text)
                    self.assertEqual(response.json()['error']['param'],name)
            for name,value in [('functions',[function()]),('function_call','none'),('logprobs',False),('logit_bias',{})]:
                response=http.post('/v1/responses',json={'model':'kingogpt','input':'no dispatch',name:value})
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(response.json()['error']['param'],name)
            media.assert_not_called();self.assertEqual(provider.calls,[]);self.assertIsNone(app.state.response_store._db)


class LegacyChatLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_during_second_buffered_legacy_choice_never_stores_or_starts_third(self):
        class Pending:
            def __init__(self):self.calls=0;self.started=asyncio.Event();self.cancelled=False
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                self.calls+=1
                if self.calls==1:return decision()
                try:
                    self.started.set();await asyncio.Event().wait()
                finally:self.cancelled=True
        for streaming in [False,True]:
            provider=Pending();store=ResponseStore(':memory:');app=create_app(settings=settings(),provider=provider,response_store=store)
            sent=False
            async def receive():
                nonlocal sent
                if not sent:
                    sent=True
                    return {'type':'http.request','body':json.dumps(request(n=3,stream=streaming,store=True)).encode(),'more_body':False}
                await provider.started.wait();return {'type':'http.disconnect'}
            async def send(message):pass
            scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.3'},'method':'POST','path':'/v1/chat/completions',
                'raw_path':b'/v1/chat/completions','root_path':'','query_string':b'','scheme':'http','http_version':'1.1',
                'headers':[(b'content-type',b'application/json')],'server':('test',80),'client':('test',123)}
            await asyncio.wait_for(app(scope,receive,send),2)
            self.assertTrue(provider.cancelled);self.assertEqual(provider.calls,2);self.assertIsNone(store._db);store.close()

    async def test_legacy_choices_share_overall_deadline_and_do_not_store_partial_record(self):
        class Slow:
            def __init__(self):self.calls=0;self.cancelled=False
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                self.calls+=1
                if self.calls==1:return decision()
                try:await asyncio.Event().wait()
                finally:self.cancelled=True
        provider=Slow();app=create_app(settings=settings(request_timeout=.03),provider=provider)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as http:
            response=await http.post('/v1/chat/completions',json=request(n=3,store=True))
            self.assertEqual(response.status_code,504,response.text)
            self.assertTrue(provider.cancelled);self.assertEqual(provider.calls,2);self.assertIsNone(app.state.response_store._db)
