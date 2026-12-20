"""Hosted discovery loads declared schemas; real caller operations remain external."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings,create_app,_estimated_tokens
from tests.test_tool_search import function


def decision(op=1,**params):return json.dumps({'operation':'op_'+str(op),'parameters':params})
def group(name='crm',tools=None):
    return {'type':'namespace','name':name,'description':name+' caller tools.',
            'tools':[function(defer_loading=True)] if tools is None else tools}


class Provider:
    def __init__(self):self.answers=[];self.calls=[]
    def complete(self,prompt,instruction=None,on_chunk=None,**kwargs):
        raw=self.answers.pop(0);self.calls.append({'prompt':prompt,'instruction':instruction or '',
            'raw':raw,'images':kwargs.get('images')})
        return raw


class HostedSearchTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings=ServerSettings(response_store_path=self.root/'state.sqlite3',tool_attempts=1,antislop_mode='off')
        self.provider=Provider();self.app=create_app(settings=self.settings,provider=self.provider)
        self.client=self.enterContext(TestClient(self.app,headers={'Authorization':'Bearer local'}))
        self.sdk=OpenAI(api_key='local',base_url='http://testserver/v1',http_client=self.client,
                        max_retries=0,_strict_response_validation=True)

    def post(self,**extra):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Look up sample using a caller tool.',
            'tools':[{'type':'tool_search'},group()],**extra})

    def answers(self,path='crm',key='sample'):
        self.provider.answers=[decision(paths=[path]),decision(key=key)]

    def test_actual_strict_sdk_returns_server_pair_then_external_function_and_result(self):
        self.answers()
        response=self.sdk.responses.create(model='kingogpt',input='Look up sample.',tools=[{'type':'tool_search'},group()],tool_choice='required')
        call,loaded,fn=response.output
        self.assertEqual([x.type for x in response.output],['tool_search_call','tool_search_output','function_call'])
        self.assertEqual((call.execution,loaded.execution,call.call_id,loaded.call_id),('server','server',None,None))
        self.assertEqual(call.arguments,{'paths':['crm']})
        self.assertEqual(loaded.tools[0].tools[0].name,'lookup')
        self.assertEqual((fn.namespace,fn.name),('crm','lookup'))
        self.assertEqual(len(self.provider.calls),2)
        # The test application, not the API server, supplies an actual result.
        self.provider.answers=['Actual caller result 42.']
        final=self.sdk.responses.create(model='kingogpt',previous_response_id=response.id,tools=[],tool_choice='none',
            input=[{'type':'function_call_output','call_id':fn.call_id,'output':'Actual caller result 42.'}])
        self.assertEqual(final.output_text,'Actual caller result 42.')
        items=self.sdk.responses.input_items.list(final.id,order='asc').data
        self.assertEqual([x.type for x in items[:4]],['message','tool_search_call','tool_search_output','function_call'])

    def test_hidden_namespace_members_are_loaded_only_after_search_and_eager_members_remain(self):
        hidden=function('HIDDEN_MEMBER',defer_loading=True)
        hidden['parameters']['properties']['PRIVATE_SCHEMA_FIELD']={'type':'string'}
        self.provider.answers=[decision(paths=['crm']),decision(2,key='sample')]
        response=self.post(tools=[{'type':'tool_search'},group(tools=[function('ready'),hidden])],tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        initial=self.provider.calls[0]['prompt']
        self.assertNotIn('HIDDEN_MEMBER',initial);self.assertNotIn('PRIVATE_SCHEMA_FIELD',initial)
        self.assertIn('ready',initial)
        self.assertIn('PRIVATE_SCHEMA_FIELD',self.provider.calls[1]['prompt'])
        self.assertEqual(response.json()['output'][1]['tools'][0]['tools'],[hidden])
        self.assertEqual(response.json()['output'][2]['name'],'HIDDEN_MEMBER')

    def test_distinct_search_rounds_and_multiple_paths_make_monotonic_progress(self):
        self.provider.answers=[decision(paths=['crm']),decision(2,paths=['inventory']),decision(2,key='sample')]
        response=self.post(tools=[{'type':'tool_search'},group(),group('inventory')],tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual([x['type'] for x in response.json()['output']],
            ['tool_search_call','tool_search_output','tool_search_call','tool_search_output','function_call'])
        self.assertEqual(len(self.provider.calls),3)
        self.provider.answers=[decision(paths=['crm','inventory']),decision(2,key='sample')]
        second=self.post(tools=[{'type':'tool_search'},group(),group('inventory')],tool_choice='required')
        self.assertEqual(second.status_code,200,second.text)
        self.assertEqual([x['name'] for x in second.json()['output'][1]['tools']],['crm','inventory'])

    def test_root_custom_async_and_immediate_loaded_identity(self):
        raw='42'
        tool={'type':'custom','name':'writer','format':{'type':'grammar','syntax':'regex','definition':'[0-9]+'},
              'async':True,'defer_loading':True}
        self.provider.answers=[decision(paths=['writer']),json.dumps({'operation':'op_1','input':raw})]
        response=self.post(tools=[{'type':'tool_search','execution':'server'},tool],tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        output=response.json()['output'];self.assertEqual(output[1]['tools'],[tool])
        self.assertEqual((output[2]['namespace'],output[2]['name'],output[2]['input'],output[2]['async']),('writer','writer',raw,True))

    def test_auto_can_finish_or_use_eager_tool_without_discovery_and_none_skips_search(self):
        self.provider.answers=[json.dumps({'operation':'finish','answer':'No operation needed.'})]
        auto=self.post();self.assertEqual(auto.status_code,200,auto.text)
        self.assertEqual([x['type'] for x in auto.json()['output']],['message'])
        self.provider.answers=[decision(2,key='sample')]
        eager=self.post(tools=[{'type':'tool_search'},group(),function('ready')])
        self.assertEqual(eager.status_code,200,eager.text);self.assertEqual(eager.json()['output'][0]['name'],'ready')
        self.provider.answers=['Direct answer.']
        none=self.post(tool_choice='none');self.assertEqual(none.status_code,200,none.text)
        self.assertEqual(len(self.provider.calls),3)

    def test_empty_inventory_does_not_invent_search_results(self):
        self.provider.answers=['No deferred tools.']
        response=self.post(tools=[{'type':'tool_search'}])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual([x['type'] for x in response.json()['output']],['message'])
        invalid=self.post(tools=[{'type':'tool_search'}],tool_choice='required')
        self.assertEqual(invalid.status_code,400,invalid.text)

    def test_invalid_or_ambiguous_inventory_fails_before_media_and_queue(self):
        bad=function(defer_loading=True);bad['parameters']={'$ref':'https://example.com/schema'}
        variants=[[{'type':'tool_search','parameters':{'type':'object'}},group()],
            [{'type':'tool_search'},bad],[{'type':'tool_search'},function('crm',defer_loading=True),group()],
            [{'type':'tool_search','execution':False},group()]]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for tools in variants:
                response=self.post(tools=tools,background=True,input=[{'role':'user','content':[
                    {'type':'input_image','image_url':'https://example.com/image.png'}]}])
                self.assertEqual(response.status_code,400,response.text)
            fetch.assert_not_called()
        self.assertEqual(self.provider.calls,[])
        count=self.app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_background').fetchone()[0])
        self.assertEqual(count,0)

    def test_non_json_inventory_fails_before_generation(self):
        for value in (float('nan'),'\ud800'):
            tool=function(defer_loading=True);tool['parameters']['properties']['key']={'const':value}
            body={'model':'kingogpt','input':'x','tools':[{'type':'tool_search'},tool]}
            response=self.client.post('/v1/responses',content=json.dumps(body),headers={'Content-Type':'application/json'})
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_search_configuration_requires_json_and_unicode_before_inference(self):
        for search in ({'type':'tool_search','description':'\ud800'},
                       {'type':'tool_search','execution':'client','parameters':{'const':float('nan')}}):
            body={'model':'kingogpt','input':'x','tools':[search,group()],'background':True}
            response=self.client.post('/v1/responses',content=json.dumps(body),headers={'Content-Type':'application/json'})
            self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(response.json()['error']['param'],'tools.0')
        self.assertEqual(self.provider.calls,[])

    def test_invalid_paths_repeat_and_search_batch_do_not_become_caller_operations(self):
        variants=[[decision(paths=['missing'])],
            [decision(paths=['crm']),decision(2,paths=['crm'])],
            [json.dumps({'operations':[{'operation':'op_1','parameters':{'paths':['crm']}},
                                      {'operation':'op_2','parameters':{'key':'sample'}}]})]]
        for answers in variants:
            self.provider.answers=answers
            response=self.post(tools=[{'type':'tool_search'},group(),group('other')],tool_choice='required')
            self.assertEqual(response.status_code,502,response.text)

    def test_hosted_history_requires_paired_null_id_items_and_matching_paths(self):
        call={'type':'tool_search_call','execution':'server','call_id':None,'arguments':{'paths':['crm']}}
        result={'type':'tool_search_output','execution':'server','call_id':None,'tools':[group()]}
        variants=[[call],[result],[{**call,'call_id':'invented'},result],
            [{**call,'arguments':{'paths':['crm','crm']}},result],
            [call,{**result,'tools':[group('other')]}],[call,{'role':'user','content':'skip'},result]]
        for items in variants:
            response=self.post(input=items,background=True)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])
        self.provider.answers=[decision(key='sample')]
        valid=self.post(input=[call,result],tools=[],tool_choice='required')
        self.assertEqual(valid.status_code,200,valid.text)

    def test_loaded_definitions_remain_immutable_and_cannot_precede_discovery(self):
        self.answers();first=self.post(tool_choice='required').json()
        output=first['output'];fn=output[-1]
        output.append({'type':'function_call_output','call_id':fn['call_id'],'output':'42'})
        before=[fn,output[-1],*output[:2]]
        invalid=self.post(input=before,tools=[])
        self.assertEqual(invalid.status_code,400,invalid.text)
        changed=function(defer_loading=True);changed['parameters']['properties']['key']={'type':'integer'}
        conflict=self.post(input=output,tools=[{'type':'tool_search'},group(tools=[changed])])
        self.assertEqual(conflict.status_code,400,conflict.text)
        self.assertEqual(len(self.provider.calls),2)

    def test_strict_stream_background_replay_and_sqlite_reopen_keep_all_output_ids(self):
        self.answers()
        events=list(self.sdk.responses.create(model='kingogpt',input='Find sample',tools=[{'type':'tool_search'},group()],
            tool_choice='required',stream=True,background=True))
        final=next(e.response for e in events if e.type=='response.completed')
        added=[e.item for e in events if e.type=='response.output_item.added']
        self.assertEqual([x.type for x in added],['tool_search_call','tool_search_output','function_call'])
        self.assertEqual(added[1].tools,[])
        reopened=create_app(settings=self.settings,provider=Provider())
        with TestClient(reopened) as transport:
            sdk=OpenAI(api_key='local',base_url='http://testserver/v1',http_client=transport,_strict_response_validation=True)
            replay=list(sdk.responses.retrieve(final.id,stream=True))
            self.assertEqual(next(e.response for e in replay if e.type=='response.completed').output,final.output)

    def test_conversation_deletion_of_response_keeps_loaded_tool_definitions(self):
        cid=self.sdk.conversations.create().id;self.answers()
        first=self.sdk.responses.create(model='kingogpt',conversation=cid,input='Find sample',
            tools=[{'type':'tool_search'},group()],tool_choice='required')
        self.sdk.responses.delete(first.id)
        self.provider.answers=[decision(key='again')]
        next_response=self.sdk.responses.create(model='kingogpt',conversation=cid,tools=[],tool_choice='required',
            input=[{'type':'function_call_output','call_id':first.output[-1].call_id,'output':'42'}])
        self.assertEqual((next_response.output[0].name,next_response.output[0].namespace),('lookup','crm'))

    def test_usage_sums_all_native_rounds_including_decision_repair(self):
        self.settings=ServerSettings(tool_attempts=2,antislop_mode='off')
        app=create_app(settings=self.settings,provider=self.provider)
        self.provider.answers=['invalid first decision',decision(paths=['crm']),decision(key='sample')]
        with TestClient(app) as client:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':'x',
                'tools':[{'type':'tool_search'},group()],'tool_choice':'required'})
        self.assertEqual(response.status_code,200,response.text)
        usage=response.json()['usage']
        self.assertEqual(usage['input_tokens'],sum(_estimated_tokens(c['prompt']+c['instruction']) for c in self.provider.calls))
        self.assertEqual(usage['output_tokens'],sum(_estimated_tokens(c['raw']) for c in self.provider.calls))
        self.assertEqual(usage['token_count_source'],'estimated')
        self.assertIn('all_hosted_search_invocations',usage['token_count_scope'])

    def test_resolved_image_snapshot_is_shared_across_search_rounds_without_refetch(self):
        snapshot={'mime':'image/png','data':b'actual-resolved-snapshot','kind':'image'}
        self.answers()
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock,return_value=[snapshot]) as resolve:
            result=self.post(input=[{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/image.png'}]}],tool_choice='required')
        self.assertEqual(result.status_code,200,result.text)
        resolve.assert_awaited_once()
        self.assertEqual(len(self.provider.calls),2)
        self.assertTrue(all(call['images'][0] is snapshot for call in self.provider.calls))

    def test_loaded_schema_context_overflow_stops_before_second_native_generation(self):
        huge=function(defer_loading=True);huge['parameters']['description']='X'*160000
        self.provider.answers=[decision(paths=['crm'])]
        result=self.post(tools=[{'type':'tool_search'},group(tools=[huge])],tool_choice='required')
        self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(result.json()['error']['code'],'context_length_exceeded')
        self.assertEqual(len(self.provider.calls),1)


class HostedSearchLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, *, cancel):
        started=asyncio.Event();stopped=asyncio.Event()
        class PausedProvider:
            calls=0
            async def complete_async(self,prompt,instruction=None,on_chunk=None,**kwargs):
                self.calls+=1
                if self.calls==1:return decision(paths=['crm'])
                started.set()
                try:await asyncio.Event().wait()
                finally:stopped.set()
        provider=PausedProvider()
        app=create_app(settings=ServerSettings(request_timeout=2 if cancel else .04,antislop_mode='off'),provider=provider)
        async with app.router.lifespan_context(app),httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            result=await client.post('/v1/responses',json={'model':'kingogpt','input':'x','background':cancel,
                'tools':[{'type':'tool_search'},group()],'tool_choice':'required'})
            if cancel:
                rid=result.json()['id'];await asyncio.wait_for(started.wait(),1)
                result=await client.post('/v1/responses/'+rid+'/cancel')
                self.assertEqual(result.json()['status'],'cancelled')
                self.assertEqual(result.json()['output'],[])
            else:
                self.assertEqual(result.status_code,504,result.text)
                self.assertEqual(result.json()['error']['code'],'upstream_timeout')
            await asyncio.wait_for(stopped.wait(),1)
        self.assertEqual(provider.calls,2)

    async def test_total_hosted_deadline_cancels_active_native_generation(self):
        await self.run_case(cancel=False)

    async def test_background_cancel_during_loaded_generation_never_publishes_caller_calls(self):
        await self.run_case(cancel=True)
