"""Caller-owned discovery is typed state, not execution inside the API server."""
import copy
import asyncio
import json
import threading
import tempfile
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from openai import OpenAI

from kingogpt.openai_server import ServerSettings,create_app


SEARCH={'type':'tool_search','execution':'client','description':'Find the caller tool required for the task.',
        'parameters':{'type':'object','properties':{'goal':{'type':'string'}},'required':['goal'],'additionalProperties':False}}


def function(name='lookup',**extra):
    return {'type':'function','name':name,'description':'Look up caller facts.',
        'parameters':{'type':'object','properties':{'key':{'type':'string'}},'required':['key'],'additionalProperties':False},**extra}


class Provider:
    def __init__(self):self.answers=[];self.prompts=[]
    def complete(self,prompt,instruction=None,on_chunk=None):
        self.prompts.append(prompt+(instruction or ''))
        value=self.answers.pop(0)
        return value


class ClientSearchTests(unittest.TestCase):
    def setUp(self):
        self.provider=Provider()
        self.app=create_app(settings=ServerSettings(tool_attempts=1,antislop_mode='off'),provider=self.provider)
        self.client=TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)

    def post(self,**extra):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Find caller lookup, then read sample.',
                                                     'tools':[SEARCH],**extra})

    def search(self,**extra):
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Look up sample'}})]
        response=self.post(**extra)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_actual_strict_sdk_discovers_root_tool_then_caller_result_finishes(self):
        sdk=OpenAI(api_key='fixture',base_url='http://testserver/v1',http_client=self.client,_strict_response_validation=True)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Look up sample'}})]
        first=sdk.responses.create(model='kingogpt',input='Find caller lookup, then read sample.',tools=[SEARCH])
        call=first.output[0]
        self.assertEqual(call.type,'tool_search_call')
        self.assertEqual(call.execution,'client')
        self.assertEqual(call.arguments,{'goal':'Look up sample'})
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        output={'type':'tool_search_output','execution':'client','call_id':call.call_id,'tools':[function(defer_loading=True)]}
        second=sdk.responses.create(model='kingogpt',previous_response_id=first.id,input=[output])
        self.assertEqual((second.output[0].type,second.output[0].namespace,second.output[0].name),('function_call','lookup','lookup'))
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Actual result 42.'})]
        third=sdk.responses.create(model='kingogpt',previous_response_id=second.id,
            input=[{'type':'function_call_output','call_id':second.output[0].call_id,'output':'actual42'}])
        self.assertEqual(third.output_text,'Actual result 42.')
        items=sdk.responses.input_items.list(third.id,order='asc').data
        self.assertEqual(next(item for item in items if item.type=='tool_search_output').tools[0].name,'lookup')
        self.assertEqual(len(self.provider.prompts),3)

    def test_deferred_schema_is_hidden_until_matching_search_output(self):
        hidden=function(defer_loading=True)
        hidden['parameters']['properties']['HIDDEN_PRIVATE_SCHEMA_MARKER']={'type':'string'}
        first=self.search(tools=[SEARCH,{'type':'namespace','name':'crm','description':'Caller CRM.','tools':[hidden]}])
        self.assertNotIn('HIDDEN_PRIVATE_SCHEMA_MARKER',self.provider.prompts[-1])
        self.assertIn('"name":"crm","description":"Caller CRM."',self.provider.prompts[-1])
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        output={'type':'tool_search_output','call_id':first['output'][0]['call_id'],
            'tools':[{'type':'namespace','name':'crm','description':'Caller CRM.','tools':[hidden]}]}
        second=self.post(previous_response_id=first['id'],input=[output],tools=[])
        self.assertEqual(second.status_code,200,second.text)
        self.assertIn('HIDDEN_PRIVATE_SCHEMA_MARKER',self.provider.prompts[-1])
        self.assertEqual(second.json()['output'][0]['namespace'],'crm')

    def test_deferred_search_surfaces_show_descriptions_without_schemas_or_member_names(self):
        root=function('root_searchable',defer_loading=True)
        root['description']='ROOT_SEARCH_DESCRIPTION'
        member=function('HIDDEN_GROUP_MEMBER',defer_loading=True)
        member['description']='HIDDEN_GROUP_MEMBER_DESCRIPTION'
        member['parameters']['properties']['HIDDEN_SCHEMA']={'type':'string'}
        first=self.search(tools=[SEARCH,root,{'type':'namespace','name':'catalog',
            'description':'GROUP_SEARCH_DESCRIPTION','tools':[member]}])
        prompt=self.provider.prompts[-1]
        for visible in ('root_searchable','ROOT_SEARCH_DESCRIPTION','catalog','GROUP_SEARCH_DESCRIPTION'):
            self.assertIn(visible,prompt)
        for hidden in ('HIDDEN_GROUP_MEMBER','HIDDEN_GROUP_MEMBER_DESCRIPTION','HIDDEN_SCHEMA'):
            self.assertNotIn(hidden,prompt)
        self.assertNotIn('_searchable',first['tools'][0])
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'key':'sample'}})]
        attempted=self.post(tools=[SEARCH,root],tool_choice='required')
        self.assertEqual(attempted.status_code,502,attempted.text)

    def test_invalid_search_and_orphan_output_fail_before_media_or_generation(self):
        variants=[{'tools':[{'type':'tool_search','execution':'unknown'}]}, {'tools':[{**SEARCH,'execution':'server'}]},
            {'tools':[{**SEARCH,'parameters':{'$ref':'https://example.com/schema'}}]},
            {'input':[{'type':'tool_search_output','call_id':'missing','tools':[]}]}]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for extra in variants:
                with self.subTest(extra=extra):
                    response=self.post(**extra)
                    self.assertEqual(response.status_code,400,response.text)
            fetch.assert_not_called()
        self.assertEqual(self.provider.prompts,[])

    def test_initial_deferred_root_and_discovered_root_share_one_immutable_schema(self):
        root=function('root_deferred',defer_loading=True)
        first=self.search(tools=[SEARCH,root]);call=first['output'][0]
        changed=copy.deepcopy(root)
        changed['parameters']['properties']['key']['type']='integer'
        before=len(self.provider.prompts)
        invalid=self.post(previous_response_id=first['id'],tools=[SEARCH,root],input=[{
            'type':'tool_search_output','call_id':call['call_id'],'tools':[changed]}])
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),before)
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'key':'sample'}})]
        valid=self.post(previous_response_id=first['id'],tools=[SEARCH,root],input=[{
            'type':'tool_search_output','call_id':call['call_id'],'tools':[root]}])
        self.assertEqual(valid.status_code,200,valid.text)
        output=valid.json()['output'][0]
        self.assertEqual((output['namespace'],output['name']),('root_deferred','root_deferred'))
        self.assertNotIn('Deferred searchable surfaces',self.provider.prompts[-1])

    def test_pending_search_cannot_continue_and_function_cannot_satisfy_its_result(self):
        first=self.search();call=first['output'][0]
        for items in ([{'role':'user','content':'Continue anyway.'}],
                      [{'type':'function_call_output','call_id':call['call_id'],'output':'wrong kind'}]):
            response=self.post(previous_response_id=first['id'],input=items)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(len(self.provider.prompts),1)

    def test_malformed_search_history_fails_before_fetch_or_inference(self):
        base={'type':'tool_search_call','call_id':'call_valid','arguments':{'goal':'Find tools'}}
        variants=[{**base,'call_id':'   '},{**base,'arguments':'{"goal":"Find tools"}'},
                  {**base,'arguments':[]},{**base,'status':'in_progress'},
                  {**base,'execution':'server'},{**base,'name':'tool_search'}]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for item in variants:
                response=self.post(input=[item])
                self.assertEqual(response.status_code,400,response.text)
            fetch.assert_not_called()
        self.assertEqual(self.provider.prompts,[])

    def test_numeric_and_boolean_schema_constants_are_distinct_during_rediscovery(self):
        original=function(defer_loading=True)
        original['parameters']['properties']['key']={'const':1}
        first=self.search(tools=[SEARCH,original]);call=first['output'][0]
        changed=copy.deepcopy(original)
        changed['parameters']['properties']['key']['const']=True
        before=len(self.provider.prompts)
        invalid=self.post(previous_response_id=first['id'],tools=[SEARCH,original],input=[{
            'type':'tool_search_output','call_id':call['call_id'],'tools':[changed]}])
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),before)

    def test_stream_item_events_and_background_replay_preserve_search_arguments(self):
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Look up sample'}})]
        sdk=OpenAI(api_key='fixture',base_url='http://testserver/v1',http_client=self.client,_strict_response_validation=True)
        events=list(sdk.responses.create(model='kingogpt',input='Find a caller tool.',tools=[SEARCH],stream=True,background=True))
        completed=next(e.response for e in events if e.type=='response.completed')
        self.assertEqual(completed.output[0].type,'tool_search_call')
        replay=list(sdk.responses.retrieve(completed.id,stream=True))
        self.assertEqual(next(e.response for e in replay if e.type=='response.completed').output,completed.output)
        self.assertEqual(next(e.item for e in events if e.type=='response.output_item.added').arguments,{})

    def test_search_and_same_named_root_function_keep_distinct_operation_identities(self):
        root=function('tool_search')
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'key':'sample'}})]
        response=self.post(tools=[SEARCH,root])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['type'],'function_call')
        self.assertEqual(response.json()['output'][0]['name'],'tool_search')
        first=self.search(tools=[SEARCH,root])
        self.assertEqual(first['output'][0]['type'],'tool_search_call')

    def test_search_cannot_batch_with_another_operation_or_invent_a_required_finish(self):
        for answer in ({'operations':[{'operation':'op_1','parameters':{'goal':'Find tools'}},
                                    {'operation':'op_2','parameters':{'key':'sample'}}]},
                       {'operation':'finish','answer':'Invented caller facts.'}):
            self.provider.answers=[json.dumps(answer)]
            response=self.post(tools=[SEARCH,function()],tool_choice='required')
            self.assertEqual(response.status_code,502,response.text)

    def test_rediscovery_is_idempotent_and_does_not_replace_an_earlier_schema(self):
        first=self.search()
        declaration=function(defer_loading=True)
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Loaded definitions.'})]
        loaded=self.post(previous_response_id=first['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':first['output'][0]['call_id'],'tools':[declaration]}])
        self.assertEqual(loaded.status_code,200,loaded.text)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Find again'}})]
        second=self.post(previous_response_id=loaded.json()['id'])
        self.assertEqual(second.status_code,200,second.text)
        call=second.json()['output'][0]
        self.assertEqual(call['type'],'tool_search_call')
        changed=copy.deepcopy(declaration)
        changed['parameters']['properties']['key']['type']='integer'
        before=len(self.provider.prompts)
        invalid=self.post(previous_response_id=second.json()['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':call['call_id'],'tools':[changed]}])
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),before)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        valid=self.post(previous_response_id=second.json()['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':call['call_id'],'tools':[declaration]}])
        self.assertEqual(valid.status_code,200,valid.text)
        self.assertEqual(valid.json()['output'][0]['namespace'],'lookup')

    def test_invalid_loaded_catalog_is_rejected_before_fetch_or_background_queuing(self):
        first=self.search();call=first['output'][0]
        bad=function();bad['parameters']={'$ref':'https://example.com/private-schema'}
        variants=[[bad],[{'type':'namespace','name':'crm','description':'CRM','tools':{}}],
                  [function(),function()], [SEARCH]]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for tools in variants:
                response=self.post(previous_response_id=first['id'],background=True,input=[
                    {'type':'tool_search_output','call_id':call['call_id'],'tools':tools},
                    {'role':'user','content':[{'type':'input_image','image_url':'https://example.com/test.png'}]}])
                self.assertEqual(response.status_code,400,response.text)
            fetch.assert_not_called()
        self.assertEqual(len(self.provider.prompts),1)
        count=self.app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_background').fetchone()[0])
        self.assertEqual(count,0)

    def test_loaded_namespace_custom_and_async_definitions_remain_typed(self):
        first=self.search();call=first['output'][0]
        raw=' \t42\n'
        tools=[{'type':'namespace','name':'io','description':'Caller text writer.','tools':[
            {'type':'custom','name':'writer','format':{'type':'text'},'async':True,'defer_loading':True}]}]
        self.provider.answers=[json.dumps({'operation':'op_1','input':raw})]
        loaded=self.post(previous_response_id=first['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':call['call_id'],'tools':tools}])
        self.assertEqual(loaded.status_code,200,loaded.text)
        output=loaded.json()['output'][0]
        self.assertEqual((output['type'],output['namespace'],output['input'],output['async']),('custom_tool_call','io',raw,True))
        self.provider.answers=['Actual caller result received.']
        final=self.post(previous_response_id=loaded.json()['id'],tools=[],tool_choice='none',
            input=[{'type':'custom_tool_call_output','call_id':output['call_id'],'output':'Actual writer result42'}])
        self.assertEqual(final.status_code,200,final.text)

    def test_conversation_survives_response_deletion_and_retained_item_references(self):
        conversation=self.client.post('/v1/conversations',json={}).json()
        first=self.search(conversation=conversation['id'])
        self.client.delete('/v1/responses/'+first['id'])
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Definitions loaded.'})]
        loaded=self.post(conversation=conversation['id'],tools=[],store=False,input=[{'type':'tool_search_output',
            'call_id':first['output'][0]['call_id'],'tools':[function(defer_loading=True)]}])
        self.assertEqual(loaded.status_code,200,loaded.text)
        items=self.client.get('/v1/conversations/'+conversation['id']+'/items',params={'order':'asc'}).json()['data']
        pair=[item for item in items if item['type'] in ('tool_search_call','tool_search_output')]
        self.assertEqual(len(pair),2)
        self.client.delete('/v1/conversations/'+conversation['id'])
        clone=self.client.post('/v1/conversations',json={'items':[{'id':item['id']} for item in pair]})
        self.assertEqual(clone.status_code,200,clone.text)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        continued=self.post(conversation=clone.json()['id'],input='Use the loaded caller tool.',tools=[])
        self.assertEqual(continued.status_code,200,continued.text)
        self.assertEqual(continued.json()['output'][0]['namespace'],'lookup')

    def test_mutable_conversation_deleting_search_call_does_not_orphan_its_output_silently(self):
        conversation=self.client.post('/v1/conversations',json={}).json()
        first=self.search(conversation=conversation['id'])
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Definitions loaded.'})]
        loaded=self.post(conversation=conversation['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':first['output'][0]['call_id'],'tools':[function()]}])
        self.assertEqual(loaded.status_code,200,loaded.text)
        self.client.delete('/v1/conversations/'+conversation['id']+'/items/'+first['output'][0]['id'])
        before=len(self.provider.prompts)
        invalid=self.post(conversation=conversation['id'],input='Continue.',tools=[])
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),before)

    def test_cancelled_background_search_does_not_append_partial_conversation_state(self):
        started=threading.Event();closed=threading.Event()
        async def blocked(*args,**kwargs):
            started.set()
            try:await asyncio.Event().wait()
            finally:closed.set()
        self.provider.complete_async=blocked
        conversation=self.client.post('/v1/conversations',json={'items':[{'role':'user','content':'Original context.'}]}).json()
        pending=self.post(conversation=conversation['id'],background=True)
        self.assertEqual(pending.status_code,200,pending.text)
        self.assertTrue(started.wait(2))
        cancelled=self.client.post('/v1/responses/'+pending.json()['id']+'/cancel')
        self.assertEqual(cancelled.status_code,200,cancelled.text)
        self.assertTrue(closed.wait(2))
        items=self.client.get('/v1/conversations/'+conversation['id']+'/items').json()['data']
        self.assertEqual(len(items),1)

    def test_empty_search_result_is_actual_caller_data_and_does_not_invent_a_callable(self):
        first=self.search()
        self.provider.answers=['No caller tools were found.']
        response=self.post(previous_response_id=first['id'],tools=[],input=[{'type':'tool_search_output',
            'call_id':first['output'][0]['call_id'],'tools':[]}])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['type'],'message')
        self.assertIn('no returned tool definitions',self.provider.prompts[-1])

    def test_loaded_definitions_survive_store_reopen_without_a_process_local_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            settings=ServerSettings(response_store_path=Path(folder)/'responses.db',tool_attempts=1,antislop_mode='off')
            provider=Provider();provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Find tools'}})]
            with TestClient(create_app(settings=settings,provider=provider)) as client:
                first=client.post('/v1/responses',json={'model':'kingogpt','input':'Find lookup.','tools':[SEARCH]}).json()
            provider=Provider();provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
            with TestClient(create_app(settings=settings,provider=provider)) as client:
                response=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first['id'],
                    'input':[{'type':'tool_search_output','call_id':first['output'][0]['call_id'],'tools':[function(defer_loading=True)]}]})
                self.assertEqual(response.status_code,200,response.text)
                second=response.json()
            provider=Provider();provider.answers=[json.dumps({'operation':'finish','answer':'Actual42 received.'})]
            with TestClient(create_app(settings=settings,provider=provider)) as client:
                response=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':second['id'],
                    'input':[{'type':'function_call_output','call_id':second['output'][0]['call_id'],'output':'Actual42'}]})
                self.assertEqual(response.status_code,200,response.text)
                self.assertIn('application function lookup',provider.prompts[-1])

    def test_completed_search_item_references_are_owner_scoped(self):
        owner={'Authorization':'Bearer synthetic-owner-a'}
        other={'Authorization':'Bearer synthetic-owner-b'}
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'goal':'Find tools'}})]
        first=self.client.post('/v1/responses',headers=owner,json={'model':'kingogpt','input':'Find lookup.','tools':[SEARCH]})
        self.assertEqual(first.status_code,200,first.text)
        identity=first.json()['output'][0]['id']
        denied=self.client.post('/v1/conversations',headers=other,json={'items':[{'id':identity}]})
        self.assertEqual(denied.status_code,404,denied.text)
        allowed=self.client.post('/v1/conversations',headers=owner,json={'items':[{'id':identity}]})
        self.assertEqual(allowed.status_code,200,allowed.text)
        self.assertEqual(len(self.provider.prompts),1)
