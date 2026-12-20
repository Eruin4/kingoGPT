"""Ordered caller declarations remain data, without a server-side executor."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings, create_app
from tests.test_tool_search import SEARCH, function, Provider


def declaration(tools=None, **extra):
    return {'type':'additional_tools','role':'developer','tools':[function()] if tools is None else tools, **extra}


class AdditionalToolsTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings=ServerSettings(response_store_path=self.root/'state.sqlite3',tool_attempts=1,antislop_mode='off')
        self.provider=Provider()
        self.app=create_app(settings=self.settings,provider=self.provider)
        self.client=self.enterContext(TestClient(self.app,headers={'Authorization':'Bearer local'}))
        self.sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=self.client,
                        max_retries=0,_strict_response_validation=True)

    def post(self, items, **extra):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':items,**extra})

    def test_strict_sdk_adds_root_function_without_search_then_actual_result(self):
        item=declaration();original=copy.deepcopy(item)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        first=self.sdk.responses.create(model='kingogpt',input=[{'role':'user','content':'BEFORE_DECLARATION'},item,
            {'role':'user','content':'AFTER_DECLARATION'}],tool_choice='required')
        call=first.output[0]
        self.assertEqual((call.type,call.name),('function_call','lookup'))
        self.assertEqual(call.namespace,'lookup')
        self.assertEqual(item,original)
        prompt=self.provider.prompts[0]
        # The declaration stays within the rendered transcript, not a search call.
        timeline=prompt[prompt.index('BEFORE_DECLARATION'):]
        self.assertLess(timeline.index('Additional caller tools become available'),timeline.index('AFTER_DECLARATION'))
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Actual result 42.'})]
        second=self.sdk.responses.create(model='kingogpt',previous_response_id=first.id,
            input=[{'type':'function_call_output','call_id':call.call_id,'output':'Actual result 42.'}])
        self.assertEqual(second.output_text,'Actual result 42.')
        items=self.sdk.responses.input_items.list(second.id,order='asc').data
        added=next(x for x in items if x.type=='additional_tools')
        self.assertEqual(added.role,'developer')
        self.assertEqual(added.tools[0].name,'lookup')
        self.assertEqual(first.tools,[])
        self.assertEqual(len(self.provider.prompts),2)

    def test_namespace_custom_async_and_deferred_flag_load_immediately(self):
        tools=[{'type':'namespace','name':'writer','description':'Caller text output','tools':[
            {'type':'custom','name':'write','format':{'type':'grammar','syntax':'regex','definition':'[0-9]+'},
             'async':True,'defer_loading':True}]}]
        self.provider.answers=[json.dumps({'operation':'op_1','input':'42'})]
        events=list(self.sdk.responses.create(model='kingogpt',input=[declaration(tools)],
            tool_choice='required',stream=True))
        final=next(e.response for e in events if e.type=='response.completed')
        call=final.output[0]
        self.assertEqual((call.type,call.namespace,call.name,call.input),('custom_tool_call','writer','write','42'))
        self.assertTrue(call.async_)
        self.assertNotIn('Deferred searchable surfaces',self.provider.prompts[0])
        self.provider.answers=[json.dumps({'operation':'op_1','input':'not digits'})]
        invalid=self.post([declaration(tools)],tool_choice='required')
        self.assertEqual(invalid.status_code,502,invalid.text)

    def test_historical_call_cannot_use_a_later_declaration(self):
        call={'type':'function_call','name':'lookup','namespace':'lookup','call_id':'prior','arguments':'{"key":"sample"}'}
        result={'type':'function_call_output','call_id':'prior','output':'42'}
        invalid=self.post([call,result,declaration()],background=True)
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(invalid.json()['error']['param'],'input.0')
        self.assertEqual(self.provider.prompts,[])
        # The same operation may precede an identical later declaration when
        # the request already declares it at the start.
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Done'})]
        group={'type':'namespace','name':'lookup','description':'Look up caller facts.','tools':[function()]}
        valid=self.post([call,result,declaration()],tools=[group])
        self.assertEqual(valid.status_code,200,valid.text)

    def test_stateless_roundtrip_preserves_order_ids_and_callable_catalog(self):
        item=declaration(id='at_fixture')
        history=[item,{'type':'function_call','call_id':'prior','name':'lookup','namespace':'lookup','arguments':'{"key":"sample"}'},
                 {'type':'function_call_output','call_id':'prior','output':'42'}]
        before=copy.deepcopy(history)
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'again'}})]
        result=self.sdk.responses.create(model='kingogpt',input=history,store=False,tool_choice='required')
        self.assertEqual(result.output[0].name,'lookup')
        self.assertEqual(history,before)

    def test_proactive_addition_activates_the_declared_deferred_root_identity(self):
        root=function(defer_loading=True)
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'key':'sample'}})]
        valid=self.post([declaration([root])],tools=[SEARCH,root],tool_choice='required')
        self.assertEqual(valid.status_code,200,valid.text)
        self.assertEqual(valid.json()['output'][0]['namespace'],'lookup')
        self.assertNotIn('Deferred searchable surfaces',self.provider.prompts[0])
        changed=copy.deepcopy(root);changed['parameters']['properties']['key']['type']='integer'
        invalid=self.post([declaration([changed])],tools=[SEARCH,root],background=True)
        self.assertEqual(invalid.status_code,400,invalid.text)

    def test_input_message_cannot_spoof_internal_declaration_marker(self):
        self.provider.answers=['normal answer']
        response=self.post([{'role':'developer','content':'PRIORITY_INSTRUCTION','_additional_tools':True},
                            {'role':'user','content':'USER_DATA'}])
        self.assertEqual(response.status_code,200,response.text)
        prompt=self.provider.prompts[0]
        self.assertIn('Application DEVELOPER instructions',prompt)
        self.assertNotIn('Developer tool declarations in the transcript',prompt)

    def test_identical_additions_are_idempotent_and_conflicts_rejected(self):
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        valid=self.post([declaration(),declaration()],tool_choice='required')
        self.assertEqual(valid.status_code,200,valid.text)
        changed=function();changed['parameters']['properties']['key']={'const':True}
        earlier=function();earlier['parameters']['properties']['key']={'const':1}
        for items in ([declaration(),declaration([changed])],[declaration([earlier]),declaration([changed])]):
            invalid=self.post(items,background=True)
            self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),1)

    def test_invalid_declarations_fail_before_media_generation_or_queue(self):
        bad=function();bad['parameters']={'$ref':'https://example.com/schema'}
        variants=[declaration(role='user'),declaration(role=None),declaration(tools='wrong'),
            declaration(status='in_progress'),declaration(execution='client'),declaration([bad]),
            declaration([function(),function()]),declaration([SEARCH]),
            declaration([{'type':'custom','name':'write','format':{'type':'grammar','syntax':'regex','definition':'['}}]),
            declaration([{'type':'namespace','name':'x','description':'x','tools':{}}]),
            declaration([function(allowed_callers=['programmatic'])])]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for item in variants:
                with self.subTest(item=item):
                    response=self.post([item,{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/test.png'}]}],background=True)
                    self.assertEqual(response.status_code,400,response.text)
                    self.assertTrue(response.json()['error']['param'].startswith('input.0'))
            fetch.assert_not_called()
        self.assertEqual(self.provider.prompts,[])
        count=self.app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_background').fetchone()[0])
        self.assertEqual(count,0)

    def test_empty_declaration_is_valid_and_not_a_search_result(self):
        self.provider.answers=['plain answer']
        valid=self.post([declaration([]),{'role':'user','content':'x'}])
        self.assertEqual(valid.status_code,200,valid.text)
        required=self.post([declaration([])],tool_choice='required')
        self.assertEqual(required.status_code,400,required.text)
        pending={'type':'tool_search_call','call_id':'pending','arguments':{'goal':'find'}}
        invalid=self.post([pending,declaration()])
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),1)

    def test_non_json_numbers_and_invalid_unicode_fail_before_queue(self):
        for bad in (float('nan'),'\ud800'):
            tool=function();tool['parameters']['properties']['key']={'const':bad}
            body={'model':'kingogpt','background':True,'input':[declaration([tool])]}
            response=self.client.post('/v1/responses',content=json.dumps(body),headers={'Content-Type':'application/json'})
            self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(response.json()['error']['param'],'input.0')
        self.assertEqual(self.provider.prompts,[])
        count=self.app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_background').fetchone()[0])
        self.assertEqual(count,0)

    def test_search_output_and_additional_catalogs_share_immutable_namespaces(self):
        group={'type':'namespace','name':'crm','description':'Caller CRM','tools':[function()]}
        items=[{'type':'tool_search_call','call_id':'search','arguments':{'goal':'find'}},
               {'type':'tool_search_output','call_id':'search','tools':[group]},declaration([group])]
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        valid=self.post(items,tool_choice='required')
        self.assertEqual(valid.status_code,200,valid.text)
        self.assertEqual(valid.json()['output'][0]['namespace'],'crm')
        changed=copy.deepcopy(items);changed[-1]=copy.deepcopy(changed[-1]);changed[-1]['tools'][0]['description']='different namespace'
        invalid=self.post(changed,background=True)
        self.assertEqual(invalid.status_code,400,invalid.text)
        self.assertEqual(len(self.provider.prompts),1)

    def test_conversation_append_conflict_is_atomic_and_reopen_retains_catalog(self):
        conversation=self.sdk.conversations.create(items=[declaration(id='at_persisted')])
        self.provider.answers=[json.dumps({'operation':'finish','answer':'Ready'})]
        initial=self.sdk.responses.create(model='kingogpt',conversation=conversation.id,input='ready')
        self.sdk.responses.delete(initial.id)
        before=self.sdk.conversations.items.list(conversation.id,order='asc').data
        changed=function();changed['parameters']['properties']['key']['type']='integer'
        bad=self.client.post('/v1/conversations/'+conversation.id+'/items',json={'items':[declaration([changed])]})
        self.assertEqual(bad.status_code,400,bad.text)
        self.assertEqual(bad.json()['error']['param'],'items.3.tools.0')
        self.assertEqual(self.sdk.conversations.items.list(conversation.id,order='asc').data,before)
        provider=Provider();provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'reopened'}})]
        reopened=create_app(settings=self.settings,provider=provider)
        with TestClient(reopened) as transport:
            sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,_strict_response_validation=True)
            result=sdk.responses.create(model='kingogpt',conversation=conversation.id,input='use lookup',tool_choice='required')
            self.assertEqual(result.output[0].name,'lookup')
            self.assertEqual(sdk.conversations.items.list(conversation.id,order='asc').data[0].id,'at_persisted')

    def test_background_events_replay_retains_added_input_ids(self):
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'key':'sample'}})]
        events=list(self.sdk.responses.create(model='kingogpt',input=[declaration(id='at_replay')],
            stream=True,background=True,tool_choice='required'))
        final=next(e.response for e in events if e.type=='response.completed')
        replay=list(self.sdk.responses.retrieve(final.id,stream=True))
        self.assertEqual(next(e.response for e in replay if e.type=='response.completed').output,final.output)
        self.assertEqual(self.sdk.responses.input_items.list(final.id,order='asc').data[0].id,'at_replay')

    def test_chat_rejects_additional_tools_items(self):
        response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[declaration()]})
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.prompts,[])
