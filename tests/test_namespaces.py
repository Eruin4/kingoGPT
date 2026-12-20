"""Namespace identity survives same-name calls, history, streaming and storage."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch

from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings,create_app
from kingogpt.tool_protocol import ToolProtocolError,parse_decision


def function(name='lookup',value=42):
    return {'type':'function','name':name,'parameters':{'type':'object','properties':{'value':{'const':value}},'required':['value'],'additionalProperties':False}}


def group(name,tools=None):
    return {'type':'namespace','name':name,'description':f'Operations for {name}.','tools':tools if tools is not None else [function()]}


class Provider:
    def __init__(self):
        self.calls=[]
        self.answers=[json.dumps({'operation':'op_1','parameters':{'value':42}})]
    def complete(self,prompt,instruction=None,on_chunk=None):
        self.calls.append(prompt)
        text=self.answers.pop(0) if len(self.answers)>1 else self.answers[0]
        if on_chunk:on_chunk(text)
        return text


class NamespaceTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider=Provider()
        self.settings=ServerSettings(response_store_path=self.root/'responses.sqlite3',tool_attempts=1)
        self.app=create_app(settings=self.settings,provider=self.provider)
        self.client=self.enterContext(TestClient(self.app))
        self.tools=[group('crm',[function(value=11)]),group('billing'),function(value=73)]

    def post(self,**body):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Use the actual caller tools.',
            'tools':self.tools,'tool_choice':'required',**body})

    def test_same_name_in_two_groups_and_root_uses_exact_schema_and_identity(self):
        original=copy.deepcopy(self.tools)
        for operation,namespace,value in [('op_1','crm',11),('op_2','billing',42),('op_3',None,73)]:
            with self.subTest(operation=operation):
                self.provider.answers=[json.dumps({'operation':operation,'parameters':{'value':value}})]
                result=self.post();self.assertEqual(result.status_code,200,result.text)
                payload=result.json();call=payload['output'][0]
                self.assertEqual(call.get('namespace'),namespace)
                self.assertEqual(call['name'],'lookup')
                self.assertEqual(json.loads(call['arguments']),{'value':value})
                self.assertEqual(payload['tools'],original)
        self.assertEqual(self.tools,original)
        self.assertIn('Operations for billing.',self.provider.calls[-1])
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'value':42}})]
        self.assertEqual(self.post().status_code,502)  # billing schema must not overwrite CRM.

    def test_direct_protocol_envelopes_cannot_drop_or_forge_scope(self):
        tools=[{'type':'function','namespace':'crm','function':{'name':'lookup','parameters':function()['parameters']}},
               {'type':'function','namespace':'billing','function':{'name':'lookup','parameters':function()['parameters']}}]
        for raw in ({'type':'function','name':'lookup','arguments':{'value':42}},
                    {'type':'function','namespace':'unknown','name':'lookup','arguments':{'value':42}}):
            with self.assertRaises(ToolProtocolError):parse_decision(json.dumps(raw),tools)
        for raw in ({'type':'function','namespace':'crm','name':'lookup','arguments':{'value':42}},
                    {'tool_calls':[{'type':'function','namespace':'crm','function':{'name':'lookup','arguments':'{"value":42}'}}]}):
            call=parse_decision(json.dumps(raw),tools)['tool_calls'][0]
            self.assertEqual(call['namespace'],'crm')

    def test_root_named_and_allowed_choices_do_not_alias_group_members(self):
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'value':73}})]
        for choice in ({'type':'function','name':'lookup'},
                       {'type':'allowed_tools','mode':'required','tools':[{'type':'function','name':'lookup'}]}):
            result=self.post(tool_choice=choice);self.assertEqual(result.status_code,200,result.text)
            self.assertNotIn('namespace',result.json()['output'][0])
            self.assertNotIn('Namespace identity:',self.provider.calls[-1])
        rejected=self.post(tools=[group('crm')],tool_choice={'type':'function','name':'lookup'})
        self.assertEqual(rejected.status_code,400)
        rejected=self.post(tool_choice={'type':'function','name':'lookup','namespace':'crm'})
        self.assertEqual(rejected.status_code,400)  # no invented SDK selector extension.

    def test_custom_and_async_members_preserve_raw_data_and_typed_history(self):
        raw=' \t42\n'
        tools=[group('crm',[{'type':'custom','name':'lookup','format':{'type':'text'},'async':True}]),group('billing')]
        self.provider.answers=[json.dumps({'operation':'op_1','input':raw,'answer':'Independent work.'})]
        result=self.post(tools=tools);self.assertEqual(result.status_code,200,result.text)
        payload=result.json();call=payload['output'][0]
        self.assertEqual((call['namespace'],call['name'],call['input'],call['async']),('crm','lookup',raw,True))
        self.provider.answers=['Actual result received.']
        response=self.post(previous_response_id=payload['id'],input=[{'type':'custom_tool_call_output','call_id':call['call_id'],'output':'actual 42'}],
            tool_choice='none',tools=tools)
        self.assertEqual(response.status_code,200,response.text)
        saved=self.client.get('/v1/responses/'+response.json()['id']+'/input_items',params={'order':'asc'}).json()['data']
        saved_call=next(x for x in saved if x['type']=='custom_tool_call')
        self.assertEqual((saved_call['namespace'],saved_call['input']),('crm',raw))

    def test_history_maps_exact_group_and_pending_results_by_call_id(self):
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'value':42}})]
        history=[{'type':'function_call','call_id':'prior','name':'lookup','namespace':'crm','arguments':'{"value":11}'},
                 {'type':'function_call_output','call_id':'prior','output':'actual CRM value 11'}]
        result=self.post(input=history)
        self.assertEqual(result.status_code,200,result.text)
        self.assertIn('"operation":"op_1","namespace":"crm"',self.provider.calls[-1])
        self.assertEqual(result.json()['output'][0]['namespace'],'billing')
        for invalid in ({'namespace':[]},{'namespace':''},{'caller':{'type':'program','caller_id':'program_1'}}):
            bad=copy.deepcopy(history);bad[0].update(invalid)
            before=len(self.provider.calls);response=self.post(input=bad)
            self.assertEqual(response.status_code,400,response.text);self.assertEqual(len(self.provider.calls),before)

    def test_bad_groups_fail_before_remote_media_state_and_generation(self):
        variants=[([group('crm'),group('crm')],'tools.1.name'),
                  ([group('crm',[function(),function()])],'tools.0.tools.1.name'),
                  ([group('crm',[group('nested')])],'tools.0.tools.0'),
                  ([group('crm',[{**function(),'defer_loading':True}])],'tools.0.tools.0.defer_loading'),
                  ([group('crm',[{**function(),'allowed_callers':['programmatic']}])],'tools.0.tools.0'),
                  ([{**group('crm'),'description':None}],'tools.0.description'),
                  ([{**group('crm'),'tools':{}}],'tools.0.tools'),
                  ([{**function(),'namespace':'crm'}],'tools.0.namespace')]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for tools,param in variants:
                with self.subTest(param=param,tools=tools):
                    result=self.post(tools=tools,background=True,input=[{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/test.png'}]}])
                    self.assertEqual(result.status_code,400,result.text)
                    self.assertEqual(result.json()['error']['param'],param)
            fetch.assert_not_called()
        self.assertEqual(self.provider.calls,[])
        self.assertFalse(self.app.state.background_manager.jobs)

    def test_chat_does_not_accept_or_silently_lose_namespace_identity(self):
        for tool in (group('crm'),{'type':'function','namespace':'crm','function':{'name':'lookup','parameters':{'type':'object'}}}):
            result=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'x'}],'tools':[tool]})
            self.assertEqual(result.status_code,400,result.text)
        result=self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'assistant','content':None,'tool_calls':[
            {'type':'function','id':'prior','namespace':'crm','function':{'name':'lookup','arguments':'{}'}}]},{'role':'tool','tool_call_id':'prior','content':'42'}]})
        self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(self.provider.calls,[])

    def test_actual_sdk_stream_background_replay_and_reopen_keep_scope(self):
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'value':42}})]
        with OpenAI(base_url='http://testserver/v1',api_key='local',http_client=self.client,max_retries=0) as sdk:
            events=list(sdk.responses.create(model='kingogpt',input='x',tools=self.tools,tool_choice='required',background=True,stream=True))
            completed=next(x.response for x in events if x.type=='response.completed')
            added=next(x.item for x in events if x.type=='response.output_item.added')
            self.assertEqual(added.namespace,'billing')
            self.assertEqual(completed.output[0].namespace,'billing')
            response_id=completed.id
            replay=list(sdk.responses.retrieve(response_id,stream=True,starting_after=0))
            again=next(x.response for x in replay if x.type=='response.completed')
            self.assertEqual(again.output,completed.output)
            sdk.responses.delete(response_id)
            # Another stored namespaced call is read by a separate app/store.
            stored=sdk.responses.create(model='kingogpt',input='x',tools=self.tools,tool_choice='required')
        app=create_app(settings=self.settings,provider=self.provider)
        with TestClient(app,headers={'Authorization':'Bearer local'}) as other:
            payload=other.get('/v1/responses/'+stored.id).json()
            self.assertEqual(payload['output'][0]['namespace'],'billing')
            self.assertEqual(payload['tools'],self.tools)
            self.assertEqual(other.delete('/v1/responses/'+stored.id).status_code,200)

    def test_parallel_policy_and_empty_namespace_keep_original_contract(self):
        self.provider.answers=[json.dumps({'operations':[{'operation':'op_1','parameters':{'value':11}},{'operation':'op_2','parameters':{'value':42}}]})]
        result=self.post();self.assertEqual(result.status_code,200,result.text)
        self.assertEqual([x['namespace'] for x in result.json()['output']],['crm','billing'])
        self.assertEqual(self.post(parallel_tool_calls=False).status_code,502)
        before=len(self.provider.calls)
        self.assertEqual(self.post(tools=[group('empty',[])]).status_code,400)
        self.assertEqual(before,len(self.provider.calls))
        self.provider.answers=['empty catalog answer']
        result=self.post(tools=[group('empty',[])],tool_choice='auto')
        self.assertEqual(result.status_code,200,result.text)


if __name__=='__main__':unittest.main()
