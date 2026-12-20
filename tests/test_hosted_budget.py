"""Caller tool budget bounds hosted lookups, never caller operation execution."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch
from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings,create_app
from tests.test_hosted_search import Provider,decision,group
from tests.test_tool_search import function


def finish(text='No new lookup is available.'):
    return json.dumps({'operation':'finish','answer':text,'tools':[]})


class HostedBudgetTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings=ServerSettings(response_store_path=self.root/'state.db',tool_attempts=1,antislop_mode='off')
        self.provider=Provider()
        self.client=self.enterContext(TestClient(create_app(settings=self.settings,provider=self.provider),headers={'Authorization':'Bearer local'}))

    def post(self,**body):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Find an appropriate caller tool.',
            'tools':[{'type':'tool_search'},group(),group('inventory')],**body})

    def test_one_call_budget_removes_next_lookup_without_limiting_loaded_caller(self):
        self.provider.answers=[decision(paths=['crm']),decision(key='actual')]
        response=self.post(max_tool_calls=1,tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        payload=response.json()
        self.assertEqual(payload['max_tool_calls'],1)
        self.assertEqual([i['type'] for i in payload['output']],['tool_search_call','tool_search_output','function_call'])
        self.assertIn('inventory',self.provider.calls[0]['prompt'])
        self.assertNotIn('inventory',self.provider.calls[1]['prompt'])
        self.assertNotIn('searchable',self.provider.calls[1]['prompt'].lower())
        self.assertEqual(payload['output'][-1]['namespace'],'crm')

    def test_budget_zero_auto_can_answer_without_processing_or_exposing_hidden_lookup(self):
        self.provider.answers=['No loaded callable is available.']
        response=self.post(max_tool_calls=0)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['max_tool_calls'],0)
        self.assertEqual([i['type'] for i in response.json()['output']],['message'])
        self.assertEqual(len(self.provider.calls),1)
        self.assertNotIn('crm',self.provider.calls[0]['prompt'])
        self.assertNotIn('inventory',self.provider.calls[0]['prompt'])

    def test_zero_budget_does_not_limit_eager_or_client_search_operations(self):
        self.provider.answers=[decision(key='caller')]
        response=self.post(max_tool_calls=0,tools=[function()],tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['type'],'function_call')
        self.provider.answers=[decision(query='caller discovery')]
        response=self.post(max_tool_calls=0,tools=[{'type':'tool_search','execution':'client',
            'parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query']}}])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['execution'],'client')

    def test_budget_one_loads_multiple_paths_as_one_builtin_call(self):
        self.provider.answers=[decision(paths=['crm','inventory']),decision(2,key='caller')]
        response=self.post(max_tool_calls=1,tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        output=response.json()['output']
        self.assertEqual(sum(i['type']=='tool_search_call' for i in output),1)
        self.assertEqual(len(output[1]['tools']),2)

    def test_budget_two_allows_two_distinct_lookups(self):
        self.provider.answers=[decision(paths=['crm']),decision(2,paths=['inventory']),decision(2,key='caller')]
        response=self.post(max_tool_calls=2,tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(sum(i['type']=='tool_search_call' for i in response.json()['output']),2)
        self.assertEqual(len(self.provider.calls),3)

    def test_budget_exhaustion_can_finish_while_preserving_original_public_catalog(self):
        tools=[{'type':'tool_search'},group(),group('inventory')]
        snapshot=copy.deepcopy(tools)
        self.provider.answers=[decision(paths=['crm']),finish()]
        response=self.post(max_tool_calls=1,tools=tools)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['tools'],snapshot)
        self.assertEqual([i['type'] for i in response.json()['output']],['tool_search_call','tool_search_output','message'])
        self.assertEqual(tools,snapshot)

    def test_invalid_values_and_no_callable_required_combination_fail_before_media(self):
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for value in (-1,True,False,1.5,'1',[],{}):
                response=self.post(max_tool_calls=value)
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(response.json()['error']['param'],'max_tool_calls')
            response=self.post(max_tool_calls=0,tool_choice='required')
            self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(response.json()['error']['param'],'tool_choice')
            fetch.assert_not_called()
        self.assertEqual(self.provider.calls,[])

    def test_hidden_bad_schema_still_validates_when_budget_is_zero(self):
        hidden=function(defer_loading=True)
        hidden['parameters']={'type':'object','properties':{'bad':{'type':'not_a_json_type'}}}
        response=self.post(max_tool_calls=0,tools=[{'type':'tool_search'},group(tools=[hidden])])
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_budget_is_per_response_and_does_not_count_prior_search_history(self):
        self.provider.answers=[decision(paths=['crm']),finish('First lookup completed.')]
        first=self.post(max_tool_calls=1)
        self.assertEqual(first.status_code,200,first.text)
        self.provider.answers=[decision(paths=['inventory']),decision(2,key='second')]
        response=self.post(previous_response_id=first.json()['id'],max_tool_calls=1,input='Use the other deferred group.',tool_choice='required')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(sum(i['type']=='tool_search_call' for i in response.json()['output']),1)
        self.assertEqual(response.json()['output'][0]['arguments'],{'paths':['inventory']})

    def test_loaded_history_still_allows_required_caller_with_zero_remaining_budget(self):
        self.provider.answers=[decision(paths=['crm']),finish()]
        first=self.post(max_tool_calls=1)
        self.assertEqual(first.status_code,200,first.text)
        self.provider.answers=[decision(key='loaded caller')]
        response=self.post(max_tool_calls=0,previous_response_id=first.json()['id'],tool_choice='required',input='Use the loaded operation.')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual([i['type'] for i in response.json()['output']],['function_call'])

    def test_actual_sdk_background_stream_and_replay_keep_zero_and_positive_values(self):
        sdk=OpenAI(api_key='local',base_url='http://testserver/v1',http_client=self.client,max_retries=0,_strict_response_validation=True)
        for maximum in (0,1):
            self.provider.answers=['Answer'] if maximum==0 else [decision(paths=['crm']),finish()]
            output=list(sdk.responses.create(model='kingogpt',input='Task',tools=[{'type':'tool_search'},group()],
                max_tool_calls=maximum,background=True,stream=True))
            created=next(e.response for e in output if e.type=='response.created')
            terminal=next(e.response for e in output if e.type=='response.completed')
            self.assertEqual(created.max_tool_calls,maximum)
            self.assertEqual(terminal.max_tool_calls,maximum)
            replay=list(sdk.responses.retrieve(terminal.id,stream=True,starting_after=1))
            self.assertEqual([e.model_dump(mode='json') for e in replay],[e.model_dump(mode='json') for e in output[2:]])

    def test_chat_rejects_responses_only_budget(self):
        response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','max_tool_calls':1,'messages':[{'role':'user','content':'Task'}]})
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(response.json()['error']['param'],'max_tool_calls')
        self.assertEqual(self.provider.calls,[])

    def test_attempt_to_reuse_removed_lookup_is_repaired_without_processing_it(self):
        self.provider.answers=[decision(paths=['crm']),decision(2,paths=['inventory']),decision(key='caller')]
        with TestClient(create_app(settings=replace(self.settings,tool_attempts=2),provider=self.provider)) as client:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':'Find caller data.',
                'tools':[{'type':'tool_search'},group(),group('inventory')],'max_tool_calls':1,'tool_choice':'required'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(len(self.provider.calls),3)
        self.assertEqual(sum(i['type']=='tool_search_call' for i in response.json()['output']),1)
        self.assertEqual(response.json()['output'][-1]['namespace'],'crm')


if __name__=='__main__':
    unittest.main()
