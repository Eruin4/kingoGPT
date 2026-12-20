"""Choice constrains publication without rewriting caller catalogs/history."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch

from fastapi.testclient import TestClient
from kingogpt.openai_server import ServerSettings,create_app


def function(name):
    return {'type':'function','name':name,'parameters':{'type':'object'}}


def reference(name,kind='function',*,responses=True):
    return {'type':kind,'name':name} if responses else {'type':kind,kind:{'name':name}}


def allowed(names,mode='auto',*,responses=True):
    fields={'mode':mode,'tools':[reference(name,kind,responses=responses) for name,kind in names]}
    return {'type':'allowed_tools',**fields} if responses else {'type':'allowed_tools','allowed_tools':fields}


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


class Provider:
    def __init__(self):
        self.calls=[]
        self.answers=[json.dumps({'operation':'op_1','parameters':{'total':42}})]

    def complete(self,prompt,instruction=None,on_chunk=None):
        self.calls.append(prompt)
        text=self.answers.pop(0) if len(self.answers)>1 else self.answers[0]
        if on_chunk:on_chunk(text)
        return text


class ToolChoiceTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider=Provider()
        self.path=self.root/'responses.sqlite3'
        self.settings=ServerSettings(response_store_path=self.path,tool_attempts=1)
        self.app=create_app(settings=self.settings,provider=self.provider)
        self.client=self.enterContext(TestClient(self.app))
        self.tools=[{**function('excluded'),'description':'UNCHOSEN_CATALOG_SENTINEL'},function('selected'),
                    {'type':'custom','name':'writer','format':{'type':'text'}}]

    def post(self,choice,*,responses=True,tools=None,**options):
        catalog=copy.deepcopy(self.tools if tools is None else tools)
        if responses:
            body={'model':'kingogpt','input':'Use only allowed caller operations.','tools':catalog,'tool_choice':choice,**options}
            return self.client.post('/v1/responses',json=body)
        wrapped=[{'type':tool['type'],tool['type']:{key:value for key,value in tool.items() if key!='type'}} for tool in catalog]
        return self.client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'Use only allowed caller operations.'}],
            'tools':wrapped,'tool_choice':choice,**options})

    def test_allowed_subset_filters_before_generation_in_both_apis(self):
        before=copy.deepcopy(self.tools)
        for responses in (True,False):
            with self.subTest(responses=responses):
                choice=allowed([('selected','function')],mode='required',responses=responses)
                response=self.post(choice,responses=responses)
                self.assertEqual(response.status_code,200,response.text)
                item=response.json()['output'][0] if responses else response.json()['choices'][0]['message']['tool_calls'][0]['function']
                self.assertEqual(item['name'],'selected')
                self.assertNotIn('UNCHOSEN_CATALOG_SENTINEL',self.provider.calls[-1])
        self.assertEqual(self.tools,before)

    def test_auto_allows_final_text_and_required_rejects_it_without_publishing_calls(self):
        self.provider.answers=[json.dumps({'operation':'finish','answer':'independent answer 42'})]
        for responses in (True,False):
            for stream in (True,False):
                with self.subTest(responses=responses,stream=stream):
                    result=self.post(allowed([('selected','function')],responses=responses),responses=responses,stream=stream)
                    self.assertEqual(result.status_code,200,result.text)
                    self.assertIn('independent answer 42',result.text)
                    rejected=self.post(allowed([('selected','function')],mode='required',responses=responses),responses=responses,stream=stream)
                    self.assertEqual(rejected.status_code,200 if stream else 502,rejected.text)
                    self.assertIn('tool_call_failed',rejected.text)
                    self.assertNotIn('response.output_item.added',rejected.text)

    def test_empty_auto_set_is_text_only_but_empty_required_is_invalid(self):
        self.provider.answers=['literal final answer']
        for responses in (True,False):
            with self.subTest(responses=responses):
                response=self.post(allowed([],responses=responses),responses=responses)
                self.assertEqual(response.status_code,200,response.text)
                self.assertIn('literal final answer',response.text)
                self.assertNotIn('UNCHOSEN_CATALOG_SENTINEL',self.provider.calls[-1])
                count=len(self.provider.calls)
                rejected=self.post(allowed([],mode='required',responses=responses),responses=responses)
                self.assertEqual(rejected.status_code,400,rejected.text)
                self.assertEqual(len(self.provider.calls),count)

    def test_mixed_set_order_duplicates_and_original_metadata_are_preserved(self):
        self.provider.answers=[json.dumps({'operations':[{'operation':'op_1','parameters':{'total':42}},
                                                        {'operation':'op_2','input':'  caller raw\n'}]})]
        choice=allowed([('writer','custom'),('selected','function'),('selected','function')],mode='required')
        original=copy.deepcopy(choice)
        response=self.post(choice)
        self.assertEqual(response.status_code,200,response.text)
        payload=response.json()
        self.assertEqual([(item['type'],item['name']) for item in payload['output']],[('function_call','selected'),('custom_tool_call','writer')])
        self.assertEqual(payload['tools'],self.tools)
        self.assertEqual(payload['tool_choice'],choice)
        self.assertEqual(choice,original)
        saved=self.client.get('/v1/responses/'+payload['id']).json()
        self.assertEqual(saved,payload)

    def test_forbidden_name_or_operation_never_becomes_a_call(self):
        choice=allowed([('selected','function')],mode='required')
        for decision in ({'type':'tool_call','name':'excluded','arguments':{}},
                         {'operation':'op_2','parameters':{}}):
            self.provider.answers=[json.dumps(decision)]
            with self.subTest(decision=decision):
                response=self.post(choice,stream=True)
                self.assertEqual(events(response)[-1]['type'],'error')
                self.assertFalse(any(event['type']=='response.output_item.added' for event in events(response)))
        self.assertFalse(self.path.exists())

    def test_named_choices_require_one_call_while_required_can_return_multiple(self):
        for responses in (True,False):
            for kind in ('function','custom'):
                selected=function('selected') if kind=='function' else {'type':'custom','name':'selected'}
                arguments={'parameters':{'total':42}} if kind=='function' else {'input':'raw'}
                self.provider.answers=[json.dumps({'operations':[{'operation':'op_1',**arguments}]*2})]
                for stream in (True,False):
                    with self.subTest(responses=responses,kind=kind,stream=stream):
                        response=self.post(reference('selected',kind,responses=responses),responses=responses,tools=[selected],stream=stream)
                        self.assertEqual(response.status_code,200 if stream else 502,response.text)
                        self.assertIn('exactly one call',response.text)
                        self.assertNotIn('response.output_item.added',response.text)
                accepted=self.post('required',responses=responses,tools=[selected])
                self.assertEqual(accepted.status_code,200,accepted.text)

    def test_parallel_policy_applies_to_required_allowed_sets(self):
        self.provider.answers=[json.dumps({'operations':[{'operation':'op_1','parameters':{}},{'operation':'op_2','input':'raw'}]})]
        choice=allowed([('selected','function'),('writer','custom')],mode='required')
        response=self.post(choice,parallel_tool_calls=False,stream=True)
        self.assertEqual(events(response)[-1]['type'],'error')
        self.assertFalse(any(e['type']=='response.output_item.added' for e in events(response)))

    def test_invalid_selector_shapes_types_names_and_modes_fail_before_media_or_state(self):
        bad=[True,1,[],{'type':'allowed_tools'},allowed([],mode='none'),allowed([('missing','function')]),
             allowed([('selected','custom')]),{'type':'allowed_tools','mode':'auto','tools':None},
             {'type':'allowed_tools','mode':'auto','tools':[{'type':'mcp','server_label':'x'}]},
             {'type':'allowed_tools','mode':'auto','tools':[{'type':'function','name':None}]},
             {'type':'allowed_tools','mode':'auto','tools':[{'type':'function','function':{'name':'selected'}}]},
             {'type':'function','name':'selected','namespace':'unsupported'}]
        image=[{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/image.png'}]}]
        with patch('kingogpt.media.download_image',new_callable=AsyncMock) as download:
            for choice in bad:
                for background in (False,True):
                    with self.subTest(choice=choice,background=background):
                        response=self.post(choice,input=image,background=background,stream=True)
                        self.assertEqual(response.status_code,400,response.text)
                        self.assertTrue(response.json()['error']['param'].startswith('tool_choice'))
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls,[])
        self.assertFalse(self.path.exists())

    def test_each_api_rejects_the_other_allowed_envelope(self):
        for responses in (True,False):
            choice=allowed([('selected','function')],responses=not responses)
            response=self.post(choice,responses=responses)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_invalid_chat_selection_does_not_materialize_uploaded_file(self):
        response=self.post(allowed([('selected','custom')],responses=False),responses=False,
            messages=[{'role':'user','content':[{'type':'file','file':{'file_id':'file-missing'}}]}])
        self.assertEqual(response.status_code,400,response.text)
        self.assertTrue(response.json()['error']['param'].startswith('tool_choice'))
        self.assertFalse(self.path.exists())

    def test_bounded_repair_corrects_named_batch_without_early_publication(self):
        self.provider.answers=[json.dumps({'operations':[{'operation':'op_1','parameters':{}}]*2}),
                               json.dumps({'operation':'op_1','parameters':{'total':42}})]
        settings=ServerSettings(response_store_path=self.root/'repair.sqlite3',tool_attempts=2)
        with TestClient(create_app(settings=settings,provider=self.provider)) as client:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':'one call','tools':[function('selected')],
                'tool_choice':{'type':'function','name':'selected'},'stream':True})
        result=events(response)
        self.assertEqual(result[-1]['type'],'response.completed')
        self.assertEqual(len([event for event in result if event['type']=='response.output_item.added']),1)
        self.assertEqual(len(result[-1]['response']['output']),1)
        self.assertEqual(len(self.provider.calls),2)

    def test_background_keeps_full_catalog_and_replays_only_allowed_calls(self):
        choice=allowed([('selected','function')],mode='required')
        response=self.post(choice,background=True,stream=True)
        result=events(response)
        final=result[-1]['response']
        self.assertEqual(final['tools'],self.tools)
        self.assertEqual(final['tool_choice'],choice)
        self.assertEqual(final['output'][0]['name'],'selected')
        self.assertEqual(events(self.client.get('/v1/responses/'+final['id']+'?stream=true&starting_after=0')),result[1:])
        self.provider.answers=['followup from actual result']
        child=self.post(allowed([],mode='auto'),previous_response_id=final['id'],
            input=[{'type':'function_call_output','call_id':final['output'][0]['call_id'],'output':'actual 42'}])
        self.assertEqual(child.status_code,200,child.text)
        self.assertIn('actual 42',self.provider.calls[-1])

    def test_actual_sdk_accepts_both_selection_envelopes_and_metadata(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest('SDK is a client-side test dependency')
        def send(request):
            response=self.client.request(request.method,request.url.raw_path.decode(),content=request.content,headers=dict(request.headers))
            return httpx.Response(response.status_code,headers=response.headers,content=response.content,request=request)
        with OpenAI(base_url='http://test/v1',api_key='fixture',max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(send))) as sdk:
            choice=allowed([('selected','function')],mode='required')
            response=sdk.responses.create(model='kingogpt',input='choose',tools=self.tools,tool_choice=choice)
            self.assertEqual(response.output[0].name,'selected')
            self.assertEqual(response.tool_choice.type,'allowed_tools')
            wrapped=[{'type':tool['type'],tool['type']:{key:value for key,value in tool.items() if key!='type'}} for tool in self.tools]
            chat=sdk.chat.completions.create(model='kingogpt',messages=[{'role':'user','content':'choose'}],
                tools=wrapped,tool_choice=allowed([('selected','function')],mode='required',responses=False))
            self.assertEqual(chat.choices[0].message.tool_calls[0].function.name,'selected')

    def test_auto_call_authorization_is_not_inferred_from_user_prose(self):
        # AUTO permits calls even when model selection fails to follow a user's
        # no-call request. Only the explicit NONE control disables them.
        response=self.post(allowed([('selected','function')],mode='auto'),
            input='Do not call any tool. Give only a direct answer.')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['name'],'selected')
