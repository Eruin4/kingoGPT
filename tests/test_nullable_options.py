"""Nullable request options use API defaults without weakening explicit controls."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.media import prepare_images
from kingogpt.openai_server import ServerSettings,create_app


def settings(path=':memory:'):
    return ServerSettings(response_store_path=path,upstream_mode='playground',antislop_mode='off')


def tool():
    return {'type':'function','name':'record','strict':True,'parameters':{'type':'object','properties':{'key':{'type':'string'}},'required':['key'],'additionalProperties':False}}


def body(endpoint,*,tools=False,**extra):
    result={'model':'kingogpt','messages':[{'role':'user','content':'Read each independent item.'}]} if endpoint=='chat/completions' else {'model':'kingogpt','input':'Read each independent item.'}
    if tools:result['tools']=[{'type':'function','function':{k:v for k,v in tool().items() if k!='type'}}] if endpoint=='chat/completions' else [tool()]
    return {**result,**extra}


def decision(batch=True):
    operations=[{'operation':'op_1','parameters':{'key':'left'}}]
    if batch:operations.append({'operation':'op_1','parameters':{'key':'right'}})
    return json.dumps({'operations':operations})


class Provider:
    def __init__(self,answers=None):
        self.answers=list(answers or ['SDK_DEFAULT_OK'])
        self.calls=[]
    def complete(self,prompt,instruction=None,on_chunk=None):
        self.calls.append({'prompt':prompt,'instruction':instruction})
        value=self.answers.pop(0) if len(self.answers)>1 else self.answers[0]
        if on_chunk:on_chunk(value)
        return value


def calls(payload,endpoint):
    return payload['choices'][0]['message'].get('tool_calls',[]) if endpoint=='chat/completions' else [i for i in payload['output'] if i['type']=='function_call']


class NullableOptionTests(unittest.TestCase):
    def test_actual_sdk_stream_null_returns_nonstream_json_on_both_endpoints(self):
        for endpoint in ['chat/completions','responses']:
            with self.subTest(endpoint=endpoint):
                provider=Provider();seen=[]
                with TestClient(create_app(settings=settings(),provider=provider)) as transport:
                    transport.event_hooks['request']=[lambda request:seen.append(json.loads(request.content))]
                    sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
                    if endpoint=='chat/completions':
                        result=sdk.chat.completions.create(**body(endpoint,stream=None,store=False));answer=result.choices[0].message.content
                    else:
                        result=sdk.responses.create(**body(endpoint,stream=None,store=False));answer=result.output_text
                    self.assertEqual(answer,'SDK_DEFAULT_OK')
                    self.assertIn('stream',seen[0]);self.assertIsNone(seen[0]['stream'])
                self.assertEqual(len(provider.calls),1)

    def test_actual_sdk_parallel_null_allows_two_independent_calls(self):
        for endpoint in ['chat/completions','responses']:
            with self.subTest(endpoint=endpoint):
                provider=Provider([decision()])
                with TestClient(create_app(settings=settings(),provider=provider)) as transport:
                    sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
                    request=body(endpoint,tools=True,parallel_tool_calls=None,store=False)
                    result=sdk.chat.completions.create(**request) if endpoint=='chat/completions' else sdk.responses.create(**request)
                    observed=result.choices[0].message.tool_calls if endpoint=='chat/completions' else result.output
                    self.assertEqual(len(observed),2)
                    self.assertEqual([json.loads(c.function.arguments if endpoint=='chat/completions' else c.arguments)['key'] for c in observed],['left','right'])
                    if endpoint=='responses':self.assertIs(result.parallel_tool_calls,True)
                self.assertEqual(len(provider.calls),1)

    def test_chat_null_count_and_null_booleans_keep_one_choice_one_generation(self):
        provider=Provider()
        with TestClient(create_app(settings=settings(),provider=provider)) as transport:
            sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
            result=sdk.chat.completions.create(**body('chat/completions',n=None,stream=None,parallel_tool_calls=None,store=False))
            self.assertEqual(len(result.choices),1)
            self.assertEqual(result.choices[0].message.content,'SDK_DEFAULT_OK')
        self.assertEqual(len(provider.calls),1)

    def test_missing_and_null_parallel_controls_have_identical_effective_catalog(self):
        for endpoint in ['chat/completions','responses']:
            with self.subTest(endpoint=endpoint):
                provider=Provider([decision()])
                original=body(endpoint,tools=True,parallel_tool_calls=None,store=False)
                frozen=copy.deepcopy(original)
                with TestClient(create_app(settings=settings(),provider=provider)) as client:
                    omitted={k:v for k,v in original.items() if k!='parallel_tool_calls'}
                    for request in [omitted,original]:
                        response=client.post('/v1/'+endpoint,json=request)
                        self.assertEqual(response.status_code,200,response.text)
                        self.assertEqual(len(calls(response.json(),endpoint)),2)
                self.assertEqual(provider.calls[0],provider.calls[1])
                self.assertEqual(original,frozen)

    def test_explicit_false_keeps_serial_constraint_and_repair_on_both_endpoints(self):
        for endpoint in ['chat/completions','responses']:
            with self.subTest(endpoint=endpoint):
                provider=Provider([decision(),decision(False)])
                with TestClient(create_app(settings=settings(),provider=provider)) as client:
                    response=client.post('/v1/'+endpoint,json=body(endpoint,tools=True,parallel_tool_calls=False,store=False))
                    self.assertEqual(response.status_code,200,response.text)
                    self.assertEqual(len(calls(response.json(),endpoint)),1)
                    if endpoint=='responses':self.assertIs(response.json()['parallel_tool_calls'],False)
                self.assertEqual(len(provider.calls),2)

    def test_streamed_response_null_parallel_is_true_in_initial_and_final_metadata(self):
        provider=Provider([decision()])
        with TestClient(create_app(settings=settings(),provider=provider)) as transport:
            sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
            events=list(sdk.responses.create(**body('responses',tools=True,parallel_tool_calls=None,stream=True,store=False)))
            snapshots=[e.response for e in events if e.type in ['response.created','response.completed']]
            self.assertEqual(len(snapshots),2)
            self.assertTrue(all(r.parallel_tool_calls is True for r in snapshots))
            self.assertEqual(len(snapshots[-1].output),2)

    def test_stored_response_defaults_survive_database_reopen_with_original_input(self):
        with tempfile.TemporaryDirectory() as folder:
            config=settings(Path(folder)/'state.sqlite3')
            provider=Provider([decision()])
            with TestClient(create_app(settings=config,provider=provider),headers={'Authorization':'Bearer local'}) as transport:
                sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
                response=sdk.responses.create(**body('responses',tools=True,parallel_tool_calls=None,stream=None))
                self.assertIs(response.parallel_tool_calls,True)
                before=transport.get('/v1/responses/'+response.id+'/input_items',params={'order':'asc'}).json()['data']
                original=response.model_dump(mode='json')
            unused=Provider()
            with TestClient(create_app(settings=config,provider=unused),headers={'Authorization':'Bearer local'}) as transport:
                sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
                restored=sdk.responses.retrieve(response.id)
                self.assertEqual(restored.model_dump(mode='json'),original)
                self.assertEqual(transport.get('/v1/responses/'+response.id+'/input_items',params={'order':'asc'}).json()['data'],before)
                sdk.responses.delete(response.id)
                self.assertEqual(transport.get('/v1/responses/'+response.id).status_code,404)
            self.assertEqual(unused.calls,[])

    def test_background_null_stream_parallel_defaults_remain_true_when_complete(self):
        provider=Provider()
        with TestClient(create_app(settings=settings(),provider=provider)) as transport:
            sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=transport,max_retries=0,_strict_response_validation=True)
            response=sdk.responses.create(**body('responses',stream=None,parallel_tool_calls=None,background=True))
            self.assertTrue(response.background);self.assertIs(response.parallel_tool_calls,True)
            for _ in range(100):
                result=sdk.responses.retrieve(response.id)
                if result.status=='completed':break
                time.sleep(.01)
            else:self.fail('Owned background request did not finish')
            self.assertIs(result.parallel_tool_calls,True)
            self.assertEqual(result.output_text,'SDK_DEFAULT_OK')
            sdk.responses.delete(response.id)
        self.assertEqual(len(provider.calls),1)

    def test_boolean_choice_count_rejected_before_media_storage_and_inference(self):
        provider=Provider()
        app=create_app(settings=settings(),provider=provider)
        with patch('kingogpt.openai_server.prepare_images',wraps=prepare_images) as media,TestClient(app) as client:
            for value in [True,False]:
                response=client.post('/v1/chat/completions',json=body('chat/completions',n=value,store=True))
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(response.json()['error']['param'],'n')
            media.assert_not_called()
            self.assertEqual(app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM responses').fetchone()[0]),0)
        self.assertEqual(provider.calls,[])

    def test_other_wrong_control_types_remain_invalid_before_inference(self):
        provider=Provider()
        with TestClient(create_app(settings=settings(),provider=provider)) as client:
            for endpoint in ['chat/completions','responses']:
                for option in ['stream','parallel_tool_calls']:
                    for value in [0,1,'false',[],{}]:
                        response=client.post('/v1/'+endpoint,json=body(endpoint,**{option:value}))
                        self.assertEqual(response.status_code,400,response.text)
                        self.assertEqual(response.json()['error']['param'],option)
        self.assertEqual(provider.calls,[])

    def test_null_stream_does_not_enable_stream_options(self):
        provider=Provider()
        with TestClient(create_app(settings=settings(),provider=provider)) as client:
            for endpoint in ['chat/completions','responses']:
                response=client.post('/v1/'+endpoint,json=body(endpoint,stream=None,stream_options={'include_obfuscation':False}))
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(response.json()['error']['param'],'stream_options')
        self.assertEqual(provider.calls,[])

    def test_named_tool_limit_still_applies_with_nullable_parallel_default(self):
        for endpoint in ['chat/completions','responses']:
            with self.subTest(endpoint=endpoint):
                provider=Provider([decision(),decision(False)])
                choice={'type':'function','function':{'name':'record'}} if endpoint=='chat/completions' else {'type':'function','name':'record'}
                with TestClient(create_app(settings=settings(),provider=provider)) as client:
                    response=client.post('/v1/'+endpoint,json=body(endpoint,tools=True,parallel_tool_calls=None,tool_choice=choice,store=False))
                    self.assertEqual(response.status_code,200,response.text)
                    self.assertEqual(len(calls(response.json(),endpoint)),1)
                self.assertEqual(len(provider.calls),2)
