"""Wire normalization, SDK option validation and durable cursor semantics."""
import json
from pathlib import Path
import tempfile
import unittest

import httpx
from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings,create_app
from kingogpt.stream_obfuscation import stream_json,response_event_json
from test_openai_server import FakeProvider
from kingogpt.limits import CHARACTERS_PER_TOKEN


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith('data: ') and line != 'data: [DONE]']


def without_padding(event):
    return {k:v for k,v in event.items() if k != 'obfuscation'}


class PaddingTests(unittest.TestCase):
    def test_all_utf8_bucket_boundaries_and_caller_data_are_preserved(self):
        for count in range(600):
            original={'delta':'서울😀é\\t\t\r\n'+('x'*count),'sequence_number':count}
            encoded=stream_json(original);parsed=json.loads(encoded)
            self.assertEqual(len(encoded.encode())%256,0)
            self.assertEqual(without_padding(parsed),original)
            self.assertNotIn('obfuscation',original)
            self.assertTrue(8<=len(parsed['obfuscation'])<=263)
            self.assertRegex(parsed['obfuscation'],r'^[A-Za-z0-9_-]+$')

    def test_fresh_padding_is_random_and_durable_padding_is_stable(self):
        payload={'type':'response.output_text.delta','delta':'same','sequence_number':9}
        encoded=[response_event_json(payload) for _ in range(10)]
        self.assertEqual(len(set(encoded)),10)
        self.assertEqual(len({len(x.encode()) for x in encoded}),1)
        self.assertEqual(response_event_json(json.loads(encoded[0])),encoded[0])

    def test_opt_out_strips_only_transport_field_and_preserves_nested_data(self):
        payload={'delta':'','arguments':{'obfuscation':'caller data'},'obfuscation':'old padding'}
        self.assertEqual(json.loads(stream_json(payload,obfuscate=False)),
                         {'delta':'','arguments':{'obfuscation':'caller data'}})
        self.assertEqual(payload['obfuscation'],'old padding')

    def test_lifecycle_events_are_not_padded(self):
        for name in ['response.created','response.completed','response.output_text.done','error']:
            payload={'type':name,'sequence_number':1}
            self.assertEqual(json.loads(response_event_json(payload)),payload)


class StreamingAPITests(unittest.TestCase):
    def test_chat_default_explicit_and_disabled_padding_preserve_text_and_usage(self):
        for flag in [None,True,False]:
            provider=FakeProvider('서울😀\t exact  ',chunks=['서울','😀\t',' exact  '])
            options={'include_usage':True,**({'include_obfuscation':flag} if flag is not None else {})}
            with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'hello'}],
                    'stream':True,'stream_options':options})
            self.assertEqual(response.status_code,200,response.text);items=events(response)
            self.assertEqual(''.join(x['choices'][0]['delta'].get('content','') for x in items if x['choices']),'서울😀\t exact  ')
            self.assertTrue(all(('obfuscation'in x)==(flag is not False) for x in items))
            self.assertTrue(all(x['usage'] is None for x in items[:-1]))
            self.assertEqual(items[-1]['choices'],[])
            self.assertEqual(items[-1]['usage']['completion_tokens'],-(-len('서울😀\t exact  ')//CHARACTERS_PER_TOKEN))
            if flag is not False:
                self.assertTrue(all(len(line[6:].encode())%256==0 for line in response.text.splitlines() if line.startswith('data: {')))
            self.assertTrue(response.text.endswith('data: [DONE]\n\n'))

    def test_responses_text_padding_never_enters_final_stored_payload_or_input(self):
        for flag in [None,True,False]:
            provider=FakeProvider('서울😀 exact',chunks=['서울','😀 exact'])
            with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                body={'model':'kingogpt','input':'hello','stream':True}
                if flag is not None:body['stream_options']={'include_obfuscation':flag}
                response=client.post('/v1/responses',json=body)
                self.assertEqual(response.status_code,200,response.text);items=events(response)
                self.assertEqual(''.join(e['delta'] for e in items if e['type']=='response.output_text.delta'),'서울😀 exact')
                self.assertTrue(all(('obfuscation'in e)==(e['type'].endswith('.delta') and flag is not False) for e in items))
                final=items[-1]['response'];stored=client.get('/v1/responses/'+final['id']).json()
                self.assertEqual(stored,final);self.assertNotIn('obfuscation',json.dumps(stored))
                inputs=client.get('/v1/responses/'+final['id']+'/input_items').json()
                self.assertNotIn('obfuscation',json.dumps(inputs))

    def test_buffered_function_and_custom_delta_arguments_are_exact(self):
        for custom in [False,True]:
            expected='서울\\t\t\n  '
            definition=({'type':'namespace','name':'writer','description':'Caller echo.','tools':[{'type':'custom','name':'echo'}]} if custom else
                {'type':'function','name':'echo','parameters':{'type':'object','properties':{'text':{'type':'string'}},'required':['text'],'additionalProperties':False}})
            decision={'operation':'op_1',**({'input':expected} if custom else {'parameters':{'text':expected}})}
            provider=FakeProvider(json.dumps(decision))
            with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                response=client.post('/v1/responses',json={'model':'kingogpt','input':'call echo','tools':[definition],
                    'tool_choice':'required','stream':True})
            self.assertEqual(response.status_code,200,response.text);items=events(response)
            delta=next(e for e in items if e['type'].endswith('.delta'))
            self.assertIn('obfuscation',delta)
            self.assertEqual(delta['delta'] if custom else json.loads(delta['delta'])['text'],expected)
            call=items[-1]['response']['output'][0]
            self.assertEqual(call['input'] if custom else json.loads(call['arguments'])['text'],expected)
            if custom:self.assertEqual(call['namespace'],'writer')

    def test_invalid_options_fail_before_inference_on_both_endpoints(self):
        for path,base in [('/v1/responses',{'input':'hello'}),('/v1/chat/completions',{'messages':[{'role':'user','content':'hello'}]})]:
            provider=FakeProvider()
            with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                cases=[({'stream':True,'stream_options':{'include_obfuscation':bad}},'stream_options.include_obfuscation') for bad in ['true',1,0,None,[],{}]]
                cases += [({'stream_options':{}},'stream_options'),({'stream':False,'stream_options':{'include_obfuscation':False}},'stream_options'),
                    ({'stream':True,'stream_options':{'unknown':False}},'stream_options.unknown')]
                for extra,param in cases:
                    response=client.post(path,json={'model':'kingogpt',**base,**extra})
                    self.assertEqual(response.status_code,400,response.text)
                    self.assertEqual(response.json()['error']['param'],param)
            self.assertEqual(provider.calls,[])

    def test_explicit_provider_failure_remains_error_and_done_without_padding(self):
        class FailedProvider:
            def complete(self,*args,**kwargs):raise RuntimeError('provider failed')
        with TestClient(create_app(settings=ServerSettings(),provider=FailedProvider())) as client:
            response=client.post('/v1/chat/completions',json={'model':'kingogpt','stream':True,'messages':[{'role':'user','content':'hi'}]})
        error=next(e for e in events(response) if 'error'in e)
        self.assertNotIn('obfuscation',error);self.assertTrue(response.text.endswith('data: [DONE]\n\n'))


class BackgroundPaddingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider=FakeProvider('서울😀 background')
        self.app=create_app(settings=ServerSettings(response_store_path=self.root/'responses.sqlite3'),provider=self.provider)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client=await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),base_url='http://test'))

    async def create(self,flag):
        response=await self.client.post('/v1/responses',json={'model':'kingogpt','input':'hello','background':True,'stream':True,
            'stream_options':{'include_obfuscation':flag}})
        self.assertEqual(response.status_code,200,response.text)
        return events(response)

    async def test_create_and_retrieve_options_are_independent_with_stable_cursors(self):
        for initial_flag in [False,True]:
            original=await self.create(initial_flag);rid=original[0]['response']['id']
            self.assertTrue(all(('obfuscation'in e)==(initial_flag and e['type'].endswith('.delta')) for e in original))
            plain=[without_padding(e) for e in original]
            for flag in [None,True,False]:
                query={'stream':'true',**({'include_obfuscation':str(flag).lower()} if flag is not None else {})}
                replay=events(await self.client.get('/v1/responses/'+rid,params=query))
                self.assertEqual([without_padding(e) for e in replay],plain)
                self.assertTrue(all(('obfuscation'in e)==(flag is not False and e['type'].endswith('.delta')) for e in replay))
                if flag is True and initial_flag:self.assertEqual(replay,original)
                suffix=events(await self.client.get('/v1/responses/'+rid,params={**query,'starting_after':'3'}))
                self.assertEqual([without_padding(e) for e in suffix],plain[4:])
            stored=(await self.client.get('/v1/responses/'+rid)).json()
            self.assertNotIn('obfuscation',json.dumps(stored))
            self.assertEqual(stored['output'][0]['content'][0]['text'],'서울😀 background')

    async def test_query_options_validate_and_cross_owner_replay_stays_private(self):
        original=await self.create(True);rid=original[0]['response']['id']
        for query in [{'stream':'true','include_obfuscation':'1'},{'stream':'true','include_obfuscation':'null'},{'include_obfuscation':'false'}]:
            response=await self.client.get('/v1/responses/'+rid,params=query)
            self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(response.json()['error']['param'],'include_obfuscation')
        response=await self.client.get('/v1/responses/'+rid,params={'stream':'true','include_obfuscation':'false'},headers={'Authorization':'Bearer other'})
        self.assertEqual(response.status_code,404)

    async def test_legacy_unpadded_durable_events_remain_replayable(self):
        original=await self.create(True);rid=original[0]['response']['id']
        def legacy(db):
            for sequence,raw in db.execute('SELECT sequence,event FROM response_events WHERE response_id=?',(rid,)).fetchall():
                db.execute('UPDATE response_events SET event=? WHERE response_id=? AND sequence=?',
                    (json.dumps(without_padding(json.loads(raw))),rid,sequence))
        self.app.state.response_store._run(legacy)
        replay=events(await self.client.get('/v1/responses/'+rid,params={'stream':'true'}))
        self.assertEqual([without_padding(e) for e in replay],[without_padding(e) for e in original])
        self.assertTrue(all('obfuscation'in e for e in replay if e['type'].endswith('.delta')))
