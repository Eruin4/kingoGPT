import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import httpx
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openai import OpenAI

from kingogpt.openai_server import ServerSettings,create_app,_chat_owner
from kingogpt.response_store import ResponseStore
from tests.test_openai_server import FakeProvider
from tests.test_media import png


def post(client,**extra):
    response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'hello'}],**extra})
    if not extra.get('stream'):assert response.status_code==200,response.text
    return response


class StoredChatTests(unittest.TestCase):
    def test_create_restart_retrieve_update_delete_and_expiry_are_real(self):
        with tempfile.TemporaryDirectory() as root:
            settings=ServerSettings(response_store_path=Path(root)/'records.sqlite3')
            with TestClient(create_app(settings=settings,provider=FakeProvider('original'))) as client:
                record=post(client,store=True,metadata={'purpose':'original'}).json()
            with TestClient(create_app(settings=settings,provider=FakeProvider('unused'))) as client:
                self.assertEqual(client.get('/v1/chat/completions/'+record['id']).json(),record)
                updated=client.post('/v1/chat/completions/'+record['id'],json={'metadata':{'purpose':'revised'}}).json()
                self.assertEqual(updated,{**record,'metadata':{'purpose':'revised'}})
                self.assertEqual(client.post('/v1/chat/completions/'+record['id'],json={'metadata':None}).json()['metadata'],{})
                deleted=client.delete('/v1/chat/completions/'+record['id'])
                self.assertEqual(deleted.json(),{'id':record['id'],'object':'chat.completion.deleted','deleted':True})
                self.assertEqual(client.get('/v1/chat/completions/'+record['id']).status_code,404)
                self.assertEqual(client.delete('/v1/chat/completions/'+record['id']).status_code,404)
            self.assertEqual((Path(root)/'records.sqlite3').stat().st_mode & 0o777,0o600)
        store=ResponseStore(ttl_seconds=1)
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider(),response_store=store)) as client:
            with patch('kingogpt.response_store.time.time',return_value=100):record=post(client,store=True).json()
            self.assertEqual(client.get('/v1/chat/completions/'+record['id']).status_code,404)

    def test_default_false_and_null_do_not_open_database(self):
        with tempfile.TemporaryDirectory() as root:
            occupied=Path(root)/'occupied';occupied.write_text('not a directory')
            for stream in (False,True):
                store=ResponseStore(occupied/'private.sqlite3')
                with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider(),response_store=store)) as client:
                    for extra in ({},{'store':False},{'store':None}):
                        response=post(client,stream=stream,**extra)
                        self.assertEqual(response.status_code,200,response.text)
                    self.assertIsNone(store._db)

    def test_client_scopes_and_response_namespaces_cannot_read_each_other(self):
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider())) as client:
            def create(key):return client.post('/v1/chat/completions',headers={'Authorization':'Bearer '+key},json={'model':'kingogpt','messages':[{'role':'user','content':key}],'store':True}).json()
            a=create('a');b=create('b')
            self.assertEqual(client.get('/v1/chat/completions/'+a['id'],headers={'Authorization':'Bearer b'}).status_code,404)
            self.assertEqual(client.post('/v1/chat/completions/'+a['id'],headers={'Authorization':'Bearer b'},json={'metadata':{}}).status_code,404)
            self.assertEqual(client.delete('/v1/chat/completions/'+a['id'],headers={'Authorization':'Bearer b'}).status_code,404)
            records=client.get('/v1/chat/completions',headers={'Authorization':'Bearer b'}).json()['data']
            self.assertEqual([r['id'] for r in records],[b['id']])
            self.assertEqual(client.get('/v1/responses/'+a['id'],headers={'Authorization':'Bearer a'}).status_code,404)
            r=client.post('/v1/responses',headers={'Authorization':'Bearer a'},json={'model':'kingogpt','input':'separate'}).json()
            self.assertEqual(client.get('/v1/chat/completions/'+r['id'],headers={'Authorization':'Bearer a'}).status_code,404)
            self.assertEqual(len(client.get('/v1/chat/completions',headers={'Authorization':'Bearer a'}).json()['data']),1)

    def test_list_pagination_order_metadata_and_model_filters(self):
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider())) as client:
            records=[post(client,store=True,metadata={'group':str(i%2),'odd"[key]':'safe'}).json() for i in range(5)]
            first=client.get('/v1/chat/completions',params={'limit':2}).json()
            self.assertEqual([x['id'] for x in first['data']],[x['id'] for x in records[:2]])
            self.assertTrue(first['has_more'])
            second=client.get('/v1/chat/completions',params={'limit':2,'after':first['last_id']}).json()
            self.assertEqual([x['id'] for x in second['data']],[x['id'] for x in records[2:4]])
            descending=client.get('/v1/chat/completions',params={'order':'desc','limit':2}).json()
            self.assertEqual([x['id'] for x in descending['data']],[x['id'] for x in records[-1:-3:-1]])
            filtered=client.get('/v1/chat/completions',params={'metadata[group]':'1','metadata[odd"[key]]':'safe'}).json()['data']
            self.assertEqual([x['id'] for x in filtered],[records[1]['id'],records[3]['id']])
            self.assertEqual(client.get('/v1/chat/completions',params={'model':'missing'}).json()['data'],[])
            self.assertEqual(client.get('/v1/chat/completions',params={'after':'foreign-id'}).status_code,400)
            for params in ({'limit':'0'},{'limit':'101'},{'limit':'x'},{'order':'wrong'}):
                self.assertEqual(client.get('/v1/chat/completions',params=params).status_code,400)

    def test_paging_orders_creation_time_when_streams_finish_out_of_order(self):
        store=ResponseStore()
        for key,created in [('earlier-stream',100),('older-stream-finishes-late',90),('equal-time-later-write',100)]:
            store.put(_chat_owner(None),{'id':key,'object':'chat.completion','created':created,'model':'kingogpt','metadata':{}},[])
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider(),response_store=store)) as client:
            expected=['older-stream-finishes-late','earlier-stream','equal-time-later-write']
            self.assertEqual([r['id'] for r in client.get('/v1/chat/completions').json()['data']],expected)
            self.assertEqual([r['id'] for r in client.get('/v1/chat/completions',params={'order':'desc'}).json()['data']],expected[::-1])
            first=client.get('/v1/chat/completions',params={'limit':1}).json()
            second=client.get('/v1/chat/completions',params={'limit':1,'after':first['last_id']}).json()
            third=client.get('/v1/chat/completions',params={'limit':1,'after':second['last_id']}).json()
            self.assertEqual([p['data'][0]['id'] for p in (first,second,third)],expected)
            self.assertFalse(third['has_more'])

    def test_messages_are_input_only_stable_and_include_actual_image_snapshot(self):
        class ImageProvider:
            def complete(self,prompt,instruction=None,on_chunk=None,*,images=None):return 'image description'
        original=[{'role':'system','content':'rule'},{'role':'user','content':[{'type':'text','text':'describe'},
            {'type':'image_url','image_url':{'url':'https://public.example/image.png'}}]}]
        with patch('kingogpt.media.download_image',return_value=png()),TestClient(create_app(settings=ServerSettings(),provider=ImageProvider())) as client:
            record=post(client,store=True,messages=original).json()
            messages=client.get('/v1/chat/completions/'+record['id']+'/messages',params={'limit':1}).json()
            self.assertEqual(len(messages['data']),1);self.assertTrue(messages['has_more'])
            second=client.get('/v1/chat/completions/'+record['id']+'/messages',params={'after':messages['last_id']}).json()
            item=second['data'][0]
            self.assertEqual(item['role'],'user');self.assertIsNone(item['content'])
            self.assertTrue(item['content_parts'][1]['image_url']['url'].startswith('data:image/png;base64,'))
            self.assertEqual(len(second['data']),1)
            self.assertFalse(second['has_more'])
            self.assertEqual(client.get('/v1/chat/completions/'+record['id']+'/messages',params={'order':'desc'}).json()['data'][0]['id'],item['id'])
            self.assertNotIn('base64',original[1]['content'][1]['image_url']['url'])

    def test_actual_sdk_auto_pagination_metadata_update_and_input_messages(self):
        with TestClient(create_app(settings=ServerSettings(),provider=FakeProvider('answer'))) as client:
            with OpenAI(api_key='fixture',base_url='http://testserver/v1',http_client=client) as sdk:
                records=[sdk.chat.completions.create(model='kingogpt',messages=[{'role':'user','content':str(i)}],store=True,metadata={'batch':'sdk'}) for i in range(3)]
                listed=list(sdk.chat.completions.list(limit=1,metadata={'batch':'sdk'}))
                self.assertEqual([r.id for r in listed],[r.id for r in records])
                revised=sdk.chat.completions.update(records[0].id,metadata={'batch':'updated'})
                self.assertEqual(revised.metadata,{'batch':'updated'})
                messages=list(sdk.chat.completions.messages.list(records[0].id,limit=1))
                self.assertEqual(messages[0].content,'0')
                self.assertTrue(sdk.chat.completions.delete(records[0].id).deleted)

    def test_stream_is_retrievable_with_same_identity_usage_and_stop_result(self):
        for answer,extra in [('prefix<END>suffix',{'stop':'<END>'}),
                ('{"operation":"op_1","parameters":{}}',{'tools':[{'type':'function','function':{'name':'lookup','parameters':{'type':'object','properties':{}}}}],'tool_choice':'required'})]:
            provider=FakeProvider(answer,chunks=list(answer))
            with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                response=post(client,store=True,stream=True,stream_options={'include_usage':True},metadata={'source':'stream'},**extra)
                events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
                self.assertNotIn('error',response.text)
                completion_id=events[0]['id']
                record=client.get('/v1/chat/completions/'+completion_id).json()
                self.assertEqual(record['id'],completion_id)
                self.assertEqual(record['created'],events[0]['created'])
                self.assertEqual(record['usage'],events[-1]['usage'])
                self.assertEqual(record['metadata'],{'source':'stream'})
                message=record['choices'][0]['message']
                self.assertEqual(message.get('content'),'prefix' if 'stop' in extra else None)

    def test_storage_failure_never_reports_a_successful_stream_finish(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'occupied';path.write_text('occupied')
            for stream in (False,True):
                with TestClient(create_app(settings=ServerSettings(response_store_path=path/'private.sqlite3'),provider=FakeProvider())) as client:
                    response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'hello'}],'store':True,'stream':stream})
                self.assertIn('response_storage_unavailable',response.text)
                self.assertNotIn('private.sqlite3',response.text)
                if stream:self.assertNotIn('"finish_reason": "stop"',response.text)
                else:self.assertEqual(response.status_code,503)

    def test_bad_storage_options_and_unimplemented_output_requests_do_not_infer(self):
        provider=FakeProvider()
        cases=[{'store':'true'},{'store':1},{'metadata':{'k':1}},{'metadata':{'k':'x'*513}},
            {'modalities':['audio'],'audio':{'voice':'alloy','format':'wav'}},{'audio':{}},
            {'prediction':{'type':'content','content':'prefill'}},{'web_search_options':{}},{'service_tier':'priority'}]
        with TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            for extra in cases:
                response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'hello'}],**extra})
                self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(provider.calls,[])
            record=post(client,store=True,modalities=['text']).json()
            for bad in ({},{'metadata':{},'model':'different'},{'metadata':{'k':False}}):
                self.assertEqual(client.post('/v1/chat/completions/'+record['id'],json=bad).status_code,400)

    def test_concurrent_app_instances_share_records_and_atomic_metadata_updates(self):
        with tempfile.TemporaryDirectory() as root:
            settings=ServerSettings(response_store_path=Path(root)/'shared.sqlite3')
            with TestClient(create_app(settings=settings,provider=FakeProvider())) as a,TestClient(create_app(settings=settings,provider=FakeProvider())) as b:
                def create(i):return post(a if i%2 else b,store=True,metadata={'number':str(i)}).json()
                with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(create,range(8)))
                self.assertEqual(len(b.get('/v1/chat/completions').json()['data']),8)
                for i,record in enumerate(records):
                    updated=b.post('/v1/chat/completions/'+record['id'],json={'metadata':{'changed':str(i)}}).json()
                    self.assertEqual(a.get('/v1/chat/completions/'+record['id']).json(),updated)

    def test_failed_generation_is_not_stored(self):
        class Failed:
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                if on_chunk:await on_chunk('partial')
                raise RuntimeError('private-provider-value')
        with TestClient(create_app(settings=ServerSettings(),provider=Failed())) as client:
            response=post(client,stream=True,store=True)
            self.assertIn('error',response.text)
            self.assertNotIn('private-provider-value',response.text)
            self.assertEqual(client.get('/v1/chat/completions').json()['data'],[])


class ChatCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_stream_is_sorted_by_its_creation_time_not_later_save_time(self):
        class Overlap:
            def __init__(self):self.started=asyncio.Event();self.release=asyncio.Event()
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                if 'slow' in prompt:
                    self.started.set()
                    await self.release.wait()
                    if on_chunk:await on_chunk('slow result')
                    return 'slow result'
                return 'fast result'
        provider=Overlap();store=ResponseStore();clock={'now':100}
        app=create_app(settings=ServerSettings(max_concurrency=2),provider=provider,response_store=store)
        with patch('kingogpt.openai_server.time.time',side_effect=lambda:clock['now']):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
                slow=asyncio.create_task(client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'slow'}],'store':True,'stream':True}))
                try:
                    await asyncio.wait_for(provider.started.wait(),1)
                    clock['now']=105
                    fast=await client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'fast'}],'store':True})
                    provider.release.set()
                    response=await asyncio.wait_for(slow,2)
                    first_event=json.loads(next(line[6:] for line in response.text.splitlines() if line.startswith('data: ')))
                    listed=(await client.get('/v1/chat/completions')).json()['data']
                    self.assertEqual([x['id'] for x in listed],[first_event['id'],fast.json()['id']])
                    self.assertEqual([x['created'] for x in listed],[100,105])
                finally:
                    provider.release.set()
                    if not slow.done():slow.cancel()
        store.close()

    async def test_actual_http_disconnect_before_completion_never_opens_storage(self):
        class Pending:
            def __init__(self):self.started=asyncio.Event();self.cancelled=False
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                try:
                    if on_chunk:await on_chunk('partial')
                    self.started.set()
                    await asyncio.Event().wait()
                finally:self.cancelled=True
        provider=Pending();store=ResponseStore()
        app=create_app(settings=ServerSettings(),provider=provider,response_store=store)
        sent=False;output=[]
        async def receive():
            nonlocal sent
            if not sent:
                sent=True
                return {'type':'http.request','body':json.dumps({'model':'kingogpt','messages':[{'role':'user','content':'hello'}],'store':True,'stream':True}).encode(),'more_body':False}
            await provider.started.wait()
            return {'type':'http.disconnect'}
        async def send(message):output.append(message)
        scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.3'},'method':'POST',
            'path':'/v1/chat/completions','raw_path':b'/v1/chat/completions','root_path':'',
            'query_string':b'','scheme':'http','http_version':'1.1','headers':[(b'content-type',b'application/json')],
            'server':('test',80),'client':('test',123)}
        await asyncio.wait_for(app(scope,receive,send),2)
        self.assertTrue(provider.cancelled)
        self.assertIsNone(store._db)
        self.assertNotIn(b'"finish_reason": "stop"',b''.join(m.get('body',b'') for m in output))
