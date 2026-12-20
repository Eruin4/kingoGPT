"""Independent Chat choices retain SDK, persistence and cancellation semantics."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import BaseModel

from kingogpt.exceptions import NativeIncompleteError
from kingogpt.openai_server import ServerSettings, create_app, _prepare_chat_request
from kingogpt.response_store import ResponseStore
from kingogpt.limits import CHARACTERS_PER_TOKEN


def settings(**kw):
    return ServerSettings(response_store_path=':memory:', upstream_mode='playground', antislop_mode='off', **kw)


def body(**kw):
    return {'model':'kingogpt','messages':[{'role':'user','content':'Choose an independent item.'}], **kw}


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith('data: ') and line != 'data: [DONE]']


class Provider:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    async def complete_async(self, prompt, instruction=None, on_chunk=None):
        self.calls.append((prompt, instruction))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if on_chunk:
            for part in [answer[:3], answer[3:]]:
                await on_chunk(part)
        return answer


def sdk(transport):
    return OpenAI(api_key='local', base_url='http://testserver/v1', http_client=transport,
                  max_retries=0, _strict_response_validation=True)


class MultipleChoiceTests(unittest.TestCase):
    def test_sdk_nonstream_uses_three_generations_and_sums_each_completion(self):
        answers=['red', 'green long', '서울😀 exact  ']
        provider=Provider(answers)
        with TestClient(create_app(settings=settings(), provider=provider)) as transport:
            result=sdk(transport).chat.completions.create(**body(n=3))
        self.assertEqual([c.index for c in result.choices], [0,1,2])
        self.assertEqual([c.message.content for c in result.choices], answers)
        self.assertEqual(len(provider.calls),3)
        self.assertEqual(provider.calls, [provider.calls[0]]*3)
        self.assertEqual(result.usage.completion_tokens, sum(-(-len(a)//CHARACTERS_PER_TOKEN) for a in answers))
        self.assertEqual(result.usage.total_tokens, result.usage.prompt_tokens+result.usage.completion_tokens)
        self.assertEqual(result.usage.token_count_source, 'estimated')

    def test_sdk_stream_indices_single_identity_final_usage_and_stored_all_choices(self):
        answers=['  서울😀\\t\t exact  ', 'independent second']
        provider=Provider(answers)
        with TestClient(create_app(settings=settings(), provider=provider)) as transport:
            client=sdk(transport)
            chunks=list(client.chat.completions.create(**body(n=2, stream=True, store=True,
                stream_options={'include_usage':True,'include_obfuscation':False})))
            self.assertEqual(len({c.id for c in chunks}),1)
            self.assertEqual(len({c.created for c in chunks}),1)
            self.assertEqual(chunks[-1].choices,[])
            self.assertTrue(all(c.usage is None for c in chunks[:-1]))
            for i, answer in enumerate(answers):
                choices=[c for chunk in chunks for c in chunk.choices if c.index==i]
                self.assertEqual(''.join(c.delta.content or '' for c in choices),answer)
                self.assertEqual(choices[0].delta.role,'assistant')
                self.assertEqual([c.finish_reason for c in choices if c.finish_reason],['stop'])
            stored=client.chat.completions.retrieve(chunks[0].id)
            self.assertEqual([c.message.content for c in stored.choices],answers)
            self.assertEqual(stored.usage, chunks[-1].usage)
            client.chat.completions.delete(stored.id)
        self.assertEqual(len(provider.calls),2)

    def test_sdk_stream_helper_parses_both_structured_choices(self):
        class Item(BaseModel):
            value: int
        provider=Provider(['{"value":11}','{"value":29}'])
        with TestClient(create_app(settings=settings(),provider=provider)) as transport:
            with sdk(transport).chat.completions.stream(**body(n=2), response_format=Item) as stream:
                list(stream)
                result=stream.get_final_completion()
        self.assertEqual([c.message.parsed.value for c in result.choices],[11,29])

    def test_each_tool_choice_has_independent_calls_and_serial_constraint(self):
        def decision(keys):
            return json.dumps({'operations':[{'operation':'op_1','parameters':{'key':key}} for key in keys]})
        tool={'type':'function','function':{'name':'record','parameters':{'type':'object',
            'properties':{'key':{'type':'string'}},'required':['key'],'additionalProperties':False}}}
        for streaming in [False,True]:
            provider=Provider([decision(['bad','extra']),decision(['left']),decision(['right'])])
            with self.subTest(stream=streaming), TestClient(create_app(settings=settings(),provider=provider)) as transport:
                client=sdk(transport)
                if streaming:
                    with client.chat.completions.stream(**body(n=2,tools=[tool],tool_choice='required',parallel_tool_calls=False)) as stream:
                        list(stream); result=stream.get_final_completion()
                else:
                    result=client.chat.completions.create(**body(n=2,tools=[tool],tool_choice='required',parallel_tool_calls=False))
                calls=[c.message.tool_calls for c in result.choices]
                self.assertEqual([len(c) for c in calls],[1,1])
                self.assertEqual([json.loads(c[0].function.arguments)['key'] for c in calls],['left','right'])
                self.assertEqual(len({c[0].id for c in calls}),2)
                self.assertTrue(all(c.finish_reason=='tool_calls' for c in result.choices))
                self.assertEqual(len(provider.calls),3)
                self.assertIn('could not validate',provider.calls[1][0])
                self.assertEqual(provider.calls[0],provider.calls[2])

    def test_stop_and_native_incomplete_are_local_to_each_choice(self):
        for streaming in [False,True]:
            provider=Provider(['left<END>ignored',NativeIncompleteError('length','partial second')])
            with self.subTest(stream=streaming), TestClient(create_app(settings=settings(),provider=provider)) as transport:
                response=transport.post('/v1/chat/completions',json=body(n=2,stop='<END>',stream=streaming,store=True))
                self.assertEqual(response.status_code,200,response.text)
                payload=transport.get('/v1/chat/completions/'+events(response)[0]['id']).json() if streaming else response.json()
                self.assertEqual([c['message']['content'] for c in payload['choices']],['left','partial second'])
                self.assertEqual([c['finish_reason'] for c in payload['choices']],['stop','length'])
                self.assertEqual(len(provider.calls),2)

    def test_choice_count_validation_precedes_media_store_and_inference(self):
        provider=Provider([])
        app=create_app(settings=settings(),provider=provider)
        with TestClient(app) as transport, patch('kingogpt.openai_server.prepare_images') as media:
            for count in [True,False,0,-1,129,2.5,'2',[],{},1e200]:
                response=transport.post('/v1/chat/completions',json=body(n=count,store=True))
                self.assertEqual(response.status_code,400,(count,response.text))
                self.assertEqual(response.json()['error']['param'],'n')
            media.assert_not_called()
            self.assertEqual(provider.calls,[])
            self.assertIsNone(app.state.response_store._db)

    def test_boundary_and_nullable_counts_preserve_single_choice_defaults(self):
        for count, expected in [(None,1),(1.0,1),(2.0,2),(128,128)]:
            provider=Provider(['answer']*expected)
            with self.subTest(count=count), TestClient(create_app(settings=settings(),provider=provider)) as transport:
                response=transport.post('/v1/chat/completions',json=body(n=count))
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual([c['index'] for c in response.json()['choices']],list(range(expected)))
                self.assertEqual(len(provider.calls),expected)

    def test_responses_does_not_silently_accept_multiple_choices(self):
        provider=Provider([])
        with TestClient(create_app(settings=settings(),provider=provider)) as transport:
            response=transport.post('/v1/responses',json={'model':'kingogpt','input':'hi','n':2})
            self.assertEqual(response.status_code,400,response.text)
            self.assertEqual(response.json()['error']['param'],'n')
        self.assertEqual(provider.calls,[])

    def test_stored_choices_and_original_inputs_survive_reopen_and_metadata_update(self):
        with tempfile.TemporaryDirectory() as folder:
            config=ServerSettings(response_store_path=Path(folder)/'responses.sqlite3',upstream_mode='playground')
            with TestClient(create_app(settings=config,provider=Provider(['one','two','three']))) as transport:
                record=transport.post('/v1/chat/completions',json=body(n=3,store=True,metadata={'case':'multi'})).json()
            provider=Provider([])
            with TestClient(create_app(settings=config,provider=provider)) as transport:
                self.assertEqual(transport.get('/v1/chat/completions/'+record['id']).json(),record)
                messages=transport.get('/v1/chat/completions/'+record['id']+'/messages').json()['data']
                self.assertEqual([(m['role'],m['content']) for m in messages],[(m['role'],m['content']) for m in body()['messages']])
                updated=transport.post('/v1/chat/completions/'+record['id'],json={'metadata':{'case':'changed'}}).json()
                self.assertEqual(updated['choices'],record['choices'])
                self.assertEqual(transport.delete('/v1/chat/completions/'+record['id']).status_code,200)
                self.assertEqual(transport.get('/v1/chat/completions/'+record['id']).status_code,404)
            self.assertEqual(provider.calls,[])

    def test_failed_later_choice_stops_generation_and_never_stores_partial_record(self):
        for streaming in [False,True]:
            provider=Provider(['first',RuntimeError('private failure'),'must not run'])
            with self.subTest(stream=streaming), TestClient(create_app(settings=settings(),provider=provider)) as transport:
                response=transport.post('/v1/chat/completions',json=body(n=3,store=True,stream=streaming,
                    **({'stream_options':{'include_usage':True}} if streaming else {})))
                self.assertNotIn('private failure',response.text)
                if streaming:
                    items=events(response)
                    self.assertIn('error',items[-1])
                    self.assertFalse(any(e.get('usage') for e in items))
                    self.assertEqual(response.text.count('data: [DONE]'),1)
                    self.assertFalse(any(c.get('index')==2 for e in items for c in e.get('choices',[])))
                else:
                    self.assertEqual(response.status_code,502,response.text)
                self.assertEqual(transport.get('/v1/chat/completions').json()['data'],[])
            self.assertEqual(len(provider.calls),2)


class MultipleChoiceLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_on_second_choice_cancels_active_and_never_starts_third(self):
        for streaming, during_send in [(False, False), (True, False), (True, True)]:
            class Pending:
                def __init__(self):
                    self.calls=0;self.started=asyncio.Event();self.cancelled=False
                async def complete_async(self,prompt,instruction=None,on_chunk=None):
                    self.calls+=1
                    if self.calls==1:
                        if on_chunk:await on_chunk('first')
                        return 'first'
                    try:
                        if on_chunk:await on_chunk('partial')
                        self.started.set()
                        await asyncio.Event().wait()
                    finally:self.cancelled=True
            provider=Pending();store=ResponseStore(':memory:')
            app=create_app(settings=settings(),provider=provider,response_store=store)
            sent=False;output=[]
            sending_partial = asyncio.Event()
            async def receive():
                nonlocal sent
                if not sent:
                    sent=True
                    return {'type':'http.request','body':json.dumps(body(n=3,stream=streaming,store=True)).encode(),'more_body':False}
                await (sending_partial if during_send else provider.started).wait()
                return {'type':'http.disconnect'}
            async def send(message):
                output.append(message)
                if during_send and b'"content":"partial"' in message.get('body', b''):
                    sending_partial.set()
                    await asyncio.Event().wait()
            scope={'type':'http','asgi':{'version':'3.0','spec_version':'2.3'},'method':'POST',
                'path':'/v1/chat/completions','raw_path':b'/v1/chat/completions','root_path':'',
                'query_string':b'','scheme':'http','http_version':'1.1','headers':[(b'content-type',b'application/json')],
                'server':('test',80),'client':('test',123)}
            with self.subTest(stream=streaming, during_send=during_send):
                await asyncio.wait_for(app(scope,receive,send),2)
                self.assertTrue(provider.cancelled)
                self.assertEqual(provider.calls,2)
                self.assertIsNone(store._db)
                if not streaming:
                    self.assertEqual(next(m['status'] for m in output if m['type']=='http.response.start'),499)
            store.close()

    async def test_overall_deadline_cancels_later_choice_without_storing(self):
        for streaming in [False,True]:
            class Slow:
                def __init__(self):self.calls=0;self.cancelled=False
                async def complete_async(self,prompt,instruction=None,on_chunk=None):
                    self.calls+=1
                    if self.calls==1:return 'first'
                    try:await asyncio.Event().wait()
                    finally:self.cancelled=True
            provider=Slow();app=create_app(settings=settings(request_timeout=.03),provider=provider)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as transport:
                response=await transport.post('/v1/chat/completions',json=body(n=3,stream=streaming,store=True))
                if streaming:self.assertEqual(events(response)[-1]['error']['code'],'upstream_timeout')
                else:self.assertEqual(response.status_code,504,response.text)
                self.assertTrue(provider.cancelled)
                self.assertEqual(provider.calls,2)
                self.assertIsNone(app.state.response_store._db)

    async def test_parallel_requests_share_admission_slots_without_mixing_choices(self):
        class Overlap:
            def __init__(self):self.active=0;self.maximum=0;self.calls=[]
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                self.active+=1;self.maximum=max(self.maximum,self.active)
                self.calls.append(prompt)
                try:
                    await asyncio.sleep(.01)
                    return 'LEFT' if 'LEFT' in prompt else 'RIGHT'
                finally:self.active-=1
        provider=Overlap();app=create_app(settings=settings(max_concurrency=2),provider=provider)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as transport:
            responses=await asyncio.gather(*(transport.post('/v1/chat/completions',json={**body(n=3),
                'messages':[{'role':'user','content':name}]}) for name in ['LEFT','RIGHT']))
        self.assertEqual(provider.maximum,2)
        self.assertEqual(provider.active,0)
        self.assertEqual(len(provider.calls),6)
        for name,response in zip(['LEFT','RIGHT'],responses):
            self.assertEqual([c['message']['content'] for c in response.json()['choices']],[name]*3)

    async def test_closing_suspended_stream_closes_active_native_choice(self):
        from kingogpt.openai_server import _stream_chat_completion
        class Pending:
            def __init__(self):self.cancelled=False
            async def complete_async(self,prompt,instruction=None,on_chunk=None):
                try:
                    await on_chunk('visible partial')
                    await asyncio.Event().wait()
                finally:self.cancelled=True
        provider=Pending();config=settings();request=body(n=2,stream=True)
        generator=_stream_chat_completion(provider,asyncio.Semaphore(1),config,_prepare_chat_request(request,config),request)
        await anext(generator)  # assistant role
        await anext(generator)  # suspend while native generation remains active
        await generator.aclose()
        self.assertTrue(provider.cancelled)
