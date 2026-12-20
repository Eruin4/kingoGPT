"""Actual SDK conversation CRUD, typed caller history and atomic completion."""
from concurrent.futures import ThreadPoolExecutor
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock,patch

from fastapi.testclient import TestClient
from openai import OpenAI,NotFoundError
from openai.types.conversations import Conversation
from openai.types.conversations.message import Message
from kingogpt.openai_server import ServerSettings,create_app


class Provider:
    def __init__(self):self.calls=[];self.answers=['answer']
    def complete(self,prompt,instruction=None,on_chunk=None,**kwargs):
        self.calls.append({'prompt':prompt,'instruction':instruction,'images':kwargs.get('images')})
        text=self.answers.pop(0) if len(self.answers)>1 else self.answers[0]
        if on_chunk:on_chunk(text)
        return text


class ConversationAPITests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider=Provider();self.settings=ServerSettings(response_store_path=self.root/'state.sqlite3',tool_attempts=1,antislop_mode='off')
        self.app=create_app(settings=self.settings,provider=self.provider)
        self.client=self.enterContext(TestClient(self.app,headers={'Authorization':'Bearer local'}))
        self.sdk=OpenAI(base_url='http://testserver/v1',api_key='local',http_client=self.client,max_retries=0)

    def create(self,**body):
        result=self.client.post('/v1/conversations',json=body);self.assertEqual(result.status_code,200,result.text);return result.json()

    def post(self,**body):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'next question',**body})

    def items(self,identity,**query):
        result=self.client.get('/v1/conversations/'+identity+'/items',params={'order':'asc',**query})
        self.assertEqual(result.status_code,200,result.text);return result.json()['data']

    def test_actual_sdk_crud_metadata_paging_and_strict_message_models(self):
        conversation=self.sdk.conversations.create(metadata={'topic':'one'},items=[{'role':'user','content':'facts 42'}])
        Conversation.model_validate(conversation.model_dump())
        self.assertEqual(conversation.object,'conversation')
        updated=self.sdk.conversations.update(conversation.id,metadata={'topic':'','next':'value'})
        self.assertEqual(updated.metadata,{'next':'value'})
        added=self.sdk.conversations.items.create(conversation.id,items=[{'role':'assistant','content':'recorded'},{'role':'user','content':'second'}])
        self.assertEqual(len(added.data),2)
        for entry in added.data:Message.model_validate(entry.model_dump())
        page=self.sdk.conversations.items.list(conversation.id,order='asc',limit=1)
        self.assertTrue(page.has_more)
        rest=self.sdk.conversations.items.list(conversation.id,order='asc',after=page.last_id)
        self.assertEqual([x.id for x in rest.data],[x.id for x in added.data])
        item=self.sdk.conversations.items.retrieve(added.data[0].id,conversation_id=conversation.id)
        self.assertEqual(item.content[0].text,'recorded')
        deleted=self.sdk.conversations.items.delete(item.id,conversation_id=conversation.id)
        self.assertEqual(deleted.id,conversation.id)
        with self.assertRaises(NotFoundError):self.sdk.conversations.items.retrieve(item.id,conversation_id=conversation.id)
        self.assertEqual(self.provider.calls,[])  # CRUD never starts inference.
        self.assertTrue(self.sdk.conversations.delete(conversation.id).deleted)

    def test_response_appends_only_new_inputs_and_outputs_and_inherits_no_top_instructions(self):
        conversation=self.create(items=[{'role':'user','content':'initial facts'}])
        original=self.items(conversation['id'])
        first=self.post(conversation=conversation['id'],instructions='REQUEST_ONLY_SENTINEL',input='first turn')
        self.assertEqual(first.status_code,200,first.text);self.assertEqual(first.json()['conversation'],{'id':conversation['id']})
        saved=self.items(conversation['id']);self.assertEqual(len(saved),3)
        self.assertEqual(saved[0]['id'],original[0]['id'])
        second=self.post(conversation={'id':conversation['id']},input='second turn',store=False)
        self.assertEqual(second.status_code,200,second.text)
        self.assertEqual(len(self.items(conversation['id'])),5)
        self.assertNotIn('REQUEST_ONLY_SENTINEL',self.provider.calls[-1]['prompt'])
        self.assertNotIn('REQUEST_ONLY_SENTINEL',self.provider.calls[-1]['instruction'] or '')
        self.assertEqual(self.client.get('/v1/responses/'+second.json()['id']).status_code,404)
        self.assertEqual(self.client.delete('/v1/responses/'+first.json()['id']).status_code,200)
        self.assertEqual(len(self.items(conversation['id'])),5)
        for entry in self.items(conversation['id']):Message.model_validate(entry)

    def test_automatic_compaction_reuses_a_checkpoint_until_items_are_deleted(self):
        option = [{'type': 'compaction'}]
        for background in (False, True):
            with self.subTest(background=background):
                report = 'Original report text. ' + 'x' * 154000
                conv = self.create(items=[{'role': 'user', 'content': 'Track the report.'},
                                          {'role': 'assistant', 'content': report}])['id']
                original = self.items(conv)
                calls = len(self.provider.calls)
                self.provider.answers = ['{"summary":"Earlier report context."}',
                                         '{"summary":"The report included CACHED_SENTINEL."}', 'Report noted.']
                response = self.post(conversation=conv, input='Read the report.', background=background,
                                     stream=background, store=False, context_management=option)
                self.assertEqual(response.status_code, 200, response.text[:1200])
                if background:
                    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
                    self.assertEqual(events[-1]['type'], 'response.completed')
                    completed = events[-1]['response']
                else:
                    completed = response.json()
                self.assertEqual([item['type'] for item in completed['output']], ['compaction', 'message'])
                saved = self.items(conv)
                self.assertEqual(saved[:2], original)
                self.assertEqual([item['type'] for item in saved], ['message'] * 4)
                self.assertEqual(len(self.provider.calls), calls + 3)

                self.provider.answers = ['Read from checkpoint.']
                followup = self.post(conversation=conv, input='Recall the report.', store=False, context_management=option)
                self.assertEqual(followup.status_code, 200, followup.text[:1200])
                self.assertEqual(len(self.provider.calls), calls + 4)
                self.assertIn('CACHED_SENTINEL', self.provider.calls[-1]['prompt'])
                self.assertNotIn('x' * 100, self.provider.calls[-1]['prompt'])

                checkpoint = completed['output'][0]
                self.assertEqual(self.post(input=[checkpoint, {'role': 'user', 'content': 'Continue.'}]).status_code, 400)
                self.assertEqual(self.client.delete(f'/v1/conversations/{conv}/items/{original[1]["id"]}').status_code, 200)
                continued = self.post(conversation=conv, input='Continue after deletion.', store=False, context_management=option)
                self.assertEqual(continued.status_code, 200, continued.text[:1200])
                self.assertNotIn('CACHED_SENTINEL', self.provider.calls[-1]['prompt'])

    def test_actual_sdk_streams_and_background_replay_commit_once(self):
        conversation=self.sdk.conversations.create(items=[{'role':'user','content':'initial'}])
        for background in (False,True):
            before=len(self.items(conversation.id))
            events=list(self.sdk.responses.create(model='kingogpt',conversation=conversation.id,input='next',stream=True,background=background))
            created=next(x.response for x in events if x.type=='response.created')
            done=next(x.response for x in events if x.type=='response.completed')
            self.assertEqual(created.conversation.id,conversation.id)
            self.assertEqual(done.conversation.id,conversation.id)
            self.assertEqual(len(self.items(conversation.id)),before+2)
            if background:
                replay=list(self.sdk.responses.retrieve(done.id,stream=True,starting_after=0))
                self.assertTrue(any(x.type=='response.completed' for x in replay))
                self.assertEqual(len(self.items(conversation.id)),before+2)

    def test_namespaced_custom_and_function_results_keep_ids_and_raw(self):
        conversation=self.create()
        tools=[{'type':'namespace','name':'caller','description':'Caller operations','tools':[
            {'type':'custom','name':'emit','format':{'type':'text'}},
            {'type':'function','name':'record','parameters':{'type':'object','properties':{'value':{'type':'integer'}},'required':['value']}}]}]
        raw=' \tkept: 42\n';self.provider.answers=[json.dumps({'operation':'op_1','input':raw})]
        first=self.post(conversation=conversation['id'],tools=tools,tool_choice='required')
        self.assertEqual(first.status_code,200,first.text)
        call=first.json()['output'][0];self.assertEqual(call['namespace'],'caller')
        self.provider.answers=[json.dumps({'operation':'op_2','parameters':{'value':42}})]
        second=self.post(conversation=conversation['id'],tools=tools,tool_choice='required',input=[{'type':'custom_tool_call_output','call_id':call['call_id'],'output':'actual 42'}])
        self.assertEqual(second.status_code,200,second.text)
        function=second.json()['output'][0]
        self.provider.answers=['completed']
        third=self.post(conversation=conversation['id'],input=[{'type':'function_call_output','call_id':function['call_id'],'output':'recorded 42'}])
        self.assertEqual(third.status_code,200,third.text)
        items=self.items(conversation['id'])
        saved=next(x for x in items if x['type']=='custom_tool_call')
        self.assertEqual((saved['id'],saved['call_id'],saved['namespace'],saved['input']),(call['id'],call['call_id'],'caller',raw))
        self.assertEqual(sum(x['type']=='custom_tool_call_output' for x in items),1)
        self.assertEqual(sum(x['type']=='function_call_output' for x in items),1)

    def test_unknown_conversation_and_conflicting_controls_fail_before_media_or_inference(self):
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            for body,status in [({'conversation':'conv_missing'},404),({'conversation':{}},400),
                ({'conversation':{'id':'conv_missing','metadata':{}}},400),({'conversation':'conv_missing','previous_response_id':'resp_missing'},400)]:
                result=self.post(**body,input=[{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/image.png'}]}])
                self.assertEqual(result.status_code,status,result.text)
            fetch.assert_not_called()
        self.assertEqual(self.provider.calls,[])

    def test_bad_item_shapes_and_metadata_are_explicit_and_atomic(self):
        for items in ('',0,{},[{'role':'user','content':'x'}]*21):
            result=self.client.post('/v1/conversations',json={'items':items})
            self.assertEqual(result.status_code,400,result.text)
        conversation=self.create(items=[{'role':'user','content':'original'}])
        identity=conversation['id'];before=self.items(identity)
        for items in ([{'role':'user','content':'valid'},{'type':'unsupported'}],[{'role':'user','content':'bad','status':'wrong'}],
                      [{'type':'function_call_output','call_id':'unknown','output':'invented'}]):
            result=self.client.post('/v1/conversations/'+identity+'/items',json={'items':items})
            self.assertEqual(result.status_code,400,result.text)
            self.assertTrue(result.json()['error']['param'].startswith('items'),result.text)
            self.assertEqual(self.items(identity),before)
        self.assertEqual(self.client.post('/v1/conversations/'+identity,json={'metadata':{'numeric':1}}).status_code,400)

    def test_reference_reuse_and_conversation_deletion_retention_are_distinct(self):
        first=self.create(items=[{'role':'user','content':'kept facts'}]);entry=self.items(first['id'])[0]
        self.assertEqual(self.client.delete('/v1/conversations/'+first['id']).status_code,200)
        self.assertEqual(self.client.get('/v1/conversations/'+first['id']).status_code,404)
        second=self.create(items=[{'type':'item_reference','id':entry['id']}])
        self.assertEqual(self.items(second['id'])[0]['id'],entry['id'])
        result=self.post(input=[{'type':'item_reference','id':entry['id']}],store=False)
        self.assertEqual(result.status_code,200,result.text);self.assertIn('kept facts',self.provider.calls[-1]['prompt'])
        self.assertEqual(self.client.delete('/v1/conversations/'+second['id']+'/items/'+entry['id']).status_code,200)
        self.assertEqual(self.post(input=[{'type':'item_reference','id':entry['id']}]).status_code,404)

    def test_item_reference_from_existing_response_output_is_owner_scoped(self):
        first=self.post();entry=first.json()['output'][0]
        created=self.create(items=[{'type':'item_reference','id':entry['id']}])
        self.assertEqual(self.items(created['id'])[0]['id'],entry['id'])
        foreign=self.client.post('/v1/conversations',headers={'Authorization':'Bearer foreign'},json={'items':[{'type':'item_reference','id':entry['id']}]})
        self.assertEqual(foreign.status_code,404,foreign.text)
        self.assertEqual(self.client.get('/v1/conversations/'+created['id'],headers={'Authorization':'Bearer foreign'}).status_code,404)

    def test_image_file_snapshot_survives_upload_deletion_and_include_controls(self):
        # The compact fixture is embedded to keep this regression self-contained.
        data=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')
        upload=self.client.post('/v1/files',data={'purpose':'user_data'},files={'file':('pixel.png',data,'image/png')})
        self.assertEqual(upload.status_code,200,upload.text);file_id=upload.json()['id']
        conversation=self.create(items=[{'role':'user','content':[{'type':'input_image','file_id':file_id}]}])
        self.assertEqual(self.client.delete('/v1/files/'+file_id).status_code,200)
        public=self.items(conversation['id'])[0]
        self.assertNotIn('image_url',public['content'][0])
        included=self.items(conversation['id'],**{'include[]':'message.input_image.image_url'})[0]
        self.assertEqual(base64.b64decode(included['content'][0]['image_url'].split(',',1)[1]),data)
        result=self.post(conversation=conversation['id'],input='Inspect the original image')
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'],data)
        self.assertEqual(self.client.get('/v1/conversations/'+conversation['id']+'/items',params={'include[]':'unknown'}).status_code,400)

    def test_actual_app_reopen_keeps_conversation_and_its_response_history(self):
        conversation=self.create(items=[{'role':'user','content':'durable facts'}])
        self.assertEqual(self.post(conversation=conversation['id']).status_code,200)
        original=self.items(conversation['id'])
        with TestClient(create_app(settings=self.settings,provider=Provider()),headers={'Authorization':'Bearer local'}) as other:
            reread=other.get('/v1/conversations/'+conversation['id']+'/items',params={'order':'asc'})
            self.assertEqual(reread.status_code,200,reread.text);self.assertEqual(reread.json()['data'],original)

    def test_concurrent_mutation_returns_conflict_without_partial_foreground_commit(self):
        for stream in (False,True):
            with self.subTest(stream=stream):
                conversation=self.create(items=[{'role':'user','content':'initial'}])
                started,released=threading.Event(),threading.Event()
                original=self.provider.complete
                def delayed(*args,**kwargs):
                    started.set()
                    assert released.wait(10),'Test generation was not released'
                    return original(*args,**kwargs)
                self.provider.complete=delayed
                try:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future=pool.submit(self.post,conversation=conversation['id'],stream=stream,input='pending request')
                        self.assertTrue(started.wait(10))
                        mutation=self.client.post('/v1/conversations/'+conversation['id']+'/items',json={'items':[{'role':'user','content':'interleaved'}]})
                        self.assertEqual(mutation.status_code,200,mutation.text)
                        released.set();result=future.result(timeout=10)
                    self.assertEqual(result.status_code,200 if stream else 409,result.text)
                    self.assertIn('conversation_conflict',result.text)
                    self.assertNotIn('response.completed',result.text)
                    items=self.items(conversation['id'])
                    self.assertEqual([x['content'][0]['text'] for x in items],['initial','interleaved'])
                finally:
                    released.set();self.provider.complete=original

    def test_background_conflict_and_cancellation_never_append_uncompleted_history(self):
        for action in ('conflict','cancel','delete_response','delete_conversation'):
            with self.subTest(action=action):
                conversation=self.create(items=[{'role':'user','content':'initial'}])
                started,released=threading.Event(),threading.Event()
                original=self.provider.complete
                def delayed(*args,**kwargs):
                    started.set()
                    assert released.wait(10),'Test generation was not released'
                    return original(*args,**kwargs)
                self.provider.complete=delayed
                try:
                    pending=self.post(conversation=conversation['id'],background=True,input='not committed')
                    self.assertEqual(pending.status_code,200,pending.text)
                    response_id=pending.json()['id'];self.assertTrue(started.wait(10))
                    if action=='conflict':
                        mutation=self.client.post('/v1/conversations/'+conversation['id']+'/items',json={'items':[{'role':'user','content':'interleaved'}]})
                        self.assertEqual(mutation.status_code,200,mutation.text)
                    elif action=='cancel':
                        cancelled=self.client.post('/v1/responses/'+response_id+'/cancel');self.assertEqual(cancelled.status_code,200,cancelled.text)
                    elif action=='delete_response':
                        self.assertEqual(self.client.delete('/v1/responses/'+response_id).status_code,200)
                    else:self.assertEqual(self.client.delete('/v1/conversations/'+conversation['id']).status_code,200)
                    released.set()
                    deadline=time.monotonic()+10
                    while time.monotonic()<deadline:
                        result=self.client.get('/v1/responses/'+response_id)
                        if result.status_code==404 or result.json()['status'] not in ('queued','in_progress'):break
                        time.sleep(.01)
                    if action=='delete_response':self.assertEqual(result.status_code,404)
                    else:self.assertEqual(result.json()['status'],'cancelled' if action=='cancel' else 'failed',result.text)
                    if action!='delete_conversation':
                        expected=['initial','interleaved'] if action=='conflict' else ['initial']
                        self.assertEqual([x['content'][0]['text'] for x in self.items(conversation['id'])],expected)
                    else:self.assertEqual(self.client.get('/v1/conversations/'+conversation['id']).status_code,404)
                    self.assertEqual(self.app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_conversations').fetchone()[0]),0)
                finally:
                    released.set();self.provider.complete=original

    def test_duplicate_ids_fail_before_media_and_new_inference(self):
        conversation=self.create(items=[{'role':'user','content':'initial'}]);original=self.items(conversation['id'])[0]
        with patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as fetch:
            duplicate=[{'type':'item_reference','id':original['id']},{'role':'user','content':[{'type':'input_image','image_url':'https://example.com/never.png'}]}]
            response=self.post(conversation=conversation['id'],input=duplicate)
            self.assertEqual(response.status_code,400,response.text)
            appended=self.client.post('/v1/conversations/'+conversation['id']+'/items',json={'items':duplicate})
            self.assertEqual(appended.status_code,400,appended.text)
            fetch.assert_not_called()
        self.assertEqual(self.provider.calls,[])

    def test_caller_owned_async_pending_results_can_be_added_in_later_turn(self):
        conversation=self.create()
        self.provider.answers=[json.dumps({'operation':'op_1','parameters':{'value':42},'answer':'Independent work.'})]
        tools=[{'type':'function','name':'record','async':True,'parameters':{'type':'object'}}]
        pending=self.post(conversation=conversation['id'],tools=tools,tool_choice='required')
        self.assertEqual(pending.status_code,200,pending.text)
        call=pending.json()['output'][0]
        self.provider.answers=['Independent next turn.']
        self.assertEqual(self.post(conversation=conversation['id']).status_code,200)
        final=self.post(conversation=conversation['id'],input=[{'type':'function_call_output','call_id':call['call_id'],'output':'actual 42'}])
        self.assertEqual(final.status_code,200,final.text)
        self.assertEqual(sum(x['type']=='function_call_output' for x in self.items(conversation['id'])),1)

    def test_snapshot_storage_failure_never_commits_items_or_false_completion(self):
        conversation=self.create(items=[{'role':'user','content':'initial'}]);before=self.items(conversation['id'])
        from kingogpt.response_store import ResponseStoreError
        for stream in (False,True):
            with patch.object(self.app.state.response_store,'_put',side_effect=ResponseStoreError('storage unavailable')):
                result=self.post(conversation=conversation['id'],stream=stream)
                self.assertEqual(result.status_code,200 if stream else 503,result.text)
                self.assertNotIn('response.completed',result.text)
            self.assertEqual(self.items(conversation['id']),before)

    def test_deleting_a_call_cannot_make_its_remaining_output_valid_inference_context(self):
        conversation=self.create(items=[{'type':'function_call','call_id':'call_old','name':'lookup','arguments':'{}'},
            {'type':'function_call_output','call_id':'call_old','output':'actual result'}])
        call=self.items(conversation['id'])[0]
        self.assertEqual(self.client.delete('/v1/conversations/'+conversation['id']+'/items/'+call['id']).status_code,200)
        result=self.post(conversation=conversation['id'])
        self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(self.provider.calls,[])

    def test_official_optional_reference_type_and_null_type_preserve_existing_items(self):
        original=self.create(items=[{'role':'user','content':'referenced fact'}]);entry=self.items(original['id'])[0]
        for reference in ({'id':entry['id']},{'type':None,'id':entry['id']}):
            other=self.create(items=[reference])
            self.assertEqual(self.items(other['id'])[0],entry)
            result=self.post(input=[reference],store=False)
            self.assertEqual(result.status_code,200,result.text)

    def test_invalid_unicode_ids_and_unknown_item_types_return_errors_before_inference(self):
        for body in ({'conversation':'\ud800'},{'input':[{'id':'\ud800'}]},{'input':[{'type':'\ud800'}]}):
            payload={'model':'kingogpt','input':'valid',**body}
            result=self.client.post('/v1/responses',content=json.dumps(payload),headers={'Content-Type':'application/json'})
            self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(self.provider.calls,[])


if __name__=='__main__':unittest.main()
