"""SDK JSON persistence preserves checkpoint semantics without relaxing real data."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.compaction import CompactionCodec,CompactionContext,CompactionError,compact_window
from kingogpt.openai_server import ServerSettings,create_app
from test_compaction import message,call
from test_compaction_api import Provider,PNG

def sdk_nulls(window):
    result=deepcopy(window)
    for item in result:
        if item.get('type')!='message':continue
        item.setdefault('phase',None)
        for part in item.get('content',[]):
            part.setdefault('annotations',None);part.setdefault('logprobs',None)
            if part.get('type') in {'input_image','input_file'}:part.setdefault('text',None)
    return result

class SerializationStateTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.codec=CompactionCodec(self.root/'key')
        self.context=CompactionContext(self.codec,'owner','kingogpt')
    def window(self,source=None):
        source=source or [message('user','1| literal\n','u1'),call(),message('user','next','u2')]
        return compact_window(source,source,'Summary.',self.context)
    def legacy(self,window):
        value=deepcopy(window);state=self.codec.decode(value[-1]['encrypted_content'],owner='owner',model='kingogpt')
        state.pop('public_projection_digest',None)
        value[-1]['encrypted_content']=self.codec.encode(state)
        return value
    def test_new_checkpoint_accepts_sdk_nulls_without_changing_data_or_input(self):
        window=self.window();saved=sdk_nulls(window);before=deepcopy(saved)
        self.assertEqual(self.context.expand(saved),self.context.expand(window))
        self.assertEqual(saved,before)
    def test_legacy_exact_and_default_sdk_dump_are_both_accepted(self):
        window=self.legacy(self.window())
        self.assertEqual(self.context.expand(sdk_nulls(window)),self.context.expand(window))
    def test_original_explicit_nulls_and_sdk_added_nulls_can_mix_in_new_tokens(self):
        source=[{**message('user','original null','u1'),'phase':None},message('user','no phase','u2')]
        window=self.window(source)
        replay=self.context.expand(sdk_nulls(window))
        self.assertEqual([i['content'][0]['text'] for i in replay if i.get('role')=='user'],['original null','no phase'])
    def test_legacy_exact_explicit_null_metadata_stays_valid(self):
        source=[{**message('user','explicit null','u1'),'phase':None}]
        window=self.legacy(self.window(source));expanded=self.context.expand(window)
        self.assertIn('phase',expanded[0]);self.assertIsNone(expanded[0]['phase'])
    def test_original_data_nulls_and_json_text_remain_exact(self):
        source=message('user','{"keep": null}\n','u1')
        source['content'][0]['metadata']={'keep':None}
        window=self.window([source]);expanded=self.context.expand(sdk_nulls(window))
        self.assertEqual(expanded[0],source)
    def test_legacy_mixed_nulls_require_canonical_upgrade_without_guessing(self):
        source=[{**message('user','original null','u1'),'phase':None},call()]
        old=self.legacy(self.window(source))
        with self.assertRaises(CompactionError):self.context.expand(sdk_nulls(old))
        upgraded=compact_window(self.context.expand(old),old,'Upgraded summary.',self.context)
        expanded=self.context.expand(sdk_nulls(upgraded))
        self.assertEqual(expanded[0]['content'],source[0]['content'])
        self.assertEqual(expanded[1],source[1])
    def test_media_null_metadata_never_allows_attachment_identity_changes(self):
        source=message('user','inspect','u1')
        source['content'].append({'type':'input_image','image_url':'data:image/png;base64,original'})
        window=self.window([source]);saved=sdk_nulls(window)
        self.assertEqual(self.context.expand(saved)[0],source)
        for update in [{'image_url':'data:image/png;base64,changed'},{'file_id':None}]:
            changed=deepcopy(saved);changed[0]['content'][1].update(update)
            with self.subTest(update=update),self.assertRaises(CompactionError):self.context.expand(changed)
    def test_nulls_in_real_or_unknown_fields_are_never_erased(self):
        window=sdk_nulls(self.window())
        mutations=[lambda v:v[0].update(role=None),lambda v:v[0].update(unknown=None),
                   lambda v:v[0]['content'][0].update(text=None),
                   lambda v:v[0]['content'][0].update(metadata={'keep':None}),
                   lambda v:v[0].update(phase='final_answer'),
                   lambda v:v[0]['content'][0].update(annotations=[]),
                   lambda v:v[0]['content'][0].update(logprobs=[])]
        for mutate in mutations:
            value=deepcopy(window);mutate(value)
            with self.subTest(value=value),self.assertRaises(CompactionError):self.context.expand(value)
    def test_text_role_id_order_and_attachment_changes_still_fail(self):
        window=sdk_nulls(self.window())
        mutations=[lambda v:v[0]['content'][0].update(text='changed'),lambda v:v[0].update(role='system'),
                   lambda v:v[0].update(id='different'),lambda v:v.reverse(),lambda v:v.pop(0),
                   lambda v:v[0]['content'].append({'type':'input_image','image_url':'https://example.com/new.png'})]
        for mutate in mutations:
            value=deepcopy(window);mutate(value)
            with self.subTest(value=value),self.assertRaises(CompactionError):self.context.expand(value)
    def test_projection_metadata_is_validated_and_does_not_bypass_owner_or_model(self):
        window=self.window();state=self.codec.decode(window[-1]['encrypted_content'],owner='owner',model='kingogpt')
        for digest in [None,1,'bad']:
            value=deepcopy(window);bad={**state,'public_projection_digest':digest}
            value[-1]['encrypted_content']=self.codec.encode(bad)
            with self.subTest(digest=digest),self.assertRaises(CompactionError):self.context.expand(value)
        for owner,model in [('foreign','kingogpt'),('owner','different')]:
            with self.assertRaises(CompactionError):CompactionContext(self.codec,owner,model).expand(sdk_nulls(window))

class SerializationHTTPTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()));self.provider=Provider()
        self.settings=ServerSettings(response_store_path=self.root/'store.sqlite3',upstream_mode='playground_vision',antislop_mode='off',tool_attempts=1)
        self.http=self.enterContext(TestClient(create_app(settings=self.settings,provider=self.provider)))
        self.sdk=OpenAI(base_url='http://testserver/v1',api_key='owner',http_client=self.http,max_retries=0);self.addCleanup(self.sdk.close)
    def test_actual_default_sdk_json_dump_replays_without_caller_cleanup(self):
        compacted=self.sdk.responses.compact(model='kingogpt',input=[{'role':'user','content':'Remember violet.'},{'role':'assistant','content':'Violet observed.'}])
        saved=json.loads(compacted.model_dump_json())
        self.assertIn('phase',saved['output'][0]);self.assertIsNone(saved['output'][0]['phase'])
        self.provider.answers=['Violet.']
        result=self.sdk.responses.create(model='kingogpt',input=[*saved['output'],{'role':'user','content':'Recall.'}],store=False)
        self.assertEqual(result.output_text,'Violet.')
    def test_restart_stored_continuation_and_recompaction_keep_default_dump_usable(self):
        compacted=self.sdk.responses.compact(model='kingogpt',input=[{'role':'user','content':'Remember violet.'}])
        saved=json.loads(compacted.model_dump_json())['output']
        with TestClient(create_app(settings=self.settings,provider=self.provider)) as http:
            sdk=OpenAI(base_url='http://testserver/v1',api_key='owner',http_client=http,max_retries=0)
            self.provider.answers=['One.','Two.']
            first=sdk.responses.create(model='kingogpt',input=[*saved,{'role':'user','content':'Continue.'}])
            second=sdk.responses.create(model='kingogpt',previous_response_id=first.id,input='Again.')
            repeated=sdk.responses.compact(model='kingogpt',previous_response_id=second.id)
            self.provider.answers=['Three.']
            final=sdk.responses.create(model='kingogpt',input=[*json.loads(repeated.model_dump_json())['output'],{'role':'user','content':'Continue.'}])
            self.assertEqual(final.output_text,'Three.')
            public=sdk.responses.input_items.list(final.id).model_dump()['data']
            self.assertTrue(any(i['type']=='compaction' for i in public));sdk.close()
    def test_default_sdk_media_dump_works_after_upload_deletion(self):
        uploaded=self.sdk.files.create(purpose='user_data',file=('fixture.png',PNG,'image/png'))
        compacted=self.sdk.responses.compact(model='kingogpt',input=[{'role':'user','content':[
            {'type':'input_text','text':'Inspect.'},{'type':'input_image','file_id':uploaded.id}]}])
        saved=json.loads(compacted.model_dump_json())['output'];self.assertTrue(self.sdk.files.delete(uploaded.id).deleted)
        self.provider.answers=['Retained.']
        result=self.sdk.responses.create(model='kingogpt',input=[*saved,{'role':'user','content':'Inspect again.'}],store=False)
        self.assertEqual(result.output_text,'Retained.');self.assertEqual(self.provider.calls[-1]['images'][0]['data'],PNG)
    def test_default_dump_stream_accepts_real_delayed_result_and_rejects_duplicate(self):
        compacted=self.sdk.responses.compact(model='kingogpt',input=[{'role':'user','content':'Launch.'},
            {'type':'function_call','call_id':'original','name':'lookup','arguments':'{}','async':True}])
        saved=json.loads(compacted.model_dump_json())['output'];self.provider.answers=['Independent.']
        first=self.sdk.responses.create(model='kingogpt',input=[*saved,{'role':'user','content':'Wait.'}])
        output={'type':'function_call_output','call_id':'original','output':'actual value'};self.provider.answers=['Actual.']
        events=list(self.sdk.responses.create(model='kingogpt',previous_response_id=first.id,input=[output],stream=True))
        final=next(e.response for e in events if e.type=='response.completed');self.assertEqual(final.output_text,'Actual.')
        before=len(self.provider.calls)
        rejected=self.http.post('/v1/responses',headers={'Authorization':'Bearer owner'},json={'model':'kingogpt','previous_response_id':final.id,'input':[output]})
        self.assertEqual(rejected.status_code,400);self.assertEqual(len(self.provider.calls),before)
    def test_default_dump_does_not_allow_modified_text_before_inference(self):
        compacted=self.sdk.responses.compact(model='kingogpt',input='Remember violet.')
        saved=json.loads(compacted.model_dump_json())['output'];saved[0]['content'][0]['text']='modified'
        before=len(self.provider.calls)
        response=self.http.post('/v1/responses',headers={'Authorization':'Bearer owner'},json={'model':'kingogpt','input':saved})
        self.assertEqual(response.status_code,400);self.assertEqual(len(self.provider.calls),before)
    def test_deep_json_mutation_is_rejected_without_an_unhandled_recursion_failure(self):
        compacted=self.sdk.responses.compact(model='kingogpt',input='Remember violet.')
        saved=json.loads(compacted.model_dump_json())['output'];value=None
        for _ in range(500):value={'nested':value}
        saved[0]['content'][0]['unexpected']=value;before=len(self.provider.calls)
        response=self.http.post('/v1/responses',headers={'Authorization':'Bearer owner'},json={'model':'kingogpt','input':saved})
        self.assertEqual(response.status_code,400);self.assertEqual(len(self.provider.calls),before)
