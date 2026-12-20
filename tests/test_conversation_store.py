"""Conversation mutations and response commits share one durable transaction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kingogpt.conversations import ConversationStore,ConversationError,ConversationConflict,ConversationNotFound
from kingogpt.response_store import ResponseStore,ResponseNotFound
from kingogpt.background import BackgroundStore


def item(identity,text='facts'):
    return {'id':identity,'type':'message','role':'user','status':'completed','content':[{'type':'input_text','text':text}]}


def response(identity='resp_test',store=True,conversation=None):
    return {'id':identity,'status':'completed','background':False,'store':store,'created_at':123,
            'output':[{**item('msg_'+identity,'answer'),'role':'assistant','content':[{'type':'output_text','text':'answer','annotations':[]}]}],
            **({'conversation':{'id':conversation}} if conversation else {})}


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store=ResponseStore(self.root/'state.sqlite3');self.addCleanup(self.store.close)
        self.conversations=ConversationStore(self.store)
        self.owner='owner_a'
        self.conv=self.conversations.create(self.owner,{'topic':'test'},[item('msg_1')])

    def context(self):
        snapshot=self.conversations.snapshot(self.owner,self.conv['id'])
        return {'id':self.conv['id'],'revision':snapshot['revision'],'base_count':len(snapshot['items'])},snapshot['items']

    def test_persistence_metadata_updates_and_context_revision(self):
        before=self.conversations.snapshot(self.owner,self.conv['id'])
        self.conversations.update(self.owner,self.conv['id'],{'topic':'','next':'value'})
        self.assertEqual(self.conversations.get(self.owner,self.conv['id'])['metadata'],{'next':'value'})
        self.assertEqual(self.conversations.snapshot(self.owner,self.conv['id'])['revision'],before['revision'])
        another=ResponseStore(self.store.path);self.addCleanup(another.close)
        self.assertEqual(ConversationStore(another).snapshot(self.owner,self.conv['id'])['items'],before['items'])
        self.conversations.update(self.owner,self.conv['id'],None)
        self.assertEqual(self.conversations.get(self.owner,self.conv['id'])['metadata'],{})

    def test_atomic_batch_failure_does_not_add_partial_items(self):
        ctx,old=self.context()
        with self.assertRaises(ConversationError):
            self.conversations.append(self.owner,ctx['id'],ctx['revision'],[item('msg_new'),item('msg_1','different')])
        snapshot=self.conversations.snapshot(self.owner,ctx['id'])
        self.assertEqual(snapshot['items'],old);self.assertEqual(snapshot['revision'],ctx['revision'])
        self.assertEqual(self.store._run(lambda db:db.execute("SELECT count(*) FROM conversation_items WHERE id='msg_new'").fetchone()[0]),0)

    def test_foreign_owner_cannot_retrieve_mutate_or_reference(self):
        for operation in (lambda:self.conversations.get('other',self.conv['id']),
                          lambda:self.conversations.snapshot('other',self.conv['id']),
                          lambda:self.conversations.delete('other',self.conv['id']),
                          lambda:self.conversations.get_item('other',self.conv['id'],'msg_1')):
            with self.assertRaises(ConversationNotFound):operation()
        with self.assertRaises(ConversationError):self.conversations.resolve('other',[{'type':'item_reference','id':'msg_1'}])

    def test_deleting_conversation_retains_referenceable_items(self):
        identity=self.conv['id'];result=self.conversations.delete(self.owner,identity)
        self.assertEqual(result,{'id':identity,'object':'conversation.deleted','deleted':True})
        with self.assertRaises(ConversationNotFound):self.conversations.get(self.owner,identity)
        resolved=self.conversations.resolve(self.owner,[{'type':'item_reference','id':'msg_1'}])
        self.assertEqual(resolved,[item('msg_1')])
        new=self.conversations.create(self.owner,{},resolved)
        self.conversations.delete_item(self.owner,new['id'],'msg_1')
        with self.assertRaises(ConversationError):self.conversations.resolve(self.owner,[{'type':'item_reference','id':'msg_1'}])

    def test_item_deletion_keeps_other_memberships_and_snapshots(self):
        other=self.conversations.create(self.owner,{},[item('msg_1')])
        self.conversations.delete_item(self.owner,self.conv['id'],'msg_1')
        self.assertEqual(self.conversations.get_item(self.owner,other['id'],'msg_1'),item('msg_1'))
        self.assertEqual(self.conversations.snapshot(self.owner,self.conv['id'])['items'],[])

    def test_response_commit_updates_items_and_storage_atomically(self):
        ctx,old=self.context();payload=response(conversation=ctx['id']);new=item('msg_new')
        self.conversations.commit(self.owner,ctx,payload,old+[new])
        saved=self.store.get(self.owner,payload['id'])
        self.assertEqual(saved['input_items'],old+[new])
        self.assertEqual(self.conversations.snapshot(self.owner,ctx['id'])['items'],old+[new]+payload['output'])
        self.store.delete(self.owner,payload['id'])
        self.assertEqual(len(self.conversations.snapshot(self.owner,ctx['id'])['items']),3)

    def test_store_false_still_updates_conversation(self):
        ctx,old=self.context();payload=response(store=False,conversation=ctx['id'])
        self.conversations.commit(self.owner,ctx,payload,old)
        with self.assertRaises(ResponseNotFound):self.store.get(self.owner,payload['id'])
        self.assertEqual(self.conversations.snapshot(self.owner,ctx['id'])['items'],old+payload['output'])

    def test_context_conflict_and_deleted_parent_never_store_a_response(self):
        ctx,old=self.context()
        self.conversations.append(self.owner,ctx['id'],ctx['revision'],[item('msg_interleaved')])
        with self.assertRaises(ConversationConflict):self.conversations.commit(self.owner,ctx,response(),old)
        with self.assertRaises(ResponseNotFound):self.store.get(self.owner,'resp_test')
        ctx,old=self.context();self.conversations.delete(self.owner,ctx['id'])
        with self.assertRaises(ConversationNotFound):self.conversations.commit(self.owner,ctx,response(),old)

    def test_two_independent_instances_cannot_both_commit_a_stale_context(self):
        ctx,old=self.context();other=ResponseStore(self.store.path);self.addCleanup(other.close)
        scopes=[self.conversations,ConversationStore(other)]
        def commit(index):
            try:scopes[index].commit(self.owner,ctx,response('resp_'+str(index)),old)
            except ConversationConflict:return 'conflict'
            return 'completed'
        with ThreadPoolExecutor(max_workers=2) as pool:outcomes=list(pool.map(commit,[0,1]))
        self.assertCountEqual(outcomes,['completed','conflict'])
        self.assertEqual(len(self.conversations.snapshot(self.owner,ctx['id'])['items']),2)

    def test_bounded_items_and_bad_unicode_roll_back(self):
        ctx,old=self.context()
        for values in ([item('large','many characters')],[item('bad','\ud800')]):
            with patch('kingogpt.conversations.MAX_ITEM_BYTES',5):
                with self.assertRaises(ConversationError):self.conversations.append(self.owner,ctx['id'],ctx['revision'],values)
            self.assertEqual(self.conversations.snapshot(self.owner,ctx['id'])['items'],old)

    def test_stored_response_output_can_be_referenced_until_its_own_deletion(self):
        payload=response();self.store.put(self.owner,payload,[])
        ref=[{'type':'item_reference','id':payload['output'][0]['id']}]
        self.assertEqual(self.conversations.resolve(self.owner,ref),payload['output'])
        self.store.delete(self.owner,payload['id'])
        with self.assertRaises(ConversationError):self.conversations.resolve(self.owner,ref)

    def test_background_completion_commits_context_and_terminal_event_together(self):
        ctx,old=self.context();background=BackgroundStore(self.store)
        pending={**response(conversation=ctx['id']),'background':True,'status':'queued','output':[]}
        background.create(self.owner,pending,old,'instance',streamed=True,conversation_context=ctx)
        final={**response(conversation=ctx['id']),'background':True}
        completed=background.finish(self.owner,pending['id'],'completed',completed=final)
        self.assertEqual(completed['status'],'completed')
        self.assertEqual(self.conversations.snapshot(self.owner,ctx['id'])['items'],old+final['output'])
        self.assertEqual(background.events(self.owner,pending['id'],-1)[0][-1]['type'],'response.completed')
        self.assertEqual(self.store._run(lambda db:db.execute('SELECT count(*) FROM response_conversations').fetchone()[0]),0)

    def test_background_conflict_fails_without_context_or_false_completed_event(self):
        ctx,old=self.context();background=BackgroundStore(self.store)
        pending={**response(conversation=ctx['id']),'background':True,'status':'queued','output':[]}
        background.create(self.owner,pending,old,'instance',streamed=True,conversation_context=ctx)
        self.conversations.append(self.owner,ctx['id'],ctx['revision'],[item('interleaved')])
        result=background.finish(self.owner,pending['id'],'completed',completed={**response(conversation=ctx['id']),'background':True})
        self.assertEqual(result['status'],'failed');self.assertIn('changed',result['error']['message'])
        self.assertEqual([x['id'] for x in self.conversations.snapshot(self.owner,ctx['id'])['items']],['msg_1','interleaved'])
        kinds=[x['type'] for x in background.events(self.owner,pending['id'],-1)[0]]
        self.assertIn('response.failed',kinds);self.assertNotIn('response.completed',kinds)

    def test_cancelled_background_leaves_no_context_update_or_binding(self):
        ctx,old=self.context();background=BackgroundStore(self.store)
        pending={**response(conversation=ctx['id']),'background':True,'status':'queued','output':[]}
        background.create(self.owner,pending,old,'instance',streamed=True,conversation_context=ctx)
        background.finish(self.owner,pending['id'],'cancelled')
        self.assertEqual(self.conversations.snapshot(self.owner,ctx['id'])['items'],old)
        self.assertEqual(self.store._run(lambda db:db.execute('SELECT count(*) FROM response_conversations').fetchone()[0]),0)


if __name__=='__main__':unittest.main()
