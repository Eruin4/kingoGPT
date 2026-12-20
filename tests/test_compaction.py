"""Authenticated opaque checkpoint state and exact pending-operation identity."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from kingogpt.compaction import COMPACTED_RESULT_TEXT, CompactionCodec, CompactionContext, CompactionError, compact_window, protocol_state


def message(role, text, identifier):
    return {'type': 'message', 'id': identifier, 'role': role, 'status': 'completed',
            'content': [{'type': 'output_text' if role == 'assistant' else 'input_text', 'text': text}]}


def call(identifier='pending', kind='function_call', asynchronous=True):
    return {'type': kind, 'call_id': identifier, 'id': 'item-' + identifier, 'name': 'lookup',
            'async': asynchronous, 'input' if kind == 'custom_tool_call' else 'arguments':
                ' \traw\n' if kind == 'custom_tool_call' else '{"key":"sample"}', 'status': 'completed'}


class CompactionStateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'private.key'
        self.codec = CompactionCodec(self.path)
        self.context = CompactionContext(self.codec, 'owner', 'kingogpt')

    def window(self, items=None):
        source = items or [message('user', 'old request\n', 'u1'), call(),
                           message('assistant', 'historical body\n', 'a1'),
                           message('user', 'new request\n', 'u2')]
        return compact_window(source, source, 'Retain actual observations and pending work.', self.context)

    def test_exact_controls_and_pending_call_survive_new_codec_instance(self):
        window = self.window()
        self.assertEqual([i['type'] for i in window], ['message', 'message', 'compaction'])
        self.assertNotIn('historical body', window[-1]['encrypted_content'])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        bound = CompactionContext(CompactionCodec(self.path), 'owner', 'kingogpt')
        expanded = bound.expand(window)
        self.assertEqual(expanded[:3], [message('user', 'old request\n', 'u1'), call(), message('user', 'new request\n', 'u2')])
        self.assertIn('Retain actual observations', expanded[-1]['content'][0]['text'])

    def test_foreign_owner_model_and_tampering_fail_without_plaintext_errors(self):
        window = self.window()
        for owner, model in [('foreign', 'kingogpt'), ('owner', 'other-model')]:
            with self.assertRaises(CompactionError) as error:
                CompactionContext(self.codec, owner, model).expand(window)
            self.assertNotIn(window[-1]['encrypted_content'], str(error.exception))
        altered = deepcopy(window)
        token = altered[-1]['encrypted_content']
        altered[-1]['encrypted_content'] = token[:30] + ('A' if token[30] != 'A' else 'B') + token[31:]
        with self.assertRaises(CompactionError):
            self.context.expand(altered)

    def test_missing_modified_reordered_or_duplicated_window_is_rejected(self):
        window = self.window()
        for source in [window[1:], [window[1], window[0], window[2]], window + [window[-1]]]:
            with self.subTest(source=source), self.assertRaises(CompactionError):
                self.context.expand(source)
        changed = deepcopy(window)
        changed[0]['content'][0]['text'] = 'changed'
        with self.assertRaises(CompactionError):
            self.context.expand(changed)

    def test_duplicate_message_ids_do_not_replace_distinct_messages(self):
        source = [message('user', 'first', 'same'), call(), message('user', 'second', 'same')]
        expanded = self.context.expand(self.window(source))
        self.assertEqual([i['content'][0]['text'] for i in expanded if i.get('role') == 'user'], ['first', 'second'])

    def test_consumed_call_ledger_survives_repeat_compaction(self):
        source = [message('user', 'task', 'u1'), call('done'),
                  {'type': 'function_call_output', 'call_id': 'done', 'output': 'actual result'}]
        first = self.window(source)
        self.assertNotIn('done', json.dumps(self.context.expand(first)))
        public = first + [message('user', 'next', 'u2'), call('new')]
        second = compact_window(self.context.expand(public), public, 'Summary two.', self.context)
        seen, pending = protocol_state(second, self.context)
        self.assertEqual(seen, {'done': 'function_call', 'new': 'function_call'})
        self.assertEqual(pending, {'new': 'function_call'})
        with self.assertRaises(CompactionError):
            protocol_state(second + [{'type': 'function_call_output', 'call_id': 'done', 'output': 'duplicate'}], self.context)
        with self.assertRaises(CompactionError):
            protocol_state(second + [call('done')], self.context)

    def test_legacy_compacted_result_marker_is_recognized_on_signed_replay(self):
        operation = call('report')
        result = {'type': 'function_call_output', 'call_id': 'report', 'output': COMPACTED_RESULT_TEXT}
        source = [message('user', 'request', 'u1'), operation, result]
        current = compact_window(source, source, 'Summary.', self.context, inline=True, retain_after=0)
        self.assertEqual(next(item for item in self.context.expand(current) if item['type'] == result['type']), result)
        legacy_state = deepcopy(self.context.state(current[0]))
        legacy_state.pop('tracks_result_provenance')
        legacy = [{**current[0], 'encrypted_content': self.codec.encode(legacy_state)}]
        expanded = next(item for item in self.context.expand(legacy) if item['type'] == result['type'])
        self.assertTrue(expanded['_compacted_result'])

    def test_custom_namespace_raw_input_and_refusal_are_retained(self):
        operation = {**call(kind='custom_tool_call'), 'namespace': 'caller'}
        refusal = {'type': 'message', 'role': 'assistant', 'id': 'r1', 'status': 'completed',
                   'content': [{'type': 'refusal', 'refusal': 'historical refusal\n'}]}
        source = [message('user', 'request', 'u1'), operation, refusal]
        expanded = self.context.expand(self.window(source))
        self.assertEqual(expanded[1:3], [operation, refusal])

    def test_optional_item_id_and_new_tail_items_follow_canonical_window(self):
        window = self.window()
        del window[-1]['id']
        canonical = self.context.normalize(window[-1])
        self.assertTrue(canonical['id'].startswith('cmp_'))
        new = message('user', 'future turn', 'u3')
        self.assertEqual(self.context.expand(window + [new])[-1], new)

    def test_bad_tokens_do_not_create_a_key_and_missing_keys_fail(self):
        with self.assertRaises(CompactionError):
            self.codec.decode('kgc1.not-a-token', owner='owner', model='kingogpt')
        self.assertFalse(self.path.exists())
        window = self.window()
        foreign = CompactionContext(CompactionCodec(self.root / 'missing.key'), 'owner', 'kingogpt')
        with self.assertRaises(CompactionError):
            foreign.expand(window)
        self.assertFalse((self.root / 'missing.key').exists())

    def test_multiple_workers_publish_one_complete_private_key(self):
        def issue(index):
            bound = CompactionContext(CompactionCodec(self.path), 'owner', 'kingogpt')
            source = [message('user', str(index), 'u1')]
            return compact_window(source, source, 'summary', bound)
        with ThreadPoolExecutor(max_workers=8) as workers:
            windows = list(workers.map(issue, range(16)))
        reader = CompactionContext(CompactionCodec(self.path), 'owner', 'kingogpt')
        self.assertEqual([reader.expand(w)[0]['content'][0]['text'] for w in windows], [str(i) for i in range(16)])

    def test_key_errors_and_oversized_tokens_have_safe_errors(self):
        self.window()
        self.path.chmod(0o644)
        codec = CompactionCodec(self.path)
        with self.assertRaises(CompactionError) as error:
            codec.encode({'data': 'private'})
        self.assertEqual(error.exception.status, 503)
        self.assertNotIn(str(self.path), str(error.exception))
        with self.assertRaises(CompactionError):
            self.codec.decode('kgc1.' + 'x' * (2 * 1024 * 1024), owner='owner', model='kingogpt')
