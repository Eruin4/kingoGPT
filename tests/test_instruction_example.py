"""The instruction example resumes a private session only after a completed turn."""

from contextlib import redirect_stderr, redirect_stdout
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from kingogpt import session_cli as instructions
from test_media import URL as PNG_DATA


class InstructionExampleTests(unittest.TestCase):
    def test_history_import_replays_text_and_inline_attachments_in_a_new_session(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, archive, rules = (root / name for name in ('session.json', 'archive.jsonl', 'rules.json'))
        user = {'id': 'old_user', 'role': 'user', 'content': [{'type': 'input_text', 'text': '  서울 📚\r\n\tRecord.\n'}]}
        user['content'].append({'type': 'input_file', 'filename': 'note.txt',
                                'file_data': 'data:text/plain;base64,bm90ZQo='})
        assistant = {'id': 'old_answer', 'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': 'Recorded.  '}, {'type': 'refusal', 'refusal': 'Declined the prior request.'},
        ]}
        rules.write_text('{"format":"Use the current task rules."}', encoding='utf-8')
        requests = []

        def respond(request):
            self.assertEqual(request.method, 'POST')
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'id': f'resp_{len(requests)}', 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            argv = ['kingogpt-session', '--session', str(session), '--history-from', str(archive), *args]
            with patch('sys.argv', argv):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            for invalid in ({**assistant, 'role': 'developer'}, {**user, 'content': assistant['content']},
                            {**assistant, 'content': [user['content'][1]]},
                            {**user, 'content': [{'type': 'input_file', 'file_id': 'file_old'}]},
                            {**user, 'content': [{'type': 'input_image', 'image_url': 'https://example.invalid/image.png'}]}):
                archive.write_text(json.dumps(user) + '\n' + json.dumps(invalid) + '\n', encoding='utf-8')
                invoke('Reject invalid archive.', status=1)
                self.assertFalse(session.exists())
            self.assertIn('Transcript line 2', errors.getvalue())
            self.assertEqual(requests, [])

            content = '\r\n'.join(json.dumps(row, ensure_ascii=False) for row in (user, assistant)) + '\r\n'
            archive.write_bytes(content.encode('utf-8'))
            invoke('--instructions', str(rules), 'Continue the archive.', 'One more follow-up.')
            first, following = requests
            self.assertIsNone(first['previous_response_id'])
            self.assertEqual(first['input'], [
                {'role': 'developer', 'content': rules.read_text()},
                {key: value for key, value in user.items() if key != 'id'},
                {key: value for key, value in assistant.items() if key != 'id'},
                {'role': 'user', 'content': 'Continue the archive.'},
            ])
            self.assertEqual(following['previous_response_id'], 'resp_1')
            self.assertEqual(following['input'], 'One more follow-up.')
            saved = session.read_bytes()
            invoke('Refuse to import over existing state.', status=2)
            self.assertEqual(len(requests), 2)
            self.assertEqual(session.read_bytes(), saved)
            self.assertEqual(archive.read_bytes(), content.encode('utf-8'))

    def test_history_exports_original_messages_once_across_paginated_checkpoint_windows(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        base_url = 'http://testserver/v1'
        instructions.write_private_json(session, {
            'destination': instructions.session_destination(base_url, 'gpt-6.1-terra'),
            'instructions_hash': instructions.fingerprint(''),
            'response_id': 'resp_head',
            'pending': {'id': 'resp_pending', 'text': None},
        })
        saved = session.read_bytes()

        def message(id_, role, text):
            return {'id': id_, 'type': 'message', 'role': role, 'status': 'completed', 'content': [
                {'type': 'output_text' if role == 'assistant' else 'input_text', 'text': text},
            ]}

        def checkpoint(id_):
            return {'id': id_, 'type': 'compaction', 'encrypted_content': 'kgc1.opaque'}

        first = message('msg_u1', 'user', '  서울 📚\r\n\tOriginal wording.\n')
        file_part = {'type': 'input_file', 'file_data': 'eA==', 'detail': 'low'}
        first['content'].append(file_part)
        image_only = {'id': 'msg_image', 'type': 'message', 'role': 'user', 'status': 'completed', 'content': [
            {'type': 'input_image', 'image_url': {'url': PNG_DATA, 'detail': 'high'}},
        ]}
        assistant_one = message('msg_a1', 'assistant', 'Old answer.\n\n')
        assistant_two = message('msg_a2', 'assistant', 'Second answer.')
        assistant_three = message('msg_a3', 'assistant', 'Third answer.')
        current = message('msg_u4', 'user', 'Latest question.')
        records = {
            'resp_first': ('resp_unneeded', [checkpoint('cmp_one'), assistant_one]),
            'resp_second': ('resp_first', [checkpoint('cmp_two'), assistant_two]),
            'resp_between': ('resp_second', [assistant_three]),
            'resp_head': ('resp_between', [message('msg_a4', 'assistant', 'Final answer.  ')]),
        }
        snapshots = {
            'resp_first': [message('msg_dev', 'developer', 'Private instructions.'), first, image_only],
            'resp_second': [checkpoint('cmp_one'), assistant_one, message('msg_u2', 'user', 'Second question.')],
            'resp_head': [checkpoint('cmp_two'), assistant_two, message('msg_u3', 'user', 'Third question.'), assistant_three, current],
        }
        fetched = []

        def respond(request):
            self.assertEqual(request.method, 'GET')
            path = request.url.path.split('/')
            fetched.append(path[3:])
            id_ = path[3]
            if id_ not in records:
                return httpx.Response(404, json={'error': {'message': 'Response not found'}})
            if len(path) == 4:
                previous, output = records[id_]
                return httpx.Response(200, json={'id': id_, 'status': 'completed', 'previous_response_id': previous,
                                                 'output': output})
            self.assertEqual(path[4], 'input_items')
            self.assertEqual(request.url.params.get('order'), 'asc')
            data = snapshots[id_]
            cursor = request.url.params.get('after')
            if cursor:
                data = data[next(index for index, item in enumerate(data) if item['id'] == cursor) + 1:]
            page = data[:3]
            return httpx.Response(200, json={'object': 'list', 'data': page, 'has_more': len(data) > len(page),
                                             'first_id': page[0]['id'], 'last_id': page[-1]['id']})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*options, status=None):
            output = io.BytesIO()
            argv = ['kingogpt-session', '--session', str(session), '--model', 'gpt-6.1-terra', '--history', *options]
            with (io.TextIOWrapper(output, encoding='utf-8') as stdout, redirect_stdout(stdout), patch('sys.argv', argv)):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                self.assertEqual(session.read_bytes(), saved)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': base_url, 'KINGOGPT_SERVER_API_KEY': 'test-key',
        }), redirect_stderr(io.StringIO()):
            rows = [json.loads(line) for line in invoke().splitlines()]
            self.assertEqual([row['id'] for row in rows], [f'msg_{role}{index}' for index in range(1, 5) for role in ('u', 'a')])
            self.assertEqual(rows[0]['content'], first['content'][:1])
            self.assertEqual(rows[1]['content'], assistant_one['content'])
            self.assertEqual(rows[-1]['content'][0]['text'], 'Final answer.  ')
            self.assertEqual(fetched, [['resp_head'], ['resp_head', 'input_items'], ['resp_head', 'input_items'],
                                       ['resp_between'], ['resp_second'], ['resp_second', 'input_items'],
                                       ['resp_first'], ['resp_first', 'input_items']])
            archive_path = root / 'transcript.jsonl'
            archive = invoke('--include-files')
            archive_path.write_bytes(archive)
            full = [json.loads(line) for line in archive.splitlines()]
            self.assertEqual([row['id'] for row in full], ['msg_u1', 'msg_image', *[row['id'] for row in rows[1:]]])
            self.assertEqual(full[0]['content'], first['content'])
            self.assertEqual(full[1]['content'], [{'type': 'input_image', 'image_url': PNG_DATA, 'detail': 'high'}])
            self.assertEqual(instructions.load_history(archive_path),
                             [{key: value for key, value in row.items() if key != 'id'} for row in full])

            image_only['content'][0]['image_url'] = 'https://example.invalid/expired.png'
            self.assertEqual(invoke('--include-files', status=1), b'')
            del records['resp_first']
            self.assertEqual(invoke(status=1), b'')

    def test_imported_brief_is_validated_and_sent_once_as_user_context(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, source, rules = (root / name for name in ('session.json', 'brief.json', 'rules.json'))
        brief = {'objective': '서울 survey', 'facts': ['Identifier SURVEY-42', 'Literal \t and \n'],
                 'decisions': [], 'open_questions': [], 'next_steps': ['Verify the totals']}
        source.write_text(json.dumps(brief, indent=2), encoding='utf-8')
        rules.write_text('{"format":"Answer the latest user request."}', encoding='utf-8')
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'id': f'resp_{len(requests)}', 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            argv = ['kingogpt-session', '--session', str(session), *args]
            with patch('sys.argv', argv):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            invoke('--brief-from', str(source), '--instructions', str(rules), 'first task', 'follow-up')
            developer, context, task = requests[0]['input']
            self.assertEqual(developer, {'role': 'developer', 'content': rules.read_text()})
            self.assertEqual(context['role'], 'user')
            self.assertEqual(json.loads(context['content'].removeprefix(instructions.BRIEF_CONTEXT)), brief)
            self.assertEqual(task, {'role': 'user', 'content': 'first task'})
            self.assertEqual(requests[1]['input'], 'follow-up')
            self.assertEqual(requests[1]['previous_response_id'], 'resp_1')
            saved = session.read_bytes()
            for invalid in ('{"objective":"first","objective":"second"}', json.dumps({**brief, 'facts': 5})):
                source.write_text(invalid, encoding='utf-8')
                invoke('--brief-from', str(source), 'reject the brief', status=1)
                self.assertEqual(session.read_bytes(), saved)
            self.assertEqual(len(requests), 2)

    def test_brief_validates_output_and_uses_the_saved_turn_without_advancing_it(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        base_url = 'http://testserver/v1'
        old_rules = '{"format":"Always answer OLD"}'
        instructions.write_private_json(session, {
            'destination': instructions.session_destination(base_url, 'gpt-6.1-sol'),
            'instructions_hash': instructions.fingerprint(old_rules),
            'instructions_override': old_rules,
            'response_id': 'resp_head',
            'pending': {'id': 'resp_pending', 'text': None},
        })
        saved = session.read_bytes()
        brief = {'objective': '서울 survey', 'facts': ['Identifier SURVEY-42'], 'decisions': [],
                 'open_questions': [], 'next_steps': ['Verify the totals']}
        result = brief
        requests = []

        def respond(request):
            self.assertEqual(request.method, 'POST')
            self.assertEqual(request.url.path, '/v1/responses')
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'id': 'resp_brief', 'status': 'completed', 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(result, ensure_ascii=False)}]},
            ]})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            argv = ['kingogpt-session', '--session', str(session), '--model', 'gpt-6.1-sol', '--brief', *args]
            output = io.BytesIO()
            with (io.TextIOWrapper(output, encoding='utf-8') as stdout,
                  redirect_stdout(stdout), patch('sys.argv', argv)):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                self.assertEqual(session.read_bytes(), saved)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': base_url, 'KINGOGPT_SERVER_API_KEY': 'test-key',
        }), redirect_stderr(io.StringIO()):
            self.assertEqual(invoke('--last', status=2), b'')
            self.assertEqual(requests, [])
            self.assertEqual(json.loads(invoke('--reasoning-effort', 'high', '--compact-user-history')), brief)
            request, = requests
            self.assertEqual(request['previous_response_id'], 'resp_head')
            self.assertIs(request['store'], False)
            self.assertEqual(request['reasoning'], {'effort': 'high'})
            self.assertEqual(request['context_management'], [{'type': 'compaction', 'summarize_user_history': True}])
            self.assertTrue(request['text']['format']['strict'])
            self.assertNotIn(old_rules, request['instructions'])
            result = {**brief, 'extra': 'Unexpected field'}
            self.assertEqual(invoke(status=1), b'')
            self.assertEqual(requests[-1]['context_management'], [{'type': 'compaction'}])

    def test_interactive_reloads_the_saved_head_and_keeps_chat_open_after_a_failed_turn(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, rules, note = (root / name for name in ('session.json', 'rules.json', 'note.txt'))
        rules.write_text('{"format":"Keep the project label."}', encoding='utf-8')
        note.write_text('Evidence.', encoding='utf-8')
        requests = []
        first_head = None

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if body['input'] == 'failed turn':
                return httpx.Response(503, json={'error': {'message': 'Unavailable'}})
            answer = f'Answer {len(requests)}'
            response = {'id': f'resp_{len(requests)}', 'status': 'completed', 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': answer}]},
            ]}
            events = [{'type': 'response.output_text.delta', 'delta': answer},
                      {'type': 'response.completed', 'response': response}]
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'},
                                  content=''.join(f'data: {json.dumps(event)}\n\n' for event in events))

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def prompts():
            nonlocal first_head
            yield from ('/paste\n', '  첫 메시지 📚  \n', '\n', '//send\n', '/effort high\n', '\t마지막\n', '/send\n')
            first_head = session.read_bytes()
            rules.unlink()
            note.unlink()
            yield from ('/paste\n', 'This draft must be discarded.\n', '/discard\n')
            yield '\n'
            yield from ('/model gpt-6.1-terra\n', '/model too many words\n', '/effort high\n', '/effort invalid\n')
            yield 'failed turn\n'
            self.assertEqual(session.read_bytes(), first_head)
            with instructions.cache_lock(session, timeout=0.1):
                updated = {**json.loads(first_head), 'response_id': 'resp_other_terminal'}
                instructions.write_private_json(session, updated)
            yield 'next turn\n'
            self.assertEqual(json.loads(session.read_bytes())['model'], 'gpt-6.1-terra')
            yield from ('/effort\n', '//model literal\n')
            with instructions.cache_lock(session, timeout=0.1):
                updated = {**json.loads(session.read_bytes()), 'response_id': 'resp_switched_terminal',
                           **instructions.session_route('http://testserver/v1', 'gpt-6.1-sol')}
                instructions.write_private_json(session, updated)
            yield from ('/model gpt-6.1-terra\n', '/model\n', 'last turn\n')
            yield from ('/paste\n', 'This draft must be discarded on EOF.\n')
            yield ''

        stdin = io.StringIO()
        argv = ['kingogpt-session', '--interactive', '--session', str(session), '--compact-user-history',
                '--instructions', str(rules), '--attach', str(note)]
        with (patch.object(instructions, 'OpenAI', side_effect=client) as opened,
              patch.dict(os.environ, {'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
                                      'KINGOGPT_MODEL_ID': 'kingogpt'}),
              patch('sys.stdin', stdin), patch.object(stdin, 'readline', side_effect=prompts()),
              patch('sys.argv', argv), redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as errors):
            instructions.main()
        opened.assert_called_once()
        self.assertEqual(output.getvalue(), 'Answer 1\nAnswer 3\nAnswer 4\nAnswer 5\n')
        self.assertIn('Unavailable', errors.getvalue())
        self.assertIn('Use /model ALIAS', errors.getvalue())
        self.assertIn('Choose low, medium, high', errors.getvalue())
        self.assertIn('Discarded unfinished multiline draft', errors.getvalue())
        first, failed, retry, literal, last = requests
        self.assertEqual(first['input'][1]['content'][0]['text'], '  첫 메시지 📚  \n\n/send\n/effort high\n\t마지막\n')
        self.assertEqual(first['input'][1]['content'][1]['filename'], 'note.txt')
        self.assertIsNone(first['previous_response_id'])
        self.assertNotIn('reasoning', first)
        self.assertEqual(failed['previous_response_id'], 'resp_1')
        self.assertEqual(retry['previous_response_id'], 'resp_other_terminal')
        self.assertEqual(retry['input'], 'next turn')
        for request in (failed, retry):
            self.assertEqual(request['model'], 'gpt-6.1-terra')
            self.assertEqual(request['reasoning'], {'effort': 'high'})
        self.assertEqual(literal['input'], '/model literal')
        self.assertEqual(literal['model'], 'gpt-6.1-terra')
        self.assertNotIn('reasoning', literal)
        self.assertEqual(last['model'], 'gpt-6.1-sol')
        self.assertEqual(last['previous_response_id'], 'resp_switched_terminal')
        self.assertTrue(all(request['stream'] and request['context_management'] == [
                            {'type': 'compaction', 'summarize_user_history': True}]
                            for request in requests))
        self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_5')

    def test_interactive_oversize_draft_is_not_sent_and_the_next_prompt_is_kept(self):
        stdin = io.StringIO('//paste\n/paste\n1234\n5\n/send\n/paste\n/send\nnext\n')
        with (patch('sys.stdin', stdin), patch.object(instructions, 'QUERY_TEXT_LIMIT', 4),
              redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(list(instructions.interactive_input()), [('prompt', '/paste'), ('prompt', 'next')])
        self.assertIn('Draft exceeds', errors.getvalue())

    def test_last_answer_reads_exact_bytes_behind_checkpoints_without_changing_state(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        base_url = 'http://testserver/v1'
        saved = {
            'destination': instructions.session_destination(base_url, 'gpt-6.1-terra'),
            'instructions_hash': instructions.fingerprint(''),
            'response_id': 'resp_second',
            'pending': {'id': 'resp_pending', 'text': None},
        }
        session.write_text(json.dumps(saved), encoding='utf-8')
        state = session.read_bytes()
        checkpoint = {'type': 'compaction', 'id': 'cmp_test', 'encrypted_content': 'kgc1.token'}
        text = ['  서울 📚\r\n', '  continued\t\n\n']
        records = {
            'resp_second': {'previous_response_id': 'resp_first', 'output': [checkpoint]},
            'resp_first': {'previous_response_id': 'resp_answer', 'output': [checkpoint]},
            'resp_answer': {'model': 'gpt-6.1-sol', 'output': [{'type': 'message', 'content': [
                {'type': 'output_text', 'text': part} for part in text
            ]}]},
        }
        retrieved = []

        def respond(request):
            self.assertEqual(request.method, 'GET')
            id_ = request.url.path.rsplit('/', 1)[-1]
            retrieved.append(id_)
            if id_ not in records:
                return httpx.Response(404, json={'error': {'message': 'Response not found'}})
            return httpx.Response(200, json={'id': id_, 'status': 'completed', **records[id_]})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            output = io.BytesIO()
            argv = ['kingogpt-session', '--session', str(session), '--last', *args]
            with (io.TextIOWrapper(output, encoding='utf-8', newline='\r\n') as stdout,
                  redirect_stdout(stdout), patch('sys.argv', argv)):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                self.assertEqual(session.read_bytes(), state)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': base_url, 'KINGOGPT_SERVER_API_KEY': 'test-key', 'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()):
            model = ('--model', 'gpt-6.1-terra')
            self.assertEqual(invoke(status=1), b'')
            self.assertEqual(invoke(*model, 'ambiguous prompt', status=2), b'')
            self.assertEqual(retrieved, [])
            self.assertEqual(invoke(*model), ''.join(text).encode('utf-8'))
            self.assertEqual(retrieved, ['resp_second', 'resp_first', 'resp_answer'])

            records['resp_answer']['output'][0]['content'] = [{'type': 'output_text', 'text': ''}]
            self.assertEqual(invoke(*model), b'')
            del records['resp_answer']
            self.assertEqual(invoke(*model, status=1), b'')
            records['resp_first']['previous_response_id'] = 'resp_second'
            retrieved.clear()
            self.assertEqual(invoke(*model, status=1), b'')
            self.assertEqual(retrieved, ['resp_second', 'resp_first'])

    def test_explicit_compaction_advances_only_after_receiving_a_checkpoint(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, rules = (root / name for name in ('session.json', 'rules.json'))
        active = '{"format":"Use the revised rules."}'
        rules.write_text(active, encoding='utf-8')
        requests = []
        outcome = 'checkpoint'

        def checkpoint(id_):
            if outcome == 'failed':
                return {'id': id_, 'status': 'failed', 'output': []}
            output = [] if outcome == 'unusable' else [
                {'type': 'compaction', 'id': 'cmp_test', 'encrypted_content': 'kgc1.token'},
            ]
            return {'id': id_, 'status': 'completed', 'output': output}

        def respond(request):
            if request.method == 'GET':
                return httpx.Response(200, json=checkpoint(request.url.path.rsplit('/', 1)[-1]))
            body = json.loads(request.content)
            requests.append(body)
            id_ = f'resp_{len(requests)}'
            if body['input'] == [{'type': 'compaction_trigger'}]:
                if body.get('background'):
                    return httpx.Response(200, json={'id': id_, 'status': 'queued', 'output': []})
                return httpx.Response(200, json=checkpoint(id_))
            return httpx.Response(200, json={'id': id_, 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            with patch('sys.argv', ['kingogpt-session', '--session', str(session), *args]), redirect_stdout(io.StringIO()) as output:
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()):
            invoke('--compact', status=2)
            self.assertEqual(requests, [])
            invoke('first turn')
            invoke('--update-instructions', str(rules), 'revise rules')
            rules.unlink()
            head = session.read_bytes()
            for unsuccessful in ('failed', 'unusable'):
                outcome = unsuccessful
                self.assertEqual(invoke('--compact', status=1), '')
                self.assertEqual(session.read_bytes(), head)
            outcome = 'checkpoint'
            self.assertEqual(invoke('--compact', '--reasoning-effort', 'medium'), '')
            self.assertEqual(requests[-1], {'model': 'kingogpt', 'input': [{'type': 'compaction_trigger'}],
                'previous_response_id': 'resp_2', 'store': True, 'reasoning': {'effort': 'medium'}})
            head = session.read_bytes()
            self.assertEqual(json.loads(head)['response_id'], 'resp_5')
            self.assertEqual(json.loads(head)['instructions_override'], active)

            invoke('--compact', '--background')
            queued = json.loads(session.read_bytes())
            self.assertEqual(queued['response_id'], 'resp_5')
            self.assertTrue(queued['pending']['checkpoint'])
            outcome = 'unusable'
            self.assertEqual(invoke('--resume', status=1), '')
            self.assertEqual(session.read_bytes(), head)

            outcome = 'checkpoint'
            invoke('--compact', '--background')
            self.assertEqual(invoke('--resume'), '')
            self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_7')
            invoke('follow up')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_7')
            self.assertTrue(requests[-1]['instructions'].endswith(active))

    def test_stdin_preserves_multiline_utf8_and_leaves_rules_optional(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'id': f'resp_{len(requests)}', 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(data, *args):
            stdin = io.TextIOWrapper(io.BytesIO(data), encoding='utf-8')
            with patch('sys.stdin', stdin), patch('sys.argv', ['kingogpt-session', '--session', str(session), '--stdin', *args]):
                instructions.main()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            prompt = '  서울\r\n\t📚\n\n'
            invoke(prompt.encode('utf-8'), '--model', 'gpt-6.1-terra')
            self.assertEqual(requests[0]['input'], [{'role': 'user', 'content': prompt}])
            self.assertNotIn('instructions', requests[0])
            self.assertEqual(requests[0]['model'], 'gpt-6.1-terra')
            invoke(b'Use the saved alias')
            self.assertEqual(requests[1]['model'], 'gpt-6.1-terra')
            self.assertEqual(requests[1]['previous_response_id'], 'resp_1')
            invoke(b'Switch to Sol', '--model', 'gpt-6.1-sol')
            self.assertEqual(requests[2]['model'], 'gpt-6.1-sol')
            self.assertEqual(requests[2]['previous_response_id'], 'resp_2')
            self.assertEqual(json.loads(session.read_bytes())['model'], 'gpt-6.1-sol')
            with patch.dict(os.environ, {'KINGOGPT_MODEL_ID': 'gpt-6.1-terra'}):
                invoke(b'Continue with Sol')
            self.assertEqual(requests[3]['model'], 'gpt-6.1-sol')
            self.assertEqual(requests[3]['previous_response_id'], 'resp_3')
            head = session.read_bytes()
            for data, args, status in [(b'', (), 1), (b'\xff', (), 1), (b'long', (), 1), (b'ok', ('other',), 2)]:
                with self.subTest(data=data, args=args), patch.object(instructions, 'QUERY_TEXT_LIMIT', 1):
                    with self.assertRaises(SystemExit) as exc:
                        invoke(data, *args)
                    self.assertEqual(exc.exception.code, status)
                self.assertEqual(session.read_bytes(), head)
            self.assertEqual(len(requests), 4)

    def test_background_resume_keeps_the_saved_head_until_a_valid_answer_is_collected(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, schema_path = root / 'session.json', root / 'answer.json'
        schema = {'type': 'object', 'properties': {'value': {'type': 'integer'}},
                  'required': ['value'], 'additionalProperties': False}
        schema_path.write_text(json.dumps(schema), encoding='utf-8')
        posts = []
        wanted = 'complete'

        def payload(id_, status, text=''):
            return httpx.Response(200, json={'id': id_, 'status': status, 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': text}]},
            ]})

        def respond(request):
            if request.method == 'POST':
                posts.append(json.loads(request.content))
                id_ = f'resp_{len(posts)}'
                return payload(id_, 'queued' if posts[-1].get('background') else 'completed')
            id_ = request.url.path.rsplit('/', 1)[-1]
            if wanted == 'disconnect':
                raise httpx.ReadError('Lost polling connection')
            if wanted == 'interrupt':
                return payload(id_, 'in_progress')
            answer = '{"value":7}' if wanted == 'complete' else '{"value":"invalid"}'
            return payload(id_, 'completed', answer)

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            argv = ['instructions.py', '--session', str(session), *args]
            with patch('sys.argv', argv), redirect_stdout(io.StringIO()) as output:
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()):
            invoke('start')
            head = session.read_bytes()
            self.assertEqual(invoke('--background', '--model', 'gpt-6.1-terra', '--reasoning-effort', 'high', '--json-schema',
                                    str(schema_path), 'work'), '')
            request = posts[-1]
            self.assertTrue(request['background'])
            self.assertEqual(request['reasoning'], {'effort': 'high'})
            saved = session.read_bytes()
            self.assertEqual(json.loads(saved)['response_id'], 'resp_1')
            self.assertEqual(json.loads(saved)['model'], 'kingogpt')
            self.assertEqual(json.loads(saved)['pending']['id'], 'resp_2')
            self.assertEqual(json.loads(saved)['pending']['model'], 'gpt-6.1-terra')
            self.assertEqual(request['previous_response_id'], 'resp_1')
            self.assertEqual(request['model'], 'gpt-6.1-terra')
            self.assertEqual(invoke('blocked', status=2), '')
            schema_path.unlink()
            wanted = 'disconnect'
            self.assertEqual(invoke('--resume', status=1), '')
            self.assertEqual(session.read_bytes(), saved)
            wanted = 'interrupt'
            with patch.object(instructions.time, 'sleep', side_effect=KeyboardInterrupt):
                self.assertEqual(invoke('--resume', status=130), '')
            self.assertEqual(session.read_bytes(), saved)

            # Collection validates against the saved schema after the original was removed.
            wanted = 'invalid'
            self.assertEqual(invoke('--resume', status=1), '')
            self.assertEqual(session.read_bytes(), head)
            schema_path.write_text(json.dumps(schema), encoding='utf-8')
            invoke('--background', '--model', 'gpt-6.1-terra', '--json-schema', str(schema_path), 'retry explicitly')
            schema_path.unlink()
            wanted = 'complete'
            self.assertEqual(invoke('--resume'), '{"value":7}\n')
            self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_3')
            self.assertEqual(json.loads(session.read_bytes())['model'], 'gpt-6.1-terra')
            self.assertEqual(invoke('--resume', status=2), '')
            invoke('follow-up')
            self.assertEqual(posts[-1]['previous_response_id'], 'resp_3')
            self.assertEqual(posts[-1]['model'], 'gpt-6.1-terra')
            self.assertNotIn('reasoning', posts[-1])
            self.assertNotIn('background', posts[-1])
            self.assertEqual(len(posts), 4)

    def test_background_cancel_handles_first_turn_and_completion_race(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        status = 'queued'

        def respond(request):
            if request.url.path.endswith('/cancel'):
                if status == 'unavailable':
                    return httpx.Response(404, json={'error': {'message': 'Response not found'}})
                returned = 'cancelled' if status == 'queued' else status
            else:
                returned = status
            return httpx.Response(200, json={'id': 'resp_job', 'status': returned, 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args):
            with patch('sys.argv', ['instructions.py', '--session', str(session), *args]):
                instructions.main()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()) as errors, redirect_stdout(io.StringIO()) as output:
            for final in ('queued', 'unavailable', 'completed'):
                status = 'queued'
                invoke('--background', 'first')
                self.assertIsNone(json.loads(session.read_bytes())['response_id'])
                status = final
                invoke('--cancel')
                self.assertEqual(session.exists(), final == 'completed')
                self.assertEqual(output.getvalue(), '')
            self.assertIn('already completed', errors.getvalue())
            invoke('--resume')
            self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_job')

    def test_json_schema_validates_terminal_output_before_display_and_save(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, schema_path = root / 'session.json', root / 'answer.json'
        schema = {'type': 'object', 'properties': {'value': {'type': 'integer'}},
                  'required': ['value'], 'additionalProperties': False}
        schema_path.write_text(json.dumps(schema), encoding='utf-8')
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            text = '{"value":"invalid"}' if body['input'] == 'invalid' else '{"value":42}'
            response = {'id': f'resp_{len(requests)}', 'status': 'completed', 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': text}]},
            ]}
            if not body.get('stream'):
                return httpx.Response(200, json=response)
            events = [{'type': 'response.output_text.delta', 'item_id': 'msg_demo', 'output_index': 0,
                       'content_index': 0, 'delta': '{"value":"draft"}'},
                      {'type': 'response.completed', 'response': response}]
            sse = ''.join('data: ' + json.dumps(item) + '\n\n' for item in events)
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, content=sse)

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            with patch('sys.argv', ['instructions.py', '--session', str(session), '--json-schema', str(schema_path), *args]), \
                    redirect_stdout(io.StringIO()) as output:
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)
                return output.getvalue()

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()):
            self.assertEqual(invoke('start'), '{"value":42}\n')
            self.assertEqual(requests[0]['text']['format'], {
                'type': 'json_schema', 'name': 'kingogpt_answer', 'strict': True, 'schema': schema,
            })
            head = session.read_bytes()
            for opts in ((), ('--stream',)):
                self.assertEqual(invoke(*opts, 'invalid', status=1), '')
                self.assertEqual(session.read_bytes(), head)
            self.assertEqual(invoke('--stream', 'valid'), '{"value":42}\n')
            self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_4')

            head = session.read_bytes()
            schema_path.write_text('{"type":"object","type":"string"}', encoding='utf-8')
            self.assertEqual(invoke('bad schema', status=1), '')
            self.assertEqual(len(requests), 4)
            self.assertEqual(session.read_bytes(), head)

    def test_attachments_are_sent_once_and_invalid_files_leave_the_session_intact(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session, document, image = root / 'session.json', root / 'report.txt', root / 'sample.png'
        text_bytes = 'A report from 서울.\n'.encode()
        image_bytes = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jIbcAAAAASUVORK5CYII=')
        document.write_bytes(text_bytes)
        image.write_bytes(image_bytes)
        invalid = root / 'wrong.jpg'
        invalid.write_bytes(image_bytes)
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'id': f'resp_{len(requests)}', 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            with patch('sys.argv', ['instructions.py', '--session', str(session), *args]):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            invoke('Start the session.')
            invoke('--attach', str(document), '--attach', str(image), 'Read both.', 'Summarize them.')
            self.assertEqual(requests[1]['previous_response_id'], 'resp_1')
            message, = requests[1]['input']
            self.assertEqual(message['role'], 'user')
            parts = message['content']
            self.assertEqual(parts[0], {'type': 'input_text', 'text': 'Read both.'})
            self.assertEqual(parts[1]['filename'], 'report.txt')
            self.assertEqual(base64.b64decode(parts[1]['file_data'].split(',', 1)[1]), text_bytes)
            self.assertEqual(parts[2]['type'], 'input_image')
            self.assertEqual(base64.b64decode(parts[2]['image_url'].split(',', 1)[1]), image_bytes)
            self.assertEqual(requests[2]['input'], 'Summarize them.')
            self.assertEqual(requests[2]['previous_response_id'], 'resp_2')

            head = session.read_bytes()
            invoke('--attach', str(invalid), 'Bad input', status=1)
            with patch.object(instructions, 'MAX_IMAGE_BYTES', len(text_bytes) + len(image_bytes) - 1):
                invoke('--attach', str(document), '--attach', str(image), 'Too large', status=1)
            self.assertEqual(len(requests), 3)
            self.assertEqual(session.read_bytes(), head)

    def test_resumes_saved_rules_and_preserves_the_head_when_a_request_fails(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rules = root / 'rules.json'
        session = root / 'session.json'
        rules.write_text('{"task":"Reverse words."}', encoding='utf-8')
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if body['input'] == 'fail':
                return httpx.Response(503, json={'error': {'message': 'Unavailable'}})
            return httpx.Response(200, json={
                'id': f'resp_{len(requests)}', 'status': 'completed',
                'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'Answer.'}]}],
            })

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            argv = ['instructions.py', '--session', str(session), *args]
            with patch('sys.argv', argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }):
            invoke('--instructions', str(rules), 'first')
            self.assertEqual(requests[0]['input'][0], {'role': 'developer', 'content': rules.read_text()})
            self.assertEqual(session.stat().st_mode & 0o777, 0o600)

            rules.write_text('{"task":"Use different rules."}', encoding='utf-8')
            invoke('--instructions', str(rules), 'changed', status=2)
            self.assertEqual(len(requests), 1)
            rules.unlink()
            invoke('--compact', 'follow-up')
            self.assertEqual(requests[1]['input'], 'follow-up')
            self.assertEqual(requests[1]['previous_response_id'], 'resp_1')
            self.assertEqual(requests[1]['context_management'], [{'type': 'compaction'}])

            saved = session.read_bytes()
            self.assertEqual(json.loads(saved)['response_id'], 'resp_2')
            self.assertNotIn(b'Answer.', saved)
            self.assertNotIn(b'test-key', saved)
            invoke('fail', status=1)
            self.assertEqual(session.read_bytes(), saved)

            with patch.dict(os.environ, {'KINGOGPT_BASE_URL': 'http://other-server/v1'}):
                invoke('wrong gateway', status=1)
            self.assertEqual(len(requests), 3)

    def test_revised_rules_follow_the_completed_turn_and_stay_on_their_branch(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        main, branch, rules = (root / name for name in ('main.json', 'branch.json', 'rules.json'))
        first_rules = '{"format":"First"}\n'
        new_rules = '{"format":"Revised"}\n'
        later_rules = '{"format":"Background"}\n'
        rules.write_text(first_rules, encoding='utf-8')
        requests = []

        def respond(request):
            if request.method == 'GET' or request.url.path.endswith('/cancel'):
                if request.url.path.endswith('/cancel'):
                    id_, status = request.url.path.split('/')[-2], 'cancelled'
                else:
                    id_, status = request.url.path.split('/')[-1], 'completed'
            else:
                body = json.loads(request.content)
                requests.append(body)
                if body['input'] == 'fail':
                    return httpx.Response(503, json={'error': {'message': 'Unavailable'}})
                id_, status = f'resp_{len(requests)}', 'queued' if body.get('background') else 'completed'
            return httpx.Response(200, json={'id': id_, 'status': status, 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(path, *args, status=None):
            with patch('sys.argv', ['instructions.py', '--session', str(path), *args]):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            invoke(main, '--instructions', str(rules), 'start')
            main_head = main.read_bytes()
            rules.write_text(new_rules, encoding='utf-8')
            update = ('--update-instructions', str(rules))
            invoke(main, *update, 'fail', status=1)
            self.assertEqual(main.read_bytes(), main_head)
            invoke(branch, '--fork-from', str(main), *update, 'branch turn')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_1')
            self.assertTrue(requests[-1]['instructions'].endswith(new_rules))
            self.assertEqual(main.read_bytes(), main_head)

            branch_head = branch.read_bytes()
            rules.write_text(later_rules, encoding='utf-8')
            invoke(branch, '--background', *update, 'cancelled change')
            self.assertTrue(requests[-1]['instructions'].endswith(later_rules))
            invoke(branch, '--cancel')
            self.assertEqual(branch.read_bytes(), branch_head)
            invoke(branch, '--background', *update, 'completed change')
            rules.unlink()
            invoke(branch, '--resume')
            invoke(branch, 'continue after collection')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_5')
            self.assertTrue(requests[-1]['instructions'].endswith(later_rules))
            self.assertNotIn(new_rules, requests[-1]['instructions'])

            invoke(main, 'continue independently')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_1')
            self.assertNotIn('instructions', requests[-1])

    def test_fork_inherits_the_source_without_overwriting_either_session(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, branch = root / 'main.json', root / 'branch.json'
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if body['input'] == 'fail':
                return httpx.Response(503, json={'error': {'message': 'Unavailable'}})
            return httpx.Response(200, json={'id': f'resp_{len(requests)}', 'status': 'completed', 'output': []})

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        def invoke(*args, status=None):
            with patch('sys.argv', ['instructions.py', *args]):
                if status is None:
                    instructions.main()
                else:
                    with self.assertRaises(SystemExit) as exc:
                        instructions.main()
                    self.assertEqual(exc.exception.code, status)

        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            invoke('--session', str(source), 'start')
            previous = source.read_bytes()
            fork = ('--session', str(branch), '--fork-from', str(source))
            invoke('--fork-from', str(source), 'missing destination', status=2)
            invoke('--session', str(branch), '--fork-from', str(root / 'missing.json'), 'missing source', status=2)
            invoke(*fork, 'fail', status=1)
            self.assertFalse(branch.exists())
            invoke(*fork, 'first branch turn')
            self.assertEqual(requests[-1]['input'], 'first branch turn')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_1')
            self.assertEqual(source.read_bytes(), previous)
            branch_head = branch.read_bytes()
            self.assertEqual(json.loads(branch_head)['instructions_hash'], json.loads(previous)['instructions_hash'])

            invoke(*fork, 'refuse overwrite', status=2)
            self.assertEqual(branch.read_bytes(), branch_head)
            invoke('--session', str(branch), 'branch follow-up')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_3')
            invoke('--session', str(source), 'main follow-up')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_1')
            self.assertEqual(len(requests), 5)

            terra = root / 'terra.json'
            cross_model = ('--session', str(terra), '--model', 'gpt-6.1-terra', '--fork-from', str(source))
            invoke('--fork-source-model', 'kingogpt', 'requires a source file', status=2)
            invoke(*cross_model, '--fork-source-model', 'gpt-6.1-sol', 'incorrect source alias', status=2)
            self.assertFalse(terra.exists())
            main_head = source.read_bytes()
            with patch.dict(os.environ, {'KINGOGPT_BASE_URL': 'http://other-server/v1'}):
                invoke(*cross_model, 'wrong gateway', status=1)
            self.assertEqual(len(requests), 5)
            invoke(*cross_model, 'try another model')
            self.assertEqual(requests[-1]['previous_response_id'], json.loads(main_head)['response_id'])
            self.assertEqual(requests[-1]['model'], 'gpt-6.1-terra')
            self.assertEqual(source.read_bytes(), main_head)
            invoke('--session', str(terra), 'new model follow-up')
            self.assertEqual(requests[-1]['previous_response_id'], 'resp_6')
            self.assertEqual(requests[-1]['model'], 'gpt-6.1-terra')
            self.assertEqual(len(requests), 7)

            legacy = json.loads(main_head)
            legacy.pop('model')
            source.write_text(json.dumps(legacy), encoding='utf-8')
            legacy_branch = root / 'legacy-branch.json'
            fork_legacy = ('--session', str(legacy_branch), '--model', 'gpt-6.1-terra', '--fork-from', str(source))
            with patch.dict(os.environ, {'KINGOGPT_MODEL_ID': 'different-default'}):
                invoke(*fork_legacy, 'need original alias', status=1)
                self.assertFalse(legacy_branch.exists())
                invoke(*fork_legacy, '--fork-source-model', 'kingogpt', 'fork the older session')
            self.assertEqual(requests[-1]['previous_response_id'], legacy['response_id'])
            self.assertEqual(requests[-1]['model'], 'gpt-6.1-terra')
            self.assertEqual(json.loads(source.read_bytes()), legacy)

    def test_streaming_prints_each_delta_and_only_saves_a_completed_turn(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / 'session.json'
        output = io.StringIO()
        test_case = self
        head = None
        terminal = None

        def response(id_, status):
            return {'id': id_, 'status': status, 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': '  서울\tcontinued. '}]},
            ]}

        def event(type_, **fields):
            return b'data: ' + json.dumps({'type': type_, **fields}).encode() + b'\n\n'

        class EventStream(httpx.SyncByteStream):
            def __iter__(self):
                yield event('response.output_item.done', output_index=0,
                            item={'type': 'compaction', 'id': 'cmp_demo', 'encrypted_content': 'kgc1.opaque'})
                test_case.assertEqual(output.getvalue(), '')
                yield event('response.output_text.delta', output_index=1, item_id='msg_demo', content_index=0,
                            delta='  서울\t')
                test_case.assertEqual(output.getvalue(), '  서울\t')
                test_case.assertEqual(session.read_bytes(), head)
                if terminal:
                    yield event('response.output_text.delta', output_index=1, item_id='msg_demo', content_index=0,
                                delta='continued. ')
                    yield event(f'response.{terminal}', response=response('resp_next', terminal))

        def respond(request):
            body = json.loads(request.content)
            if body.get('stream'):
                self.assertEqual(body['previous_response_id'], json.loads(head)['response_id'])
                return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=EventStream())
            return httpx.Response(200, json=response('resp_first', 'completed'))

        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        argv = ['instructions.py', '--session', str(session)]
        with patch.object(instructions, 'OpenAI', side_effect=client), patch.dict(os.environ, {
            'KINGOGPT_BASE_URL': 'http://testserver/v1', 'KINGOGPT_SERVER_API_KEY': 'test-key',
            'KINGOGPT_MODEL_ID': 'kingogpt',
        }), redirect_stderr(io.StringIO()):
            with patch('sys.argv', [*argv, 'first']), redirect_stdout(io.StringIO()):
                instructions.main()

            for terminal in (None, 'incomplete', 'completed'):
                with self.subTest(terminal=terminal):
                    head = session.read_bytes()
                    output = io.StringIO()
                    with patch('sys.argv', [*argv, '--stream', '--compact', 'follow-up']), redirect_stdout(output):
                        if terminal == 'completed':
                            instructions.main()
                        else:
                            with self.assertRaises(SystemExit) as exc:
                                instructions.main()
                            self.assertEqual(exc.exception.code, 1)
                    if terminal == 'completed':
                        self.assertEqual(json.loads(session.read_bytes())['response_id'], 'resp_next')
                    else:
                        self.assertEqual(session.read_bytes(), head)
                    self.assertEqual(output.getvalue(), '  서울\tcontinued. \n' if terminal else '  서울\t\n')
