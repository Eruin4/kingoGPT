"""Actual SDK shapes and owner-scoped compact/create/continuation lifecycle."""
import asyncio
from copy import deepcopy
import base64
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from openai import OpenAI
from openai.types.responses.response_compaction_item import ResponseCompactionItem

from kingogpt.limits import QUERY_TEXT_LIMIT, utf16_length
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.limits import CHARACTERS_PER_TOKEN


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jIbcAAAAASUVORK5CYII=')


class Provider:
    def __init__(self):
        self.answers = []
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None, *, images=None, reasoning_effort=None):
        self.calls.append({'prompt': prompt, 'instruction': instruction, 'images': images,
                           'reasoning_effort': reasoning_effort})
        value = self.answers.pop(0) if self.answers else json.dumps({'summary': 'Observed fact: violet. Pending results remain unknown.'})
        if images:
            tag = re.findall(r'<(final_[a-f0-9]+)>ANSWER</\1>', prompt)[-1]
            value = '<' + tag + '>' + value + '</' + tag + '>'
        if on_chunk:
            on_chunk(value)
        return value


class AutomaticCompactionStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_answer_delta_arrives_before_generation_finishes(self):
        first_delta_sent = asyncio.Event()
        summary = '{"summary":"The confirmed value is violet."}'
        first_chunk, second_chunk = 'The confirmed value is ', 'violet.'
        prompts = []

        class PausedProvider:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                prompts.append(prompt + (instruction or ''))
                if len(prompts) == 1:
                    return summary
                if on_chunk is not None:
                    await on_chunk(first_chunk)
                    await first_delta_sent.wait()
                    await on_chunk(second_chunk)
                return first_chunk + second_chunk

        body = {'model': 'kingogpt', 'stream': True, 'store': False,
                'context_management': [{'type': 'compaction', 'compact_threshold': 1000}],
                'input': [{'role': 'user', 'content': 'Remember the value.'},
                          {'role': 'assistant', 'content': 'Confirmed violet. ' + 'x' * 6000},
                          {'role': 'user', 'content': 'Give me the value.'}]}
        path = '/v1/responses'
        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
                 'method': 'POST', 'path': path, 'raw_path': path.encode(),
                 'root_path': '', 'query_string': b'', 'scheme': 'http', 'http_version': '1.1',
                 'headers': [(b'content-type', b'application/json')],
                 'server': ('test', 80), 'client': ('test', 1234)}
        events = []

        async def receive():
            return {'type': 'http.request', 'body': json.dumps(body).encode(), 'more_body': False}

        async def send(message):
            for line in message.get('body', b'').splitlines():
                if line.startswith(b'data: '):
                    event = json.loads(line[6:])
                    events.append(event)
                    if event.get('delta') == first_chunk:
                        first_delta_sent.set()

        app = create_app(settings=ServerSettings(upstream_mode='playground', antislop_mode='off'),
                         provider=PausedProvider())
        await asyncio.wait_for(app(scope, receive, send), 3)
        deltas = [event for event in events if event['type'] == 'response.output_text.delta']
        self.assertEqual([event['delta'] for event in deltas], [first_chunk, second_chunk])
        self.assertEqual([event['output_index'] for event in deltas], [1, 1])
        self.assertEqual([event['sequence_number'] for event in events], list(range(len(events))))
        checkpoint = next(event for event in events if event['type'] == 'response.output_item.done')
        self.assertEqual(checkpoint['item']['type'], 'compaction')
        self.assertLess(checkpoint['sequence_number'], deltas[0]['sequence_number'])
        completed = events[-1]['response']
        self.assertEqual([item['type'] for item in completed['output']], ['compaction', 'message'])
        self.assertEqual(completed['output'][0], checkpoint['item'])
        self.assertEqual(completed['output'][1]['id'], deltas[0]['item_id'])
        self.assertEqual(completed['output'][1]['content'][0]['text'], first_chunk + second_chunk)
        self.assertEqual(completed['usage']['input_tokens'], sum(-(-len(prompt) // CHARACTERS_PER_TOKEN) for prompt in prompts))
        self.assertEqual(completed['usage']['output_tokens'],
                         -(-len(summary) // CHARACTERS_PER_TOKEN) + -(-len(first_chunk + second_chunk) // CHARACTERS_PER_TOKEN))


class CompactionAPITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = ServerSettings(response_store_path=self.root / 'responses.sqlite3',
                                       upstream_mode='playground_vision', tool_attempts=1, antislop_mode='off')
        self.provider = Provider()
        self.app = create_app(settings=self.settings, provider=self.provider)
        self.client = self.enterContext(TestClient(self.app))
        self.headers = {'Authorization': 'Bearer owner-one'}
        self.sdk = OpenAI(base_url='http://testserver/v1', api_key='owner-one', http_client=self.client, max_retries=0)
        self.addCleanup(self.sdk.close)

    def compact(self, items=None, **extra):
        return self.client.post('/v1/responses/compact', headers=self.headers,
                                json={'model': 'kingogpt', 'input': items or [{'role': 'user', 'content': 'Remember violet.'}], **extra})

    def continue_window(self, window, tail, **extra):
        return self.client.post('/v1/responses', headers=self.headers,
                                json={'model': 'kingogpt', 'input': [*window, *tail], **extra})

    def test_automatic_compaction_rescues_an_overflowing_stored_follow_up(self):
        history = 'Earlier record. ' + 'x' * 154000 + '\nFinal correction.'
        self.provider.answers = [history]
        first = self.continue_window([], [{'role': 'user', 'content': 'Remember the record.'}]).json()
        self.provider.answers = ['{"summary":"Earlier record."}', '{"summary":"Corrected to violet."}',
                                 'The corrected value is violet.']
        follow_up = {'role': 'user', 'content': 'Give me the corrected value exactly.'}
        result = self.continue_window([], [follow_up], previous_response_id=first['id'],
                                      context_management=[{'type': 'compaction'}])
        self.assertEqual(result.status_code, 200, result.text)
        completed = result.json()
        self.assertEqual([item['type'] for item in completed['output']], ['compaction', 'message'])
        first_pass, second_pass, answer = self.provider.calls[1:]
        self.assertIn('Earlier record.', first_pass['prompt'])
        self.assertIn('Final correction.', second_pass['prompt'])
        self.assertNotIn(follow_up['content'], first_pass['prompt'] + second_pass['prompt'])
        self.assertIn('Corrected to violet.', answer['prompt'])
        self.assertIn(follow_up['content'], answer['prompt'])
        self.assertEqual(completed['usage']['token_count_scope'],
                         'gateway_text_all_compaction_and_answer_invocations_excluding_media_and_hidden_tokens')

        self.provider.answers = ['Still violet.']
        continued = self.continue_window([], [{'role': 'user', 'content': 'Is it still the same?'}],
                                         previous_response_id=completed['id'])
        self.assertEqual(continued.status_code, 200, continued.text)
        newest = self.provider.calls[-1]['prompt']
        self.assertIn('The corrected value is violet.', newest)
        self.assertNotIn('x' * 100, newest)

    def test_user_history_compaction_handles_oversize_source_and_preserves_media_and_latest_prompt(self):
        attachment = b'Archived measurement: 27\n'
        source = 'Earlier log starts here. ' + 'x' * 155000 + '\nVerified identifier VIOLET-42.'
        latest = 'Copy the current identifier and use the attachment.'
        rule = 'Active application rule: report measurements literally.'
        request = [
            {'role': 'developer', 'content': rule},
            {'role': 'user', 'content': [
                {'type': 'input_text', 'text': source},
                {'type': 'input_file', 'filename': 'measurements.txt',
                 'file_data': 'data:text/plain;base64,' + base64.b64encode(attachment).decode()},
            ]},
            {'role': 'user', 'content': latest},
        ]
        plain = self.continue_window([], request, context_management=[{'type': 'compaction'}])
        self.assertEqual(plain.status_code, 400, plain.text)
        self.assertEqual(plain.json()['error']['code'], 'context_length_exceeded')
        self.assertEqual(self.provider.calls, [])

        policy = [{'type': 'compaction', 'summarize_user_history': True}]
        oversized_latest = self.continue_window([], [request[0], request[1],
            {'role': 'user', 'content': 'z' * (QUERY_TEXT_LIMIT + 1)},
        ], context_management=policy)
        self.assertEqual(oversized_latest.status_code, 400, oversized_latest.text[:1500])
        self.assertEqual(oversized_latest.json()['error']['code'], 'context_length_exceeded')
        self.assertEqual(self.provider.calls, [])

        self.provider.answers = ['{"summary":"Earlier log started."}',
                                 '{"summary":"The verified identifier is VIOLET-42."}', 'VIOLET-42']
        result = self.continue_window([], request, context_management=policy)
        self.assertEqual(result.status_code, 200, result.text[:1500])
        completed = result.json()
        self.assertEqual([item['type'] for item in completed['output']], ['compaction', 'message'])
        first, second, answer = self.provider.calls
        self.assertFalse(first['images'] or second['images'])
        self.assertIn('Earlier log starts here.', first['prompt'])
        self.assertIn('Verified identifier VIOLET-42.', second['prompt'])
        self.assertNotIn(latest, first['prompt'] + second['prompt'])
        self.assertIn('The verified identifier is VIOLET-42.', answer['prompt'])
        self.assertIn(latest, answer['prompt'])
        self.assertIn(rule, answer['instruction'])
        self.assertNotIn('x' * 100, answer['prompt'])
        self.assertEqual(answer['images'][0]['data'], attachment)
        self.assertTrue(all(utf16_length(call['prompt'] + (call['instruction'] or '')) <= QUERY_TEXT_LIMIT
                            for call in self.provider.calls))

        listed = self.client.get(f"/v1/responses/{completed['id']}/input_items", headers=self.headers,
                                 params={'order': 'asc'}).json()['data']
        self.assertEqual(listed[1]['content'][0]['text'], source)
        self.provider.answers = ['VIOLET-42 again']
        replayed = self.continue_window([], [{'role': 'user', 'content': 'Follow up.'}],
                                        previous_response_id=completed['id'])
        self.assertEqual(replayed.status_code, 200, replayed.text[:1500])
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'], attachment)
        self.assertNotIn('x' * 100, self.provider.calls[-1]['prompt'])

    def test_conversation_can_return_to_verbatim_user_history(self):
        raw = 'Original user text marker. ' + 'x' * 5500
        created = self.client.post('/v1/conversations', headers=self.headers,
                                   json={'items': [{'role': 'user', 'content': raw}]})
        self.assertEqual(created.status_code, 200, created.text[:1500])
        conversation = created.json()['id']
        invalid = self.continue_window([], [{'role': 'user', 'content': 'Invalid.'}], conversation=conversation,
                                       context_management=[{'type': 'compaction', 'summarize_user_history': 'true'}])
        self.assertEqual(invalid.json()['error']['param'], 'context_management.0.summarize_user_history')
        self.assertFalse(self.provider.calls)
        compact = {'type': 'compaction', 'compact_threshold': 1000}
        self.provider.answers = ['{"summary":"Old user facts."}', 'Answer.']
        reduced = self.continue_window([], [{'role': 'user', 'content': 'Compact this history.'}], conversation=conversation,
                                      context_management=[{**compact, 'summarize_user_history': True}])
        self.assertEqual(reduced.status_code, 200, reduced.text[:1500])
        self.assertEqual(reduced.json()['output'][0]['type'], 'compaction')
        self.assertNotIn('Original user text marker.', self.provider.calls[-1]['prompt'])

        self.provider.answers = ['{"summary":"Earlier assistant text."}', 'Used the original.']
        restored = self.continue_window([], [{'role': 'user', 'content': 'Read the original.'}], conversation=conversation,
                                       context_management=[compact])
        self.assertEqual(restored.status_code, 200, restored.text[:1500])
        self.assertIn(raw, self.provider.calls[-1]['prompt'])

    def test_automatic_compaction_stream_preserves_current_results_and_settings_for_replay(self):
        update = {'type': 'configuration_update', 'reasoning': {'effort': 'high'},
                  'text': {'format': {'type': 'json_object'}}}
        call = {'type': 'function_call', 'call_id': 'pending', 'name': 'lookup', 'arguments': '{}', 'async': True}
        output = {'type': 'function_call_output', 'call_id': 'pending', 'output': 'The exact result is Y47.'}
        history = [
            {'role': 'user', 'content': 'Remember the record.'}, update,
            {'role': 'assistant', 'content': 'Earlier notes. ' + 'x' * 6000}, call,
            {'role': 'user', 'content': 'Use the value from the lookup.'}, output,
        ]
        self.provider.answers = ['{"summary":"Old value superseded."}', '{"value":"Y47"}']
        response = self.continue_window([], history, context_management=[{'type': 'compaction', 'compact_threshold': 1000}],
                                        stream=True, background=True)
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        completed = next(event['response'] for event in events if event['type'] == 'response.completed')
        items = [event['item'] for event in events if event['type'] == 'response.output_item.done']
        self.assertEqual(items, completed['output'])
        self.assertEqual([item['type'] for item in items], ['compaction', 'message'])
        self.assertEqual(self.provider.calls[-1]['reasoning_effort'], 'high')
        self.assertNotIn(output['output'], self.provider.calls[0]['prompt'])
        self.assertIn(output['output'], self.provider.calls[-1]['prompt'])
        self.assertIn('pending', self.provider.calls[-1]['prompt'])

        for prefix in ([], history):
            self.provider.answers = ['{"value":"Y47"}']
            continued = self.continue_window([*prefix, *items], [{'role': 'user', 'content': 'Give it again.'}])
            self.assertEqual(continued.status_code, 200, continued.text)
            self.assertEqual(self.provider.calls[-1]['reasoning_effort'], 'high')
            self.assertNotIn('x' * 100, self.provider.calls[-1]['prompt'])
        duplicate = self.continue_window(items, [output])
        self.assertEqual(duplicate.status_code, 400, duplicate.text)

    def test_automatic_compaction_threshold_leaves_short_responses_on_the_normal_path(self):
        self.provider.answers = ['Short answer.']
        result = self.continue_window([], [{'role': 'user', 'content': 'Short question.'}],
                                      context_management=[{'type': 'compaction', 'compact_threshold': 1000}])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual([item['type'] for item in result.json()['output']], ['message'])
        self.assertEqual(len(self.provider.calls), 1)

    def test_automatic_compaction_recovers_an_overflowing_current_tool_result(self):
        report = 'Prior code BLUE_19.\n' + '📚' * 80000 + '\nConfirmed code VIOLET_42.'
        image = {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(PNG).decode()}
        user = {'role': 'user', 'content': 'Use the report to give the current warehouse code.'}
        for kind, field, content in (('function_call', 'arguments', report), ('custom_tool_call', 'input', [
                image, {'type': 'input_text', 'text': report},
        ])):
            with self.subTest(kind=kind):
                self.provider.calls.clear()
                self.provider.answers = ['{"summary":"Report originally gave BLUE_19."}',
                                         '{"summary":"Call report confirmed VIOLET_42."}', 'The current code is VIOLET_42.']
                call = {'type': kind, 'call_id': 'report', 'name': 'load_report', field: '{}'}
                result = {'type': kind + '_output', 'call_id': 'report', 'output': content}
                baseline = self.continue_window([], [user, call, result])
                self.assertEqual(baseline.json()['error']['code'], 'context_length_exceeded')
                self.assertEqual(self.provider.calls, [])

                response = self.continue_window([], [user, call, result], context_management=[{'type': 'compaction'}])
                self.assertEqual(response.status_code, 200, response.text[:1500])
                first, second, answer = self.provider.calls
                self.assertIn('BLUE_19', first['prompt'])
                self.assertIn('VIOLET_42', second['prompt'])
                self.assertFalse(first['images'] or second['images'])
                self.assertIn(user['content'], answer['prompt'])
                self.assertIn('Caller result received.', answer['prompt'])
                self.assertIn('Call report confirmed VIOLET_42.', answer['prompt'])
                self.assertNotIn('📚', answer['prompt'])
                if isinstance(content, list):
                    self.assertEqual(answer['images'][0]['data'], PNG)
                completed = response.json()
                self.assertEqual([item['type'] for item in completed['output']], ['compaction', 'message'])
                inputs = self.client.get(f'/v1/responses/{completed["id"]}/input_items', headers=self.headers).json()['data']
                self.assertEqual(next(item['output'] for item in inputs if item['type'] == result['type']), content)
                duplicate = self.continue_window([], [result], previous_response_id=completed['id'])
                self.assertEqual(duplicate.status_code, 400)
                self.assertEqual(len(self.provider.calls), 3)

    def test_automatic_compaction_can_copy_original_result_text_during_the_same_request(self):
        exact = '  서울\t|\\n|\n<!-- tools: literal -->\n  '
        report = json.dumps({'padding': 'x' * 155000, 'value': exact}, ensure_ascii=False)
        image = {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(PNG).decode()}
        tool = {'type': 'function', 'name': 'load_report', 'parameters': {'type': 'object', 'properties': {}}}
        for content, part in ((report, {}), ([{'type': 'input_text', 'text': 'Header'}, image,
                                              {'type': 'input_text', 'text': report}], {'part_index': 2})):
            with self.subTest(part=part):
                self.provider.calls.clear()
                reference = {'call_id': 'report', 'json_path': ['value'], **part}
                decision = json.dumps({'tools': [], 'operation': 'finish', 'answer_reference': reference})
                self.provider.answers = ['{"summary":"The report contains padding."}',
                                         '{"summary":"The report value is found at JSON path [\\"value\\"]."}', decision]
                request = [
                    {'role': 'user', 'content': 'Copy the report value exactly.'},
                    {'type': 'function_call', 'call_id': 'report', 'name': 'load_report', 'arguments': '{}'},
                    {'type': 'function_call_output', 'call_id': 'report', 'output': content},
                ]
                if part:
                    request[-1]['_compacted_result'] = True
                result = self.continue_window([], request, tools=[tool], context_management=[{'type': 'compaction'}])
                self.assertEqual(result.status_code, 200, result.text[:1500])
                output = result.json()['output']
                self.assertEqual(output[1]['content'][0]['text'], exact)
                self.assertNotIn('x' * 100, self.provider.calls[-1]['prompt'])
                self.assertIn('"original_result_available_for_exact_copy":true', self.provider.calls[-1]['prompt'])
                if part:
                    self.assertIn('"text_part_indices":[0,2]', self.provider.calls[-1]['prompt'])
                    saved = self.client.get(f'/v1/responses/{result.json()["id"]}/input_items', headers=self.headers)
                    self.assertNotIn('_compacted_result', saved.text)

                stub = {'call_id': 'report', **({'part_index': 0} if part else {})}
                removed = self.client.delete('/v1/responses/' + result.json()['id'], headers=self.headers)
                self.assertEqual(removed.status_code, 200, removed.text)
                self.provider.answers = [json.dumps({'tools': [], 'operation': 'finish', 'answer_reference': stub})]
                replay = self.continue_window(output, [{'role': 'user', 'content': 'Copy the original result.'}],
                                              tools=[tool], store=False)
                self.assertEqual(replay.status_code, 502, replay.text[:1500])
                self.assertIn('"original_result_available_for_exact_copy":false', self.provider.calls[-1]['prompt'])

    def test_stored_result_remains_referenceable_across_repeated_compaction(self):
        exact = '  봄\t\n\\n  '
        report = json.dumps({'padding': 'x' * 155000, 'body': exact}, ensure_ascii=False)
        tool = {'type': 'function', 'name': 'load_report', 'parameters': {'type': 'object', 'properties': {}}}
        policy = [{'type': 'compaction', 'compact_threshold': 1000}]
        reference = json.dumps({'operation': 'finish', 'answer_reference': {'call_id': 'report', 'json_path': ['body']}})
        request = [
            {'role': 'user', 'content': 'Keep the report.'},
            {'type': 'function_call', 'call_id': 'report', 'name': 'load_report', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'report', 'output': report},
        ]
        self.provider.answers = ['{"summary":"Earlier part of report."}', '{"summary":"Report contains a body field."}',
                                 'The report is ready. ' + 'y' * 6000]
        first = self.continue_window([], request, context_management=policy)
        self.assertEqual(first.status_code, 200, first.text[:1500])
        origin = first.json()

        self.provider.answers = ['{"summary":"Report body remains available."}', reference]
        second = self.continue_window([], [{'role': 'user', 'content': 'Copy the report body exactly.'}],
                                      previous_response_id=origin['id'], tools=[tool], context_management=policy)
        self.assertEqual(second.status_code, 200, second.text[:1500])
        self.assertEqual([item['type'] for item in second.json()['output']], ['compaction', 'message'])
        self.assertEqual(second.json()['output'][1]['content'][0]['text'], exact)
        self.assertNotIn('x' * 100, self.provider.calls[-1]['prompt'])

        self.provider.answers = [reference]
        follow_up = [{'role': 'user', 'content': 'Copy it again.'}]
        third = self.continue_window([], follow_up, previous_response_id=second.json()['id'], tools=[tool])
        self.assertEqual(third.status_code, 200, third.text[:1500])
        self.assertEqual(third.json()['output'][0]['content'][0]['text'], exact)
        self.assertEqual(self.client.delete('/v1/responses/' + origin['id'], headers=self.headers).status_code, 200)

        self.provider.answers = [reference]
        missing = self.continue_window([], follow_up, previous_response_id=third.json()['id'], tools=[tool], store=False)
        self.assertEqual(missing.status_code, 502, missing.text[:1500])
        self.assertIn('"original_result_available_for_exact_copy":false', self.provider.calls[-1]['prompt'])

    def test_automatic_compaction_snapshots_a_new_file_and_a_later_image(self):
        data = b'File observation: VIOLET_42\n'
        upload = self.client.post('/v1/files', headers=self.headers, data={'purpose': 'user_data'},
                                  files={'file': ('record.txt', data, 'text/plain')}).json()
        self.provider.answers = ['{"summary":"Previously verified West label."}',
                                 '{"summary":"West label is WEST_37."}', 'Read VIOLET_42 and WEST_37.']
        request = [
            {'role': 'user', 'content': 'Track the warehouse labels.'},
            {'role': 'assistant', 'content': 'Previously verified West label. ' + 'x' * 155000},
            {'role': 'user', 'content': [
                {'type': 'input_text', 'text': 'Compare the attached record with West.'},
                {'type': 'input_file', 'file_id': upload['id']},
            ]},
        ]
        response = self.continue_window([], request, context_management=[{'type': 'compaction'}], stream=True, background=True)
        self.assertEqual(response.status_code, 200, response.text[:2000])
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        self.assertEqual(events[-1]['type'], 'response.completed', response.text[:2000])
        output = events[-1]['response']['output']
        self.assertEqual([item['type'] for item in output], ['compaction', 'message'])
        self.assertTrue(all(not call['images'] for call in self.provider.calls[:2]))
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'], data)
        self.assertIn('WEST_37', self.provider.calls[-1]['prompt'])
        self.assertEqual(self.client.delete('/v1/files/' + upload['id'], headers=self.headers).status_code, 200)

        self.provider.answers = ['Compared these files.', 'Still available.']
        image = {'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://example.com/image.png'}]}
        with patch('kingogpt.media.download_image', new_callable=AsyncMock, return_value=PNG) as fetch:
            continued = self.continue_window(output, [image])
            self.assertEqual(continued.status_code, 200, continued.text[:2000])
            replay = self.continue_window([], [{'role': 'user', 'content': 'Use both again.'}],
                                         previous_response_id=continued.json()['id'])
            self.assertEqual(replay.status_code, 200, replay.text[:2000])
            fetch.assert_awaited_once()
        for call in self.provider.calls[-2:]:
            self.assertEqual([attachment['data'] for attachment in call['images']], [data, PNG])

    def test_automatic_compaction_keeps_older_media_tool_result_and_call(self):
        data = 'data:image/png;base64,' + base64.b64encode(PNG).decode()
        self.provider.answers = ['{"summary":"Prior log archived."}', 'Verified.']
        request = [
            {'role': 'user', 'content': 'Track the warehouse labels.'},
            {'type': 'function_call', 'name': 'load_image', 'call_id': 'earlier-image', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'earlier-image', 'output': [{'type': 'input_image', 'image_url': data}]},
            {'role': 'assistant', 'content': 'Old log ' + 'x' * 6500},
            {'role': 'user', 'content': 'Verify the earlier attachment.'},
        ]
        response = self.continue_window([], request, context_management=[{'type': 'compaction', 'compact_threshold': 1000}])
        self.assertEqual(response.status_code, 200, response.text[:2000])
        self.assertEqual([item['type'] for item in response.json()['output']], ['compaction', 'message'])
        self.assertFalse(self.provider.calls[0]['images'])
        answer = self.provider.calls[1]
        self.assertEqual(answer['images'][0]['data'], PNG)
        self.assertIn('earlier-image', answer['prompt'])
        self.assertNotIn('x' * 100, answer['prompt'])

    def test_automatic_compaction_shortens_older_tool_text_and_keeps_its_media(self):
        exact = '  서울\t\\n\n '
        report = json.dumps({'notes': 'x' * 155000, 'label': exact}, ensure_ascii=False)
        document = b'Attachment label: VIOLET_42\n'
        data = 'data:text/plain;base64,' + base64.b64encode(document).decode()
        tool = {'type': 'function', 'name': 'load_record', 'parameters': {'type': 'object', 'properties': {}}}
        history = [
            {'role': 'user', 'content': 'Record the previous evidence.'},
            {'type': 'function_call', 'call_id': 'record', 'name': 'load_record', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'record', 'output': [
                {'type': 'input_file', 'filename': 'record.txt', 'file_data': data},
                {'type': 'input_text', 'text': report},
            ]},
        ]
        reference = json.dumps({'operation': 'finish', 'answer_reference': {
            'call_id': 'record', 'part_index': 1, 'json_path': ['label'],
        }})
        self.provider.answers = ['{"summary":"Earlier record notes."}',
                                 '{"summary":"The older call record has a label field."}', reference]
        latest = {'role': 'user', 'content': 'Copy the original label exactly.'}
        result = self.continue_window(history, [latest], tools=[tool], context_management=[{'type': 'compaction'}])
        self.assertEqual(result.status_code, 200, result.text[:1500])
        completed = result.json()
        first, second, answer = self.provider.calls
        self.assertFalse(first['images'] or second['images'])
        self.assertIn('"label"', second['prompt'])
        self.assertNotIn(latest['content'], first['prompt'] + second['prompt'])
        self.assertEqual(answer['images'][0]['data'], document)
        self.assertNotIn('x' * 100, answer['prompt'])
        self.assertEqual(completed['output'][1]['content'][0]['text'], exact)

        self.provider.answers = [reference]
        replay = self.continue_window([], [latest], previous_response_id=completed['id'], tools=[tool])
        self.assertEqual(replay.status_code, 200, replay.text[:1500])
        self.assertEqual(replay.json()['output'][0]['content'][0]['text'], exact)
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'], document)

    def test_conversation_checkpoint_reuses_large_attachment_snapshots(self):
        files = [b'Earlier attachment\n' + b'a' * 1_200_000, b'New attachment\n' + b'b' * 1_200_000]
        parts = [{'type': 'input_file', 'filename': f'report-{index}.txt',
                  'file_data': 'data:text/plain;base64,' + base64.b64encode(data).decode()}
                 for index, data in enumerate(files)]
        call = {'type': 'function_call', 'call_id': 'report', 'name': 'load_report', 'arguments': '{}'}
        created = self.client.post('/v1/conversations', headers=self.headers, json={'items': [
            {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Compare both reports.'}, parts[0]]}, call,
        ]})
        self.assertEqual(created.status_code, 200, created.text[:1200])
        conversation = created.json()['id']
        policy = [{'type': 'compaction'}]
        output = {'type': 'function_call_output', 'call_id': 'report', 'output': [
            {'type': 'input_text', 'text': 'Report notes. ' + 'x' * 155000}, parts[1],
        ]}
        self.provider.answers = ['{"summary":"Early report notes."}', '{"summary":"Two reports available."}', 'Compared.']
        response = self.continue_window([], [output], conversation=conversation, store=False, context_management=policy)
        self.assertEqual(response.status_code, 200, response.text[:1200])
        checkpoint = response.json()['output'][0]
        self.assertEqual(checkpoint['type'], 'compaction')
        self.assertLess(len(checkpoint['encrypted_content']), 10000)
        self.assertEqual([item['data'] for item in self.provider.calls[-1]['images']], files)

        self.provider.answers = ['Compared again.']
        continued = self.continue_window([], [{'role': 'user', 'content': 'Read both again.'}],
                                         conversation=conversation, store=False, context_management=policy)
        self.assertEqual(continued.status_code, 200, continued.text[:1200])
        self.assertEqual(len(self.provider.calls), 4)
        self.assertEqual([item['data'] for item in self.provider.calls[-1]['images']], files)

    def test_trigger_applies_current_effort_and_stores_a_resumable_checkpoint(self):
        settings = {'type': 'configuration_update', 'reasoning': {'effort': 'high'},
                    'text': {'format': {'type': 'json_object'}}}
        self.provider.answers = ['{"value":42}']
        first = self.continue_window([], [{'role': 'user', 'content': 'Remember violet.'}, settings]).json()
        result = self.continue_window([], [{'type': 'compaction_trigger'}],
                                      previous_response_id=first['id'], reasoning={'effort': 'low'})
        self.assertEqual(result.status_code, 200, result.text)
        compacted = result.json()
        self.assertEqual(compacted['object'], 'response')
        self.assertEqual([item['type'] for item in compacted['output']], ['compaction'])
        self.assertEqual(self.provider.calls[-1]['reasoning_effort'], 'high')
        self.assertIn('"required": ["summary"]', self.provider.calls[-1]['instruction'])

        self.provider.answers = ['Recalled violet.', '{"value":42}']
        plain = self.continue_window([], [{'role': 'user', 'content': 'Continue in prose.'}],
                                     previous_response_id=compacted['id'], reasoning={'effort': 'low'})
        self.assertEqual(plain.status_code, 200, plain.text)
        self.assertEqual(self.provider.calls[-1]['reasoning_effort'], 'low')
        self.assertIn('Observed fact: violet.', self.provider.calls[-1]['prompt'])
        self.assertNotIn('OUTPUT FORMAT:', self.provider.calls[-1]['instruction'])
        manual = self.continue_window(compacted['output'], [settings, {'role': 'user', 'content': 'Continue as JSON.'}],
                                      store=False)
        self.assertEqual(manual.status_code, 200, manual.text)
        self.assertEqual(self.provider.calls[-1]['reasoning_effort'], 'high')
        self.assertIn('OUTPUT FORMAT:', self.provider.calls[-1]['instruction'])
        self.assertNotIn('Observed fact:', result.text)
        inputs = self.client.get(f"/v1/responses/{compacted['id']}/input_items", headers=self.headers,
                                 params={'order': 'asc'}).json()['data']
        self.assertEqual(inputs[-1]['type'], 'compaction_trigger')

    def test_streamed_background_trigger_replays_opaque_item_as_terminal_output(self):
        pending = self.continue_window([], [{'role': 'user', 'content': 'Remember violet.'},
                                           {'type': 'compaction_trigger'}],
                                       stream=True, background=True)
        self.assertEqual(pending.status_code, 200, pending.text)
        events = [json.loads(line[6:]) for line in pending.text.splitlines() if line.startswith('data: ')]
        compacted = next(item['response'] for item in events if item['type'] == 'response.completed')
        self.assertEqual(len(compacted['output']), 1)
        self.assertEqual(compacted['output'][0]['type'], 'compaction')
        self.assertTrue(any(event['type'] == 'response.output_item.done' for event in events))
        self.assertFalse(any(event['type'] == 'response.output_text.delta' for event in events))
        replay = self.client.get('/v1/responses/' + compacted['id'], headers=self.headers,
                                 params={'stream': 'true'})
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual([json.loads(line[6:]) for line in replay.text.splitlines() if line.startswith('data: ')],
                         events)

    def test_trigger_must_be_final_and_cannot_mutate_a_conversation(self):
        trigger = {'type': 'compaction_trigger'}
        user = {'role': 'user', 'content': 'Remember violet.'}
        invalid = self.continue_window([], [trigger, user])
        self.assertEqual(invalid.status_code, 400, invalid.text)
        self.assertEqual(invalid.json()['error']['param'], 'input.0')
        identity = self.client.post('/v1/conversations', headers=self.headers, json={}).json()['id']
        rejected = self.continue_window([], [user, trigger], conversation=identity)
        self.assertEqual(rejected.status_code, 400, rejected.text)
        self.assertEqual(rejected.json()['error']['param'], 'conversation')
        self.assertEqual(self.provider.calls, [])

    def test_trigger_budgets_the_summary_prompt_without_the_original_output_schema(self):
        text = {'format': {'type': 'json_schema', 'name': 'huge', 'schema': {
            'type': 'object', 'description': 'x' * QUERY_TEXT_LIMIT,
        }}}
        source = [{'role': 'user', 'content': 'Remember violet.'}]
        normal = self.continue_window([], source, text=text)
        self.assertEqual(normal.status_code, 400, normal.text)
        self.assertEqual(normal.json()['error']['code'], 'context_length_exceeded')
        self.assertEqual(self.provider.calls, [])

        compacted = self.continue_window([], [*source, {'type': 'compaction_trigger'}], text=text, store=False)
        self.assertEqual(compacted.status_code, 200, compacted.text)
        self.assertEqual([item['type'] for item in compacted.json()['output']], ['compaction'])
        self.assertIn('Remember violet.', self.provider.calls[0]['prompt'])
        self.assertNotIn('x' * 100, self.provider.calls[0]['instruction'])

    def test_trigger_still_rejects_an_oversize_summary_transcript(self):
        response = self.continue_window([], [
            {'role': 'user', 'content': 'x' * QUERY_TEXT_LIMIT}, {'type': 'compaction_trigger'},
        ])
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['error']['code'], 'context_length_exceeded')
        self.assertEqual(self.provider.calls, [])

    def test_oversize_text_history_compacts_in_order_with_bounded_native_requests(self):
        source = [
            {'role': 'user', 'content': 'Keep the warehouse facts.'},
            {'role': 'assistant', 'content': 'Prior warehouse record. ' + '📚' * 40000},
            {'role': 'assistant', 'content': 'Latest warehouse correction. ' + 'x' * 90000},
        ]
        for inline in (False, True):
            with self.subTest(inline=inline):
                previous_summary = '📚' * 12000
                final_summary = 'Latest warehouse fact: violet.'
                self.provider.calls.clear()
                self.provider.answers = [json.dumps({'summary': previous_summary}), json.dumps({'summary': final_summary})]
                if inline:
                    result = self.continue_window([], [*source, {'type': 'compaction_trigger'}], store=False)
                else:
                    result = self.compact(source)
                self.assertEqual(result.status_code, 200, result.text)
                checkpoint = result.json()
                first, second = self.provider.calls
                self.assertIn('Prior warehouse record.', first['prompt'])
                self.assertNotIn('Latest warehouse correction.', first['prompt'])
                self.assertIn('Latest warehouse correction.', second['prompt'])
                self.assertIn(previous_summary, second['prompt'])
                self.assertTrue(all(utf16_length(call['prompt'] + call['instruction']) <= QUERY_TEXT_LIMIT
                                    for call in (first, second)))
                self.assertEqual(checkpoint['usage']['token_count_scope'],
                                 'gateway_text_all_compaction_invocations_excluding_media_and_hidden_tokens')
                self.provider.answers = ['Recalled violet.']
                reply = self.continue_window(checkpoint['output'], [{'role': 'user', 'content': 'Continue.'}], store=False)
                self.assertEqual(reply.status_code, 200, reply.text)
                prompt = self.provider.calls[-1]['prompt']
                self.assertIn(final_summary, prompt)
                self.assertIn('Keep the warehouse facts.', prompt)
                self.assertNotIn('x' * 100, prompt)

    def test_single_oversize_tool_result_compacts_without_losing_bytes_or_reopening_call(self):
        report = 'Start of report\n' + '📚' * 80000 + '\nEnd of report.'
        call = {'type': 'function_call', 'call_id': 'report', 'name': 'load_report', 'arguments': '{}'}
        output = {'type': 'function_call_output', 'call_id': 'report', 'output': report}
        trigger = {'type': 'compaction_trigger'}
        self.provider.answers = ['{"summary":"Earlier report facts."}', '{"summary":"Final report facts."}']
        result = self.continue_window([], [
            {'role': 'user', 'content': 'Summarize the report.'}, call, output, trigger,
        ])
        self.assertEqual(result.status_code, 200, result.text)
        first, second = self.provider.calls
        self.assertIn('Start of report', first['prompt'])
        self.assertIn('End of report', second['prompt'])
        self.assertIn('Earlier report facts.', second['prompt'])
        fragments = []
        for attempt in (first, second):
            self.assertLessEqual(utf16_length(attempt['prompt'] + attempt['instruction']), QUERY_TEXT_LIMIT)
            fragment = re.search(r'BEGIN CHAT MESSAGE FRAGMENT (\d+\.\d+) ROLE TOOL \((\d+) UTF-8 bytes\)\n'
                                 r'([\s\S]*?)\nEND CHAT MESSAGE FRAGMENT \1', attempt['prompt'])
            self.assertIsNotNone(fragment)
            self.assertEqual(int(fragment[2]), len(fragment[3].encode('utf-8')))
            fragments.append(fragment[3])
        self.assertIn(report, ''.join(fragments))
        response = self.continue_window(result.json()['output'], [
            {'type': 'function_call_output', 'call_id': 'report', 'output': 'duplicate'},
        ])
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(len(self.provider.calls), 2)

    def test_explicit_compaction_rolls_long_text_then_inspects_attachments(self):
        data = b'Actual document fact: EAST_19\n'
        inputs = [
            {'role': 'user', 'content': [
                {'type': 'input_text', 'text': 'Retain the two warehouse values.'},
                {'type': 'input_file', 'filename': 'record.txt', 'file_url': 'https://example.com/record.txt'},
            ]},
            {'role': 'assistant', 'content': 'Earlier warehouse entry. ' + 'x' * 155000 + '\nVerified WEST_37.'},
        ]
        for inline in (False, True):
            with self.subTest(inline=inline), patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock,
                                                    return_value=data) as fetch:
                self.provider.calls.clear()
                self.provider.answers = ['{"summary":"Earlier warehouse entry."}', '{"summary":"West is WEST_37."}',
                                         '{"summary":"West is WEST_37 and East is EAST_19."}', 'Recalled both.']
                if inline:
                    result = self.continue_window([], [*inputs, {'type': 'compaction_trigger'}], store=False)
                else:
                    result = self.compact(inputs)
                self.assertEqual(result.status_code, 200, result.text[:1500])
                first, second, media = self.provider.calls
                self.assertFalse(first['images'] or second['images'])
                self.assertEqual(media['images'][0]['data'], data)
                self.assertIn('Earlier warehouse entry.', first['prompt'])
                self.assertIn('Verified WEST_37.', second['prompt'])
                self.assertIn('West is WEST_37.', media['prompt'])
                self.assertNotIn('x' * 100, media['prompt'])
                self.assertEqual(result.json()['usage']['token_count_scope'],
                                 'gateway_text_all_compaction_invocations_excluding_media_and_hidden_tokens')
                replay = self.continue_window(result.json()['output'], [{'role': 'user', 'content': 'Recall both values.'}])
                self.assertEqual(replay.status_code, 200, replay.text[:1500])
                self.assertIn('West is WEST_37 and East is EAST_19.', self.provider.calls[-1]['prompt'])
                self.assertEqual(self.provider.calls[-1]['images'][0]['data'], data)
                fetch.assert_awaited_once()

    def test_actual_sdk_compact_output_is_canonical_next_input_and_is_not_a_response_id(self):
        compacted = self.sdk.responses.compact(model='kingogpt', input=[
            {'role': 'user', 'content': 'Remember violet.'}, {'role': 'assistant', 'content': 'Stored violet.'}])
        self.assertEqual(compacted.object, 'response.compaction')
        self.assertEqual(compacted.output[0].role, 'user')
        ResponseCompactionItem.model_validate(compacted.output[-1].model_dump())
        self.provider.answers = ['Recalled violet.']
        response = self.sdk.responses.create(model='kingogpt', input=[*compacted.output, {'role': 'user', 'content': 'What was observed?'}])
        self.assertEqual(response.output_text, 'Recalled violet.')
        self.assertEqual(self.client.get('/v1/responses/' + compacted.id, headers=self.headers).status_code, 404)
        self.assertIn('Observed fact: violet.', self.provider.calls[-1]['prompt'])
        self.assertEqual(compacted.usage.token_count_source, 'estimated')

    def test_pending_async_identity_survives_restart_stored_continuation_and_duplicate_rejection(self):
        source = [{'role': 'user', 'content': 'Launch lookup.'},
                  {'type': 'function_call', 'call_id': 'original', 'name': 'lookup', 'arguments': '{}', 'async': True},
                  {'role': 'user', 'content': 'Continue independent work.'}]
        compacted = self.compact(source).json()
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted:
            self.provider.answers = ['Independent work.']
            first = restarted.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt',
                                      'input': [*compacted['output'], {'role': 'user', 'content': 'Still waiting.'}]})
            self.assertEqual(first.status_code, 200, first.text)
            self.provider.answers = ['Actual result accepted.']
            item = {'type': 'function_call_output', 'call_id': 'original', 'output': 'actual result'}
            final = restarted.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt',
                                      'previous_response_id': first.json()['id'], 'input': [item]})
            self.assertEqual(final.status_code, 200, final.text)
            before = len(self.provider.calls)
            duplicate = restarted.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt',
                                      'previous_response_id': final.json()['id'], 'input': [item]})
            self.assertEqual(duplicate.status_code, 400, duplicate.text)
            self.assertEqual(len(self.provider.calls), before)
            public = restarted.get('/v1/responses/' + final.json()['id'] + '/input_items', headers=self.headers).json()['data']
            self.assertTrue(any(i['type'] == 'compaction' for i in public))
            self.assertNotIn('Observed fact:', json.dumps(public))

    def test_sync_pending_requires_real_result_and_wrong_result_kind_fails(self):
        for kind in ['function_call', 'custom_tool_call']:
            with self.subTest(kind=kind):
                operation = {'type': kind, 'call_id': 'pending', 'name': 'lookup', 'async': False,
                             'input' if kind == 'custom_tool_call' else 'arguments': ' \traw\n' if kind == 'custom_tool_call' else '{}'}
                window = self.compact([{'role': 'user', 'content': 'Start.'}, operation]).json()['output']
                before = len(self.provider.calls)
                missing = self.continue_window(window, [{'role': 'user', 'content': 'Continue.'}])
                self.assertEqual(missing.status_code, 400, missing.text)
                wrong_kind = 'function_call_output' if kind == 'custom_tool_call' else 'custom_tool_call_output'
                wrong = self.continue_window(window, [{'type': wrong_kind, 'call_id': 'pending', 'output': 'wrong'}])
                self.assertEqual(wrong.status_code, 400, wrong.text)
                self.assertEqual(len(self.provider.calls), before)
                self.provider.answers = ['accepted']
                right_kind = 'custom_tool_call_output' if kind == 'custom_tool_call' else 'function_call_output'
                right = self.continue_window(window, [{'type': right_kind, 'call_id': 'pending', 'output': 'actual'}])
                self.assertEqual(right.status_code, 200, right.text)

    def test_consumed_results_cannot_be_reopened_after_compaction(self):
        source = [{'role': 'user', 'content': 'Done request.'},
                  {'type': 'function_call', 'call_id': 'done', 'name': 'lookup', 'arguments': '{}'},
                  {'type': 'function_call_output', 'call_id': 'done', 'output': 'observed violet'}]
        window = self.compact(source).json()['output']
        for tail in [[source[-1]], [source[1]]]:
            before = len(self.provider.calls)
            bad = self.continue_window(window, tail)
            self.assertEqual(bad.status_code, 400, bad.text)
            self.assertEqual(len(self.provider.calls), before)

    def test_sdk_python_async_alias_survives_compaction(self):
        for kind in ['function_call', 'custom_tool_call']:
            with self.subTest(kind=kind):
                call = {'type': kind, 'call_id': 'python-alias', 'name': 'lookup', 'async_': True,
                        'arguments' if kind == 'function_call' else 'input': '{}'}
                window = self.compact([{'role': 'user', 'content': 'Launch.'}, call]).json()['output']
                self.provider.answers = ['Independent work.']
                result = self.continue_window(window, [{'role': 'user', 'content': 'Work independently.'}])
                self.assertEqual(result.status_code, 200, result.text)

    def test_direct_sdk_async_alias_replay_is_canonicalized(self):
        call = {'type': 'function_call', 'call_id': 'python-alias', 'name': 'lookup',
                'arguments': '{}', 'async_': True}
        self.provider.answers = ['Independent work.']
        response = self.client.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt',
                  'input': [{'role': 'user', 'content': 'Launch.'}, call,
                            {'role': 'user', 'content': 'Work independently.'}]})
        self.assertEqual(response.status_code, 200, response.text)
        items = self.client.get('/v1/responses/' + response.json()['id'] + '/input_items', headers=self.headers).json()['data']
        normalized = next(i for i in items if i['type'] == 'function_call')
        self.assertIs(normalized['async'], True)
        self.assertNotIn('async_', normalized)

    def test_python_async_alias_rejects_bad_types_conflicts_and_results_before_inference(self):
        cases = [{'async_': v} for v in [None, 1, 'true', [], {}]]
        cases += [{'async': True, 'async_': False}, {'async': False, 'async_': True},
                  {'async': 1, 'async_': True}]
        for options in cases:
            with self.subTest(options=options):
                before = len(self.provider.calls)
                response = self.compact([{'role': 'user', 'content': 'Launch.'},
                    {'type': 'function_call', 'call_id': 'alias', 'name': 'lookup', 'arguments': '{}', **options}])
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(len(self.provider.calls), before)
        bad_result = self.compact([{'role': 'user', 'content': 'Launch.'},
            {'type': 'function_call', 'call_id': 'alias', 'name': 'lookup', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'alias', 'output': 'result', 'async_': False}])
        self.assertEqual(bad_result.status_code, 400, bad_result.text)
        self.assertFalse((self.root / 'responses.sqlite3.compaction.key').exists())

    def test_foreign_and_modified_checkpoints_fail_before_media_or_model(self):
        window = self.compact().json()['output']
        before = len(self.provider.calls)
        image = {'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://example.com/image.png'}]}
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as fetch:
            foreign = self.client.post('/v1/responses', headers={'Authorization': 'Bearer owner-two'},
                                       json={'model': 'kingogpt', 'input': [*window, image]})
            self.assertEqual(foreign.status_code, 400, foreign.text)
            changed = deepcopy(window)
            changed[0]['content'][0]['text'] = 'modified history'
            modified = self.continue_window(changed, [image])
            self.assertEqual(modified.status_code, 400, modified.text)
            fetch.assert_not_awaited()
        self.assertEqual(len(self.provider.calls), before)

    def test_invalid_compact_controls_fail_without_key_download_or_inference(self):
        image = [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://example.com/image.png'}]}]
        for extra in [{'stream': False}, {'store': False}, {'temperature': 0}, {'instructions': 3}, {'max_output_tokens': 2}]:
            with self.subTest(extra=extra), patch('kingogpt.media.download_image', new_callable=AsyncMock) as fetch:
                result = self.compact(image, **extra)
                self.assertEqual(result.status_code, 400, result.text)
                fetch.assert_not_awaited()
        self.assertFalse((self.root / 'responses.sqlite3.compaction.key').exists())
        self.assertEqual(self.provider.calls, [])

    def test_request_compaction_guidance_does_not_become_inherited_instructions(self):
        window = self.compact([{'role': 'system', 'content': 'PERSISTED_SYSTEM_SENTINEL'},
                               {'role': 'user', 'content': 'Remember violet.'}],
                              instructions='COMPACT_ONLY_SENTINEL').json()['output']
        self.assertIn('COMPACT_ONLY_SENTINEL', self.provider.calls[-1]['instruction'])
        self.provider.answers = ['Recalled.']
        result = self.continue_window(window, [{'role': 'user', 'content': 'Continue.'}])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn('PERSISTED_SYSTEM_SENTINEL', self.provider.calls[-1]['instruction'])
        self.assertNotIn('COMPACT_ONLY_SENTINEL', self.provider.calls[-1]['instruction'])
        self.assertNotIn('COMPACT_ONLY_SENTINEL', self.provider.calls[-1]['prompt'])

    def test_uploaded_image_is_snapshotted_before_original_upload_deletion(self):
        upload = self.client.post('/v1/files', headers=self.headers, data={'purpose': 'user_data'},
                                  files={'file': ('fixture.png', PNG, 'image/png')})
        self.assertEqual(upload.status_code, 200, upload.text)
        identity = upload.json()['id']
        compacted = self.compact([{'role': 'user', 'content': [
            {'type': 'input_text', 'text': 'Remember the supplied image.'}, {'type': 'input_image', 'file_id': identity}]}])
        self.assertEqual(compacted.status_code, 200, compacted.text)
        self.assertEqual(self.client.delete('/v1/files/' + identity, headers=self.headers).status_code, 200)
        self.provider.answers = ['retained']
        result = self.continue_window(compacted.json()['output'], [{'role': 'user', 'content': 'Use the retained image.'}])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'], PNG)

    def test_compact_previous_response_and_bad_summary_leave_resource_state_consistent(self):
        self.provider.answers = ['original answer']
        first = self.client.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt', 'input': 'facts'}).json()
        self.provider.answers = [json.dumps({'summary': 'checkpoint'})]
        compacted = self.compact(previous_response_id=first['id'])
        self.assertEqual(compacted.status_code, 200, compacted.text)
        self.provider.answers = ['invalid JSON']
        bad = self.compact()
        self.assertEqual(bad.status_code, 502, bad.text)
        self.assertEqual(self.client.get('/v1/responses/' + first['id'], headers=self.headers).status_code, 200)

    def test_streaming_and_background_keep_opaque_public_inputs(self):
        window = self.compact().json()['output']
        for background in [False, True]:
            self.provider.answers = ['continued']
            response = self.continue_window(window, [{'role': 'user', 'content': 'Continue.'}],
                                            stream=True, background=background)
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
            completed = next(e['response'] for e in events if e['type'] == 'response.completed')
            items = self.client.get('/v1/responses/' + completed['id'] + '/input_items', headers=self.headers).json()['data']
            self.assertEqual(next(i for i in items if i['type'] == 'compaction'), window[-1])
            self.assertNotIn('Observed fact: violet.', json.dumps(items))

    def test_conversation_integration_rejects_before_inference_and_mutation(self):
        window = self.compact().json()['output']
        created = self.client.post('/v1/conversations', headers=self.headers, json={}).json()
        before = len(self.provider.calls)
        response = self.continue_window(window, [{'role': 'user', 'content': 'new input'}], conversation=created['id'])
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(len(self.provider.calls), before)
        items = self.client.get('/v1/conversations/' + created['id'] + '/items', headers=self.headers).json()['data']
        self.assertEqual(items, [])

    def test_uploaded_document_is_snapshotted_for_later_compaction_use(self):
        data = b'Literal file fact: VIOLET_42\n'
        upload = self.client.post('/v1/files', headers=self.headers, data={'purpose': 'user_data'},
                                  files={'file': ('record.txt', data, 'text/plain')}).json()
        source = [{'role': 'user', 'content': [{'type': 'input_file', 'file_id': upload['id']}]}]
        compacted = self.compact(source)
        self.assertEqual(compacted.status_code, 200, compacted.text)
        self.assertEqual(self.client.delete('/v1/files/' + upload['id'], headers=self.headers).status_code, 200)
        self.provider.answers = [json.dumps({'summary': 'Retained file fact: VIOLET_42'})]
        repeated = self.compact(compacted.json()['output'])
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(self.provider.calls[-1]['images'][0]['data'], data)

    def test_key_permission_failure_is_safe_server_error_before_inference(self):
        window = self.compact().json()['output']
        key = self.root / 'responses.sqlite3.compaction.key'
        key.chmod(0o644)
        before = len(self.provider.calls)
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted:
            response = restarted.post('/v1/responses', headers=self.headers, json={'model': 'kingogpt',
                                        'input': [*window, {'role': 'user', 'content': 'continue'}]})
            self.assertEqual(response.status_code, 503, response.text)
            self.assertEqual(response.json()['error']['type'], 'server_error')
            self.assertNotIn(str(key), response.text)
        self.assertEqual(len(self.provider.calls), before)
