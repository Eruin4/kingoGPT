"""A native decision can copy only an explicitly selected caller text part."""
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest

from fastapi.testclient import TestClient
from openai import OpenAI

from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.tool_protocol import ToolProtocolError, parse_decision
from test_file_inputs import file_part
from test_media import URL

TEXT = '  서울😀\\n\n<!-- literal -->\r\n '
TOOL = {'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object', 'properties': {}}}}


def decision(ref):
    return json.dumps({'tools': [], 'operation': 'finish', 'answer_reference': ref}, ensure_ascii=False)


def parts(kind='text'):
    return [{'type': kind, 'text': 'first'}, {'type': kind, 'text': json.dumps({'content': TEXT}, ensure_ascii=False)},
            {'type': kind, 'text': ''}]


def chat_messages(content):
    return [{'role': 'user', 'content': 'Copy the content value exactly, including its final whitespace.'},
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_fixture', 'type': 'function',
                'function': {'name': 'read', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': content}]


def response_items(content):
    return [{'role': 'user', 'content': 'Copy the content value exactly, including its final whitespace.'},
            {'type': 'function_call', 'name': 'read', 'call_id': 'call_fixture', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'call_fixture', 'output': content}]


class Provider:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt, instruction, images))
        keys = re.findall(r'<(final_[0-9a-f]{32})>', prompt)
        raw = f'<{keys[-1]}>{self.answer}</{keys[-1]}>' if keys else self.answer
        if on_chunk:
            on_chunk(raw)
        return raw


class ArrayReferenceParserTests(unittest.TestCase):
    def parse(self, ref, source):
        return parse_decision(decision(ref), [TOOL], answer_sources=source)

    def test_exact_part_and_json_leaf_preserve_unicode_whitespace_and_empty_text(self):
        for kind in ('text', 'input_text', 'output_text'):
            original = chat_messages(parts(kind))
            snapshot = copy.deepcopy(original)
            self.assertEqual(self.parse({'call_id': 'call_fixture', 'part_index': 1,
                                         'json_path': ['content']}, original)['content'], TEXT)
            self.assertEqual(self.parse({'call_id': 'call_fixture', 'part_index': 2}, original)['content'], '')
            self.assertEqual(self.parse({'call_id': 'call_fixture', 'part_index': 0}, original)['content'], 'first')
            self.assertEqual(original, snapshot)

    def test_array_requires_an_explicit_valid_text_part_index(self):
        sources = chat_messages(parts())
        bad = [{'call_id': 'call_fixture'}, {'call_id': 'call_fixture', 'part_index': -1},
               {'call_id': 'call_fixture', 'part_index': True}, {'call_id': 'call_fixture', 'part_index': 1.0},
               {'call_id': 'call_fixture', 'part_index': 3}, {'call_id': 'call_fixture', 'part_index': '1'},
               {'call_id': 'call_fixture', 'part_index': 1, 'json_path': ['missing']},
               {'call_id': 'call_fixture', 'part_index': 1, 'command': 'unsafe'}]
        for ref in bad:
            with self.subTest(ref=ref), self.assertRaises(ToolProtocolError):
                self.parse(ref, sources)
        with self.assertRaises(ToolProtocolError):
            self.parse({'call_id': 'call_fixture', 'part_index': 0}, chat_messages('raw string'))

    def test_non_text_and_duplicate_sources_cannot_be_selected(self):
        content = [{'type': 'input_image', 'image_url': URL}, file_part(), {'type': 'input_text', 'text': TEXT}]
        sources = chat_messages(content)
        for index in (0, 1):
            with self.subTest(index=index), self.assertRaises(ToolProtocolError):
                self.parse({'call_id': 'call_fixture', 'part_index': index}, sources)
        with self.assertRaises(ToolProtocolError):
            self.parse({'call_id': 'call_fixture', 'part_index': 2}, sources + [sources[-1]])

    def test_invalid_json_or_unicode_in_selected_part_fails_closed(self):
        for text in ('{"content":NaN}', '{"content":"a","content":"b"}', '{"content":"\\ud800"}', '\ud800'):
            with self.subTest(text=repr(text)), self.assertRaises(ToolProtocolError):
                sources = chat_messages([{'type': 'text', 'text': text}])
                ref = {'call_id': 'call_fixture', 'part_index': 0}
                if text != '\ud800':
                    ref['json_path'] = ['content']
                self.parse(ref, sources)


class ArrayReferenceAPITests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ref = {'call_id': 'call_fixture', 'part_index': 1, 'json_path': ['content']}
        self.provider = Provider(decision(self.ref))
        settings = ServerSettings(response_store_path=root / 'responses.sqlite3', upstream_mode='auto',
                                  antislop_mode='off', tool_attempts=1)
        self.http = self.enterContext(TestClient(create_app(settings=settings, provider=self.provider),
                                                 headers={'Authorization': 'Bearer fixture'}))
        self.sdk = OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=self.http,
                          max_retries=0, _strict_response_validation=True)

    def test_sdk_chat_and_responses_copy_exact_text_and_store_only_public_output(self):
        for mode in ('chat', 'responses'):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    if mode == 'chat':
                        result = self.sdk.chat.completions.create(model='kingogpt', messages=chat_messages(parts()),
                                                                  tools=[TOOL], stream=stream, store=True)
                        if stream:
                            chunks = list(result)
                            content = ''.join(chunk.choices[0].delta.content or '' for chunk in chunks if chunk.choices)
                            rid = chunks[0].id
                        else:
                            content, rid = result.choices[0].message.content, result.id
                        saved = self.http.get('/v1/chat/completions/' + rid).json()
                        stored_text = saved['choices'][0]['message']['content']
                    else:
                        result = self.sdk.responses.create(model='kingogpt', input=response_items(parts('input_text')),
                            tools=[{'type': 'function', **TOOL['function']}], stream=stream, store=True)
                        if stream:
                            chunks = list(result)
                            content = ''.join(event.delta for event in chunks if event.type == 'response.output_text.delta')
                            final = next(event.response for event in chunks if event.type == 'response.completed')
                            rid = final.id
                        else:
                            content, rid = result.output_text, result.id
                        saved = self.http.get('/v1/responses/' + rid).json()
                        stored_text = saved['output'][0]['content'][0]['text']
                    self.assertEqual(content, TEXT)
                    self.assertEqual(stored_text, TEXT)
                    self.assertNotIn('answer_reference', json.dumps(saved, ensure_ascii=False))
                    prompt = self.provider.calls[-1][0]
                    self.assertIn('part_index', prompt)
                    self.assertIn('call_fixture', prompt)

    def test_stored_responses_continuation_keeps_original_text_parts_selectable(self):
        tool = {'type': 'function', **TOOL['function']}
        first = self.sdk.responses.create(model='kingogpt', input=response_items(parts('input_text')),
                                          tools=[tool], store=True)
        second = self.sdk.responses.create(model='kingogpt', previous_response_id=first.id,
                                           input='Repeat the exact selected value.', tools=[tool], store=False)
        self.assertEqual(first.output_text, TEXT)
        self.assertEqual(second.output_text, TEXT)
        items = self.http.get('/v1/responses/' + first.id + '/input_items', params={'order': 'asc'}).json()['data']
        self.assertEqual(items[-1]['output'], parts('input_text'))

    def test_empty_selected_text_is_not_replaced_or_invented(self):
        self.provider.answer = decision({'call_id': 'call_fixture', 'part_index': 2})
        for mode in ('chat', 'responses'):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    if mode == 'chat':
                        result = self.sdk.chat.completions.create(model='kingogpt', messages=chat_messages(parts()),
                                                                  tools=[TOOL], stream=stream, store=False)
                        content = (''.join(chunk.choices[0].delta.content or '' for chunk in result if chunk.choices)
                                   if stream else result.choices[0].message.content)
                    else:
                        result = self.sdk.responses.create(model='kingogpt', input=response_items(parts('input_text')),
                            tools=[{'type': 'function', **TOOL['function']}], stream=stream, store=False)
                        content = (''.join(event.delta for event in result if event.type == 'response.output_text.delta')
                                   if stream else result.output_text)
                    self.assertEqual(content, '')

    def test_image_and_file_placeholders_cannot_be_returned_as_caller_text(self):
        content = [{'type': 'input_text', 'text': TEXT}, {'type': 'input_image', 'image_url': URL}, file_part()]
        tool = {'type': 'function', **TOOL['function']}
        for index in (1, 2):
            with self.subTest(index=index):
                self.provider.answer = decision({'call_id': 'call_fixture', 'part_index': index})
                response = self.http.post('/v1/responses', json={'model': 'kingogpt', 'input': response_items(content),
                    'tools': [tool], 'store': False})
                self.assertEqual(response.status_code, 502, response.text)
                self.assertNotIn('[Image attachment:', response.text)
                self.assertNotIn('[File attachment:', response.text)
                self.assertNotIn(URL, response.text)
        self.provider.answer = decision({'call_id': 'call_fixture', 'part_index': 0})
        accepted = self.http.post('/v1/responses', json={'model': 'kingogpt', 'input': response_items(content),
            'tools': [tool], 'store': False})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()['output'][0]['content'][0]['text'], TEXT)
        prompt = self.provider.calls[-1][0]
        self.assertNotIn(URL, prompt)
        self.assertNotIn('base64', prompt)

    def test_non_text_only_output_does_not_advertise_a_copyable_part(self):
        self.provider.answer = decision({'call_id': 'call_fixture', 'part_index': 0})
        response = self.http.post('/v1/responses', json={'model': 'kingogpt',
            'input': response_items([{'type': 'input_image', 'image_url': URL}]),
            'tools': [{'type': 'function', **TOOL['function']}], 'store': False})
        self.assertEqual(response.status_code, 502, response.text)
        self.assertNotIn('part_index', self.provider.calls[-1][0])

    def test_required_tool_choice_still_rejects_a_finish_reference(self):
        response = self.http.post('/v1/chat/completions', json={'model': 'kingogpt',
            'messages': chat_messages(parts()), 'tools': [TOOL], 'tool_choice': 'required'})
        self.assertEqual(response.status_code, 502, response.text)
