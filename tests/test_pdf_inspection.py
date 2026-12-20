"""Equivalent document inputs must retain native policy and pre-stream bounds."""
import asyncio
import copy
import re
import unittest
from unittest.mock import AsyncMock, patch

from kingogpt import openai_server as api
from kingogpt.limits import QUERY_TEXT_LIMIT, utf16_length
import test_file_inputs
from test_file_inputs import PDF_BYTES, CSV_BYTES, file_part


# Use the established fixture setup without duplicating its test suite.
class PdfInspectionPolicyTests(unittest.TestCase):
    setUp = test_file_inputs.FileInputTests.setUp
    response = test_file_inputs.FileInputTests.response

    def test_pdf_instructions_match_inline_upload_and_extensionless_url(self):
        uploaded = self.client.post('/v1/files', data={'purpose': 'user_data'},
                                    files={'file': ('report.pdf', PDF_BYTES, 'application/pdf')})
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        sources = [file_part(), {'type': 'input_file', 'file_id': uploaded.json()['id']},
                   {'type': 'input_file', 'file_url': 'https://example.com/download'}]
        instructions = []
        for part in sources:
            with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=PDF_BYTES):
                response = self.response([part], store=False)
            self.assertEqual(response.status_code, 200, response.text)
            _, instruction, attachments = self.provider.calls[-1]
            self.assertEqual(attachments[0]['data'], PDF_BYTES)
            instructions.append(instruction)
        self.assertEqual(instructions[0], instructions[1])
        self.assertEqual(instructions[0], instructions[2])

    def test_remote_csv_keeps_same_policy_as_inline_csv(self):
        inline = self.response([file_part(CSV_BYTES, 'text/csv', 'records.csv')], store=False)
        self.assertEqual(inline.status_code, 200, inline.text)
        instruction = self.provider.calls[-1][1]
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=CSV_BYTES):
            remote = self.response([{'type': 'input_file', 'file_url': 'https://example.com/records.csv'}], store=False)
        self.assertEqual(remote.status_code, 200, remote.text)
        self.assertEqual(self.provider.calls[-1][1], instruction)
        self.assertEqual(self.provider.calls[-1][2][0]['data'], CSV_BYTES)

    def test_resolving_inline_pdf_twice_does_not_duplicate_native_policy(self):
        chat = api._responses_to_chat_request({'model': 'kingogpt', 'input': [{'role': 'user', 'content': [file_part()]}]})
        prepared = api._prepare_chat_request(chat, self.settings, response_input=True)
        before = copy.deepcopy({k: prepared[k] for k in ['instruction', 'usage_prompt', 'prompt']})
        async def resolve_twice():
            for _ in range(2):
                await api._resolve_request_images(prepared, asyncio.Semaphore(1), response_input=True)
        asyncio.run(resolve_twice())
        self.assertEqual({k: prepared[k] for k in before}, before)

    def test_resolved_pdf_policy_overflow_fails_before_stream_or_inference(self):
        content = [{'type': 'input_text', 'text': 'x'},
                   {'type': 'input_file', 'file_url': 'https://example.com/download'}]
        body = {'model': 'kingogpt', 'input': [{'role': 'user', 'content': content}], 'stream': True, 'store': False}
        prepared = api._prepare_chat_request(api._responses_to_chat_request(body), self.settings, response_input=True)
        content[0]['text'] = 'x' * (QUERY_TEXT_LIMIT - utf16_length(prepared['usage_prompt']) + 1)
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=PDF_BYTES):
            response = self.client.post('/v1/responses', json=body)
        self.assertEqual(response.status_code, 400, response.text[:500])
        self.assertEqual(response.json()['error']['code'], 'context_length_exceeded')
        self.assertIn('application/json', response.headers['content-type'])
        self.assertEqual(self.provider.calls, [])

    def test_url_pdf_policy_survives_hosted_schema_discovery_without_refetch(self):
        from tests.test_hosted_search import decision, group
        answers = iter([decision(paths=['crm']), decision(key='sample')])

        def complete(prompt, instruction=None, on_chunk=None, *, images=None):
            self.provider.calls.append((prompt, instruction, images))
            key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
            return '<' + key + '>' + next(answers) + '</' + key + '>'

        self.provider.complete = complete
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=PDF_BYTES) as download:
            response = self.response([{'type': 'input_file', 'file_url': 'https://example.com/download'}],
                                     tools=[{'type': 'tool_search'}, group()], tool_choice='required', store=False)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item['type'] for item in response.json()['output']],
                         ['tool_search_call', 'tool_search_output', 'function_call'])
        self.assertEqual(len(self.provider.calls), 2)
        download.assert_awaited_once()
        for _, instruction, images in self.provider.calls:
            self.assertEqual(instruction.count(api.PDF_INSPECTION_INSTRUCTION), 1)
            self.assertEqual(images[0]['data'], PDF_BYTES)
