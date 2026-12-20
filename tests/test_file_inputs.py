"""Document transport is data-only, bounded and persistent across API history."""
import base64
import copy
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from kingogpt.exceptions import FileInputError, ImageInputError
from kingogpt.file_inputs import PDF, file_bytes
from kingogpt.office_files import DOCX
from kingogpt.openai_server import ServerSettings, create_app
from test_media import URL
from office_fixtures import office_bytes

PDF_BYTES = b'%PDF-1.7\n% synthetic transport fixture\n%%EOF'
CSV_BYTES = b'item,units\na,207\nb,418\n'


def file_part(data=PDF_BYTES, mime=PDF, filename='report.pdf'):
    return {'type': 'input_file', 'filename': filename, 'file_data': 'data:' + mime + ';base64,' + base64.b64encode(data).decode()}


class Provider:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt, instruction, images))
        key = re.findall(r'<(final_[0-9a-f]{32})>', prompt + (instruction or ''))[-1]
        raw = f'<{key}>file inspected</{key}>'
        if on_chunk:
            on_chunk(raw)
        return raw


class FileInputTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / 'responses.db'
        self.settings = ServerSettings(response_store_path=self.path)
        self.provider = Provider()
        self.client = self.enterContext(TestClient(create_app(settings=self.settings, provider=self.provider)))

    def response(self, parts, **extra):
        return self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': [{'role': 'user', 'content': parts}], **extra})

    def test_both_api_pdf_shapes_and_streams_use_native_framing_and_real_bytes(self):
        part = file_part()
        for endpoint in ('chat/completions', 'responses'):
            for stream in (False, True):
                with self.subTest(endpoint=endpoint, stream=stream):
                    content = part if endpoint == 'responses' else {'type': 'file', 'file': {k: v for k, v in part.items() if k != 'type'}}
                    field = 'input' if endpoint == 'responses' else 'messages'
                    response = self.client.post('/v1/' + endpoint, json={'model': 'kingogpt', field: [{'role': 'user', 'content': [content]}], 'stream': stream, 'store': False})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn('file inspected', response.text)
                    self.assertNotIn('final_', response.text)
                    prompt, instruction, attachments = self.provider.calls[-1]
                    self.assertIn('[File attachment: file-1.pdf]', prompt)
                    self.assertIn('Caller filename: "report.pdf"', prompt)
                    self.assertNotIn('base64', prompt)
                    self.assertIn('supplied documents and images', instruction)
                    self.assertEqual(attachments[0]['data'], PDF_BYTES)
                    self.assertEqual(attachments[0]['mime'], PDF)
        self.assertFalse(self.path.exists())

    def test_raw_base64_and_mime_without_filename_are_supported(self):
        parts = [{'type': 'input_file', 'filename': 'report', 'file_data': base64.b64encode(PDF_BYTES).decode()}, file_part(CSV_BYTES, 'text/csv', 'records.csv')]
        parts[1].pop('filename')
        response = self.response(parts, store=False)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([a['mime'] for a in self.provider.calls[-1][2]], [PDF, 'text/csv'])

    def test_data_filename_mime_and_utf8_validation(self):
        self.assertEqual(file_bytes(b'hello', 1, filename='notes.md')['mime'], 'text/markdown')
        self.assertEqual(file_bytes(office_bytes(), 1, filename='report.docx')['mime'], DOCX)
        with self.assertRaises(FileInputError):
            file_bytes(b'PK\x03\x04fixture', 1, filename='report.docx')
        for data, options in [(b'\x00bad', {}), (b'not a PDF', {'filename': 'report.pdf'}),
                              (PDF_BYTES, {'filename': 'report.csv'}), (PDF_BYTES, {'declared_mime': 'text/plain'}),
                              (CSV_BYTES, {'filename': 'bad.exe'}), (b'', {})]:
            with self.subTest(data=data, options=options), self.assertRaises(FileInputError):
                file_bytes(data, 1, **options)

    def test_invalid_file_parts_fail_before_download_inference_or_storage(self):
        invalid = [
            {'type': 'input_file', 'file_id': ''},
            {'type': 'input_file', 'file_data': '%%%bad'},
            {**file_part(), 'file_url': 'https://example.com/report.pdf'},
            {**file_part(), 'filename': '../report.pdf'},
            {**file_part(), 'filename': 'bad\r\n.pdf'},
            {**file_part(), 'detail': 'original'},
            {'type': 'input_file', 'file_url': 'http://127.0.0.1/private.pdf'},
            {'type': 'input_file', 'file_url': 'https://example.com/a', 'filename': 'bad.exe'},
        ]
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            for part in invalid:
                with self.subTest(part=part):
                    response = self.response([part], stream=True)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json()['error']['param'], 'input.0.content.0')
                    self.assertEqual(response.json()['error']['code'], 'invalid_file')
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_chat_rejects_nonpdf_url_and_tool_file_content(self):
        for fields in ({k: v for k, v in file_part(CSV_BYTES, 'text/csv', 'a.csv').items() if k != 'type'},
                       {'file_url': 'https://example.com/report.pdf'}, {'file_id': 'file-unknown'}):
            response = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': [{'role': 'user', 'content': [{'type': 'file', 'file': fields}]}]})
            self.assertEqual(response.status_code, 400)
        messages = [{'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call-pdf', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}]},
                    {'role': 'tool', 'tool_call_id': 'call-pdf', 'content': [{'type': 'file', 'file': {'file_data': file_part()['file_data']}}]}]
        response = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': messages})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.provider.calls, [])

    def test_files_and_images_share_total_bytes_but_have_separate_count_limits(self):
        image = {'type': 'input_image', 'image_url': URL}
        parts = [file_part()] * 8 + [image] * 16
        response = self.response(parts, store=False)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.provider.calls[-1][2]), 24)
        self.provider.calls.clear()
        for extra in (file_part(), image):
            self.assertEqual(self.response([*parts, extra], store=False).status_code, 400)
        with patch('kingogpt.media.MAX_IMAGE_BYTES', len(PDF_BYTES) + 1):
            self.assertEqual(self.response([file_part(), image], store=False).status_code, 400)
        self.assertEqual(self.provider.calls, [])

    def test_bad_options_and_unknown_tool_calls_cannot_download_files(self):
        part = {'type': 'input_file', 'file_url': 'https://example.com/report.pdf'}
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            response = self.response([part], temperature=0)
            self.assertEqual(response.status_code, 400)
            response = self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': [{'type': 'function_call_output', 'call_id': 'unknown', 'output': [part]}]})
            self.assertEqual(response.status_code, 400)
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])

    def test_url_file_errors_are_safe_file_errors_before_streaming(self):
        with patch('kingogpt.file_inputs.download_image', new=AsyncMock(side_effect=ImageInputError('Image download failed (HTTP 403).'))):
            response = self.response([{'type': 'input_file', 'file_url': 'https://example.com/private.pdf?secret=private-value'}], stream=True)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['code'], 'invalid_file')
        self.assertNotIn('private-value', response.text)
        self.assertIn('File download', response.text)
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_stored_user_and_tool_url_files_snapshot_and_continue_after_restart(self):
        source = [{'role': 'user', 'content': [{'type': 'input_file', 'file_url': 'https://example.com/report.pdf'}]},
                  {'type': 'function_call', 'call_id': 'capture-1', 'name': 'capture', 'arguments': '{}'},
                  {'type': 'function_call_output', 'call_id': 'capture-1', 'output': [{'type': 'input_text', 'text': 'tool document'}, {'type': 'input_file', 'file_url': 'https://example.com/data.csv', 'detail': 'low'}, {'type': 'input_image', 'image_url': URL}]}]
        original = copy.deepcopy(source)
        async def fetch(url, *args, **kwargs):
            return PDF_BYTES if url.endswith('.pdf') else CSV_BYTES
        with patch('kingogpt.file_inputs.download_image', new=AsyncMock(side_effect=fetch)) as download:
            first = self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': source})
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(download.await_count, 2)
        self.assertEqual(source, original)
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted, patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as refetch:
            items = restarted.get('/v1/responses/' + first.json()['id'] + '/input_items', params={'order': 'asc'}).json()['data']
            self.assertNotIn('file_url', items[0]['content'][0])
            self.assertEqual(base64.b64decode(items[0]['content'][0]['file_data'].split(',', 1)[1]), PDF_BYTES)
            self.assertEqual(base64.b64decode(items[2]['output'][1]['file_data'].split(',', 1)[1]), CSV_BYTES)
            self.assertEqual(items[2]['output'][1]['detail'], 'low')
            child = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': first.json()['id'], 'input': 'Read the original documents again.', 'store': False})
            self.assertEqual(child.status_code, 200, child.text)
            refetch.assert_not_awaited()
        self.assertEqual([a['mime'] for a in self.provider.calls[-1][2]], [PDF, 'text/csv', 'image/png'])

    def test_duplicate_file_urls_download_once_and_still_count_toward_bytes(self):
        part = {'type': 'input_file', 'file_url': 'https://example.com/report.pdf'}
        with patch('kingogpt.file_inputs.download_image', new=AsyncMock(return_value=PDF_BYTES)) as download:
            response = self.response([part, part], store=False)
        self.assertEqual(response.status_code, 200, response.text)
        download.assert_awaited_once()
        self.provider.calls.clear()
        with patch('kingogpt.media.MAX_IMAGE_BYTES', len(PDF_BYTES) + 1), patch('kingogpt.file_inputs.download_image', new=AsyncMock(return_value=PDF_BYTES)) as download:
            response = self.response([part, part], store=False)
        self.assertEqual(response.status_code, 400)
        download.assert_awaited_once()
        self.assertEqual(self.provider.calls, [])

    def test_explicit_legacy_and_text_only_modes_do_not_claim_document_support(self):
        for mode in ('chat', 'playground'):
            with TestClient(create_app(settings=ServerSettings(upstream_mode=mode), provider=self.provider)) as client:
                response = client.post('/v1/responses', json={'model': 'kingogpt', 'input': [{'role': 'user', 'content': [file_part()]}], 'store': False})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()['error']['code'], 'unsupported_parameter')
        self.assertEqual(self.provider.calls, [])


if __name__ == '__main__':
    unittest.main()
