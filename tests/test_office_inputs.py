"""Identify real Office containers and preserve their opaque bytes end to end."""
import base64
from io import BytesIO
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
import warnings
import zipfile

from fastapi.testclient import TestClient

from kingogpt.exceptions import FileInputError
from kingogpt.file_inputs import file_bytes
from kingogpt.office_files import CONTENT_NAMESPACE, CONTENT_TYPES, OFFICE_TYPES
from kingogpt.openai_server import ServerSettings, create_app
from office_fixtures import office_bytes
from test_file_inputs import Provider, file_part


class OfficePackageTests(unittest.TestCase):
    def test_identification_uses_actual_package_without_filename_or_mime_hint(self):
        for extension, mime in OFFICE_TYPES.items():
            data = office_bytes(extension)
            for options in ({}, {'filename': 'report.' + extension}, {'declared_mime': mime}):
                with self.subTest(extension=extension, options=options):
                    result = file_bytes(data, 1, **options)
                    self.assertEqual((result['name'], result['mime'], result['data']), ('file-1.' + extension, mime, data))

    def test_mismatched_office_extension_and_mime_cannot_relabel_bytes(self):
        data = office_bytes('xlsx')
        for options in ({'filename': 'report.docx'}, {'filename': 'report.pptx'},
                        {'declared_mime': OFFICE_TYPES['docx']}, {'declared_mime': 'text/plain'}):
            with self.subTest(options=options), self.assertRaises(FileInputError):
                file_bytes(data, 1, **options)

    def test_plain_zip_truncated_and_ambiguous_packages_are_rejected(self):
        plain = BytesIO()
        with zipfile.ZipFile(plain, 'w') as package:
            package.writestr('readme.txt', 'Not an Office document')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            cases = [plain.getvalue(), b'PK\x03\x04fixture', office_bytes()[:-12],
                     office_bytes(extra=[('xl/workbook.xml', '<workbook/>')]),
                     office_bytes(extra=[('word/document.xml', '<duplicate/>')]),
                     office_bytes(metadata=b'<Types/>')]
        for data in cases:
            with self.subTest(length=len(data)), self.assertRaises(FileInputError):
                file_bytes(data, 1, filename='document.docx')

    def test_macro_and_encrypted_packages_fail_without_document_execution(self):
        for name in ('xl/vbaProject.bin', 'vbaProject.bin'):
            macro = office_bytes('xlsx', extra=[(name, b'opaque binary')])
            with self.subTest(name=name), self.assertRaises(FileInputError):
                file_bytes(macro, 1, filename='book.xlsx')
        # Alter a central-directory general-purpose bit: no password is asked.
        encrypted = bytearray(office_bytes('pptx'))
        directory = encrypted.index(b'PK\x01\x02')
        struct.pack_into('<H', encrypted, directory + 8, 1)
        with self.assertRaises(FileInputError):
            file_bytes(bytes(encrypted), 1, filename='slides.pptx')
        wrong = office_bytes('xlsx', metadata=(
            f'<Types xmlns="{CONTENT_NAMESPACE}"><Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.ms-excel.sheet.macroEnabled.main+xml"/></Types>').encode())
        with self.assertRaises(FileInputError):
            file_bytes(wrong, 1)

    def test_directory_limits_are_applied_before_zipfile_allocates_entries(self):
        data = bytearray(office_bytes('xlsx'))
        end = data.rfind(b'PK\x05\x06')
        oversized_count = bytearray(data)
        struct.pack_into('<HH', oversized_count, end + 8, 16385, 16385)
        oversized_directory = bytearray(data)
        struct.pack_into('<I', oversized_directory, end + 12, 4000001)
        zip64 = data[:end] + b'PK\x06\x07' + b'\x00' * 16 + data[end:]
        with patch('kingogpt.office_files.zipfile.ZipFile') as open_archive:
            for invalid in (oversized_count, oversized_directory, zip64):
                with self.assertRaises(FileInputError):
                    file_bytes(bytes(invalid), 1)
            open_archive.assert_not_called()

    def test_oversized_and_entity_metadata_is_rejected_including_utf16(self):
        for encoding in ('utf-8', 'utf-16'):
            metadata = ('<?xml version="1.0" encoding="' + encoding + '"?>'
                        '<!DOCTYPE Types [<!ENTITY x "expanded">]>'
                        f'<Types xmlns="{CONTENT_NAMESPACE}">&x;</Types>').encode(encoding)
            with self.subTest(encoding=encoding), self.assertRaisesRegex(FileInputError, 'declarations'):
                file_bytes(office_bytes(metadata=metadata), 1)
        with self.assertRaises(FileInputError):
            file_bytes(office_bytes(metadata=b'x' * 65537), 1)

    def test_only_bounded_content_type_metadata_is_read_without_extracting_bodies(self):
        data = office_bytes('xlsx', main_data=b'opaque worksheet body' * 50000)
        opened = []
        original = zipfile.ZipFile.open

        def track(package, name, *args, **kwargs):
            opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
            return original(package, name, *args, **kwargs)

        with patch.object(zipfile.ZipFile, 'open', track), patch.object(zipfile.ZipFile, 'extractall') as extract:
            result = file_bytes(data, 1)
            extract.assert_not_called()
        self.assertEqual(opened, [CONTENT_TYPES])
        self.assertEqual(result['data'], data)


class OfficeTransportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = ServerSettings(response_store_path=self.root / 'responses.db')
        self.provider = Provider()
        self.client = self.enterContext(TestClient(create_app(settings=self.settings, provider=self.provider)))

    def response(self, content, **extra):
        return self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': [{'role': 'user', 'content': content}], **extra})

    def test_user_office_inline_inputs_and_streams_reach_native_inspection_unchanged(self):
        for extension in ('xlsx', 'pptx'):
            data = office_bytes(extension)
            for stream in (False, True):
                with self.subTest(extension=extension, stream=stream):
                    response = self.response([file_part(data, OFFICE_TYPES[extension], 'caller.' + extension)], stream=stream, store=False)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertNotIn('final_', response.text)
                    prompt, instruction, attachments = self.provider.calls[-1]
                    self.assertIn('file-1.' + extension, prompt)
                    self.assertIn('exact cell addresses', instruction)
                    self.assertEqual(attachments[0]['data'], data)
                    self.assertEqual(attachments[0]['mime'], OFFICE_TYPES[extension])

    def test_uploaded_user_and_tool_files_snapshot_then_survive_deletion_and_restart(self):
        ids, fixtures = [], []
        for extension in ('xlsx', 'pptx'):
            data = office_bytes(extension)
            upload = self.client.post('/v1/files', data={'purpose': 'user_data'}, files={'file': ('original.' + extension, data)})
            self.assertEqual(upload.status_code, 200, upload.text)
            ids.append(upload.json()['id'])
            fixtures.append(data)
        inputs = [{'role': 'user', 'content': [{'type': 'input_file', 'file_id': ids[0]}]},
                  {'type': 'function_call', 'call_id': 'office-call', 'name': 'capture', 'arguments': '{}'},
                  {'type': 'function_call_output', 'call_id': 'office-call', 'output': [{'type': 'input_file', 'file_id': ids[1]}]}]
        first = self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': inputs})
        self.assertEqual(first.status_code, 200, first.text)
        response_id = first.json()['id']
        self.assertEqual([a['data'] for a in self.provider.calls[-1][2]], fixtures)
        for file_id in ids:
            self.assertTrue(self.client.delete('/v1/files/' + file_id).json()['deleted'])
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted:
            child = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': response_id, 'input': 'Read the same documents again.'})
            self.assertEqual(child.status_code, 200, child.text)
            self.assertEqual([a['data'] for a in self.provider.calls[-1][2]], fixtures)
            items = restarted.get('/v1/responses/' + child.json()['id'] + '/input_items', params={'order': 'asc'}).json()['data']
            tool = next(item for item in items if item['type'] == 'function_call_output')
            self.assertEqual(tool['call_id'], 'office-call')
            self.assertEqual(base64.b64decode(tool['output'][0]['file_data'].split(',', 1)[1]), fixtures[1])
            self.assertNotIn('file_id', tool['output'][0])

    def test_remote_package_bytes_are_downloaded_once_and_captured_for_continuation(self):
        data = office_bytes('xlsx')
        part = {'type': 'input_file', 'file_url': 'https://example.com/report.xlsx'}
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=data) as download:
            first = self.response([part, part])
            self.assertEqual(first.status_code, 200, first.text)
            download.assert_awaited_once()
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            child = self.client.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': first.json()['id'], 'input': 'Again', 'store': False})
            self.assertEqual(child.status_code, 200, child.text)
            download.assert_not_awaited()
        self.assertEqual([a['data'] for a in self.provider.calls[-1][2]], [data, data])

    def test_chat_does_not_gain_nonpdf_support_via_inline_or_uploaded_office_files(self):
        for extension in ('xlsx', 'pptx'):
            data = office_bytes(extension)
            upload = self.client.post('/v1/files', data={'purpose': 'user_data'}, files={'file': ('book.' + extension, data)}).json()
            for fields in ({'file_id': upload['id']}, {k: v for k, v in file_part(data, OFFICE_TYPES[extension], 'book.' + extension).items() if k != 'type'}):
                response = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': [{'role': 'user', 'content': [{'type': 'file', 'file': fields}]}]})
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.provider.calls, [])

    def test_malformed_office_file_fails_before_other_remote_downloads_and_inference(self):
        bad = file_part(b'PK\x03\x04not a workbook', OFFICE_TYPES['xlsx'], 'bad.xlsx')
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            response = self.response([{'type': 'input_file', 'file_url': 'https://example.com/valid.xlsx'}, bad], stream=True)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()['error']['param'], 'input.0.content.1')
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])
