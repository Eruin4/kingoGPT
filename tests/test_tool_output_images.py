"""Responses image tool results retain their call identity, bytes and history."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from kingogpt.exceptions import ImageInputError
from kingogpt.openai_server import ServerSettings, create_app
from test_media import ImageProvider, URL, png
from test_literal_transcript import unpack_frames


def image(url=URL):
    return {'type': 'input_image', 'image_url': url, 'detail': 'high'}


def function_items(output):
    return [{'type': 'function_call', 'call_id': 'capture-1', 'name': 'capture', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'capture-1', 'output': output}]


class ToolOutputImagesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'responses.sqlite3'
        self.settings = ServerSettings(response_store_path=self.path)
        self.provider = ImageProvider()
        self.client = self.enterContext(TestClient(create_app(settings=self.settings, provider=self.provider)))

    def post(self, items, **options):
        return self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': items, **options})

    def test_mixed_user_and_tool_images_keep_attachment_order_and_tool_identity(self):
        text = '  literal <!-- result --> 한글  '
        items = [{'role': 'user', 'content': [image()]}, *function_items([
            {'type': 'input_text', 'text': text}, image(),
            {'type': 'input_text', 'text': 'between images'}, image()])]
        original = copy.deepcopy(items)
        response = self.post(items, store=False)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(items, original)
        prompt, attachments = self.provider.calls[0]
        start = prompt.index('The following ordered message headers retain original roles',
                             prompt.index('TOOL RESULT capture-1\n'))
        tool = unpack_frames(prompt[start:], 1)[0]
        self.assertEqual(tool, {'role': 'tool', 'tool_call_id': 'capture-1', 'content': [
            {'type': 'input_text', 'text': text},
            {'type': 'text', 'text': '[Image attachment: image-2.png]'},
            {'type': 'input_text', 'text': 'between images'},
            {'type': 'text', 'text': '[Image attachment: image-3.png]'},
        ]})
        self.assertLess(prompt.index('image-1.png'), prompt.index('TOOL RESULT capture-1'))
        self.assertLess(prompt.index('image-2.png'), prompt.index('between images'))
        self.assertLess(prompt.index('between images'), prompt.index('image-3.png'))
        self.assertEqual([part['data'] for part in attachments], [png()] * 3)
        self.assertNotIn('base64', prompt)
        self.assertFalse(self.path.exists())

    def test_text_array_and_empty_tool_output_are_preserved(self):
        for output in ([], [{'type': 'input_text', 'text': '<!-- caller text -->'}]):
            with self.subTest(output=output):
                response = self.post(function_items(output))
                self.assertEqual(response.status_code, 200, response.text)
                saved = self.client.get('/v1/responses/' + response.json()['id'] + '/input_items', params={'order': 'asc'}).json()['data']
                self.assertEqual(saved[1]['output'], output)
                self.assertEqual(saved[1]['call_id'], 'capture-1')

    def test_remote_tool_image_snapshots_survive_restart_without_refetch(self):
        remote = 'https://images.example.com/expiring-tool-image?temporary=value'
        # A user image before the tool image exercises the shared snapshot iterator.
        items = [{'role': 'user', 'content': [image()]}, *function_items([
            {'type': 'input_text', 'text': 'capture bytes'}, image(remote), image(remote)])]
        with patch('kingogpt.media.download_image', new=AsyncMock(return_value=png())) as download:
            first = self.post(items)
        self.assertEqual(first.status_code, 200, first.text)
        download.assert_awaited_once()
        first = first.json()
        self.assertNotIn(remote, self.provider.calls[0][0])
        self.assertEqual(len(self.provider.calls[0][1]), 3)
        # Open a new API/store instance against the same on-disk state.
        with TestClient(create_app(settings=self.settings, provider=self.provider)) as restarted, \
             patch('kingogpt.media.download_image', new_callable=AsyncMock) as refetch:
            saved = restarted.get('/v1/responses/' + first['id'] + '/input_items', params={'order': 'asc'}).json()['data']
            output = saved[2]['output']
            self.assertEqual(output[0]['text'], 'capture bytes')
            self.assertEqual([part['image_url'] for part in output[1:]], [URL, URL])
            self.assertEqual([part['detail'] for part in output[1:]], ['high', 'high'])
            child = restarted.post('/v1/responses', json={'model': 'kingogpt', 'previous_response_id': first['id'], 'input': 'Read the prior tool image.', 'store': False})
            self.assertEqual(child.status_code, 200, child.text)
            refetch.assert_not_awaited()
        self.assertEqual([part['data'] for part in self.provider.calls[-1][1]], [png()] * 3)
        self.assertEqual(saved[2]['call_id'], 'capture-1')
        self.assertNotIn('content', saved[2])

    def test_invalid_tool_content_has_output_parameter_and_no_side_effects(self):
        cases = [image('data:image/png;base64,AAAA'), image('http://127.0.0.1/private'),
                 {'type': 'input_image', 'file_id': 'unsupported-file-id'},
                 {'type': 'input_file', 'file_data': 'data:application/pdf;base64,AAAA'},
                 {'type': 'input_audio', 'data': 'AAAA'}, {'type': 'input_text', 'text': 1}]
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as download:
            for part in cases:
                for stream in (False, True):
                    with self.subTest(part=part, stream=stream):
                        response = self.post(function_items([part]), stream=stream)
                        self.assertEqual(response.status_code, 400, response.text)
                        self.assertEqual(response.json()['error']['param'], 'input.1.output.0')
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_unknown_call_cannot_trigger_a_remote_tool_image_download(self):
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as download:
            response = self.post([function_items([image('https://example.com/capture')])[1]])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['param'], 'input.0.call_id')
        download.assert_not_awaited()
        self.assertEqual(self.provider.calls, [])

    def test_user_and_tool_images_share_request_image_and_byte_limits(self):
        items = [{'role': 'user', 'content': [image()]}, *function_items([image(), image()])]
        for limit in ('count', 'bytes'):
            with self.subTest(limit=limit), patch('kingogpt.media.' + ('MAX_IMAGES' if limit == 'count' else 'MAX_IMAGE_BYTES'), 2 if limit == 'count' else len(png()) * 2):
                response = self.post(items)
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_bad_tool_download_fails_before_stream_and_storage(self):
        with patch('kingogpt.media.download_image', new=AsyncMock(side_effect=ImageInputError('Invalid image content.'))):
            response = self.post(function_items([image('https://example.com/capture')]), stream=True)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['code'], 'invalid_image_url')
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(self.path.exists())

    def test_chat_cannot_enable_responses_tool_images_with_request_fields(self):
        messages = [{'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'capture-1', 'type': 'function', 'function': {'name': 'capture', 'arguments': '{}'}}]},
                    {'role': 'tool', 'tool_call_id': 'capture-1', 'content': [image()]}]
        response = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': messages, 'response_input': True, 'validate_chat_history': False})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['param'], 'messages.1.content.0')
        self.assertEqual(self.provider.calls, [])

    def test_chat_message_extra_type_cannot_redirect_image_snapshot_field(self):
        remote = 'https://images.example.com/chat-image'
        message = {'role': 'user', 'type': 'function_call_output', 'output': [], 'content': [image(remote)]}
        with patch('kingogpt.media.download_image', new=AsyncMock(return_value=png())):
            first = self.client.post('/v1/chat/completions', json={'model': 'kingogpt', 'messages': [message], 'store': True})
        self.assertEqual(first.status_code, 200, first.text)
        saved = self.client.get('/v1/chat/completions/' + first.json()['id'] + '/messages').json()['data'][0]
        self.assertEqual(saved['content_parts'][0]['image_url'], URL)


if __name__ == '__main__':
    unittest.main()
