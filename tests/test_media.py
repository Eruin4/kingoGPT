import base64
import json
import struct
import unittest
import zlib
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient

from kingogpt.exceptions import AuthenticationError, BackendError
from kingogpt.media import decode_image, prepare_images, uploaded_files, upload_images, upload_images_async
from kingogpt.openai_server import KingoGPTProvider, ServerSettings, create_app


def png():
    def chunk(name, data):
        return struct.pack('>I',len(data)) + name + data + struct.pack('>I',zlib.crc32(name+data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,2,0,0,0))
            + chunk(b'IDAT',zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND',b''))


URL = 'data:image/png;base64,' + base64.b64encode(png()).decode()


class ImageProvider:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt,images))
        if on_chunk:
            on_chunk('red pixel')
        return 'red pixel'


class ImageTests(unittest.TestCase):
    def test_both_api_image_shapes_keep_bytes_out_of_text_prompts(self):
        for endpoint in ('chat/completions','responses'):
            provider=ImageProvider()
            image=({'type':'image_url','image_url':{'url':URL,'detail':'high'}} if endpoint=='chat/completions'
                   else {'type':'input_image','image_url':URL})
            message={'role':'user','content':[{'type':'text','text':'Describe the attached pixel.'},image]}
            body={'model':'kingogpt',('messages' if endpoint=='chat/completions' else 'input'):[message]}
            with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                response=client.post('/v1/'+endpoint,json=body)
            self.assertEqual(response.status_code,200,response.text)
            prompt,images=provider.calls[0]
            self.assertIn('Describe the attached pixel.',prompt)
            self.assertIn('image-1.png',prompt)
            self.assertNotIn('base64',prompt)
            self.assertEqual(images[0]['data'],png())
            self.assertEqual(images[0]['mime'],'image/png')

    def test_malformed_images_are_rejected_without_provider_calls(self):
        for url in ('data:image/png;base64,AAAA','data:image/svg+xml;base64,AAAA','file:///etc/passwd','https://example.invalid/private'):
            provider=ImageProvider()
            body={'model':'kingogpt','messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':url}}]}]}
            with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                response=client.post('/v1/chat/completions',json=body)
            self.assertEqual(response.status_code,400)
            self.assertEqual(provider.calls,[])

    def test_multiple_image_order_and_original_messages_are_preserved(self):
        messages=[{'role':'user','content':[{'type':'image_url','image_url':{'url':URL}},
                   {'type':'text','text':'compare'}, {'type':'image_url','image_url':{'url':URL}}]}]
        original=json.loads(json.dumps(messages))
        rendered,images=prepare_images(messages)
        self.assertEqual(messages,original)
        self.assertEqual([i['name'] for i in images],['image-1.png','image-2.png'])
        self.assertEqual(rendered[0]['content'][1],{'type':'text','text':'compare'})

    def test_missing_attachment_metadata_is_not_silently_accepted(self):
        response=Mock(status_code=200,json=Mock(return_value={'files':[]}))
        with self.assertRaises(BackendError):uploaded_files(response,1)
        response.status_code=401
        with self.assertRaises(AuthenticationError):uploaded_files(response,1)

    def test_sync_upload_uses_datahub_multipart_and_preserves_native_ids(self):
        image=decode_image({'image_url':{'url':URL}},1)
        metadata=[{'id':'uploaded','name':'image-1.png'}]
        response=Mock(status_code=200,json=Mock(return_value={'files':metadata}))
        context=Mock()
        context.__enter__=Mock(return_value=response)
        context.__exit__=Mock(return_value=False)
        with patch('kingogpt.media.requests.post',return_value=context) as post:
            self.assertEqual(upload_images('synthetic-token',[image]),metadata)
        self.assertEqual(post.call_args.args[0],'https://kingogpt.skku.edu/v2/datahub/chats/logs/files')
        self.assertEqual(post.call_args.kwargs['files'],[('files',('image-1.png',png(),'image/png'))])
        self.assertFalse(post.call_args.kwargs['allow_redirects'])


class ImageTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_uses_the_observed_multipart_contract(self):
        requests=[]
        def route(request):
            requests.append(request)
            return httpx.Response(200,json={'files':[{'id':'uploaded','name':'image-1.png'}]})
        client=httpx.AsyncClient(transport=httpx.MockTransport(route))
        image=decode_image({'image_url':{'url':URL}},1)
        with patch('kingogpt.media.httpx.AsyncClient',return_value=client):
            files=await upload_images_async('synthetic-token',[image])
        self.assertEqual(files[0]['id'],'uploaded')
        self.assertEqual(requests[0].url.path,'/v2/datahub/chats/logs/files')
        self.assertIn(b'name="files"; filename="image-1.png"',requests[0].content)
        self.assertIn(png(),requests[0].content)

    async def test_provider_passes_uploaded_ids_to_inference(self):
        provider=KingoGPTProvider(ServerSettings())
        provider._credentials=Mock(return_value=({},'synthetic-token',{}, {'id':1}))
        files=[{'id':'uploaded','name':'image-1.png'}]
        image=decode_image({'image_url':{'url':URL}},1)
        with patch('kingogpt.openai_server.upload_images_async',new=AsyncMock(return_value=files)) as upload, \
             patch('kingogpt.async_transport.chat_via_api',new=AsyncMock(return_value='red pixel')) as query:
            self.assertEqual(await provider.complete_async('describe',images=[image]),'red pixel')
        upload.assert_awaited_once()
        self.assertEqual(query.call_args.kwargs['files'],files)
