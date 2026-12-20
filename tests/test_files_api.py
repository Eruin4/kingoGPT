"""Reusable Files API objects, caller ownership and bounded multipart parsing."""
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from openai import OpenAI
from starlette.requests import ClientDisconnect

from kingogpt.file_store import FileStoreError
from kingogpt.file_uploads import read_upload, UploadError
from kingogpt.openai_server import ServerSettings, create_app
from test_file_inputs import Provider, PDF_BYTES, CSV_BYTES
from test_media import png, URL


class FilesAPITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'state.sqlite3'
        self.settings = ServerSettings(response_store_path=self.path, upstream_mode='playground_vision')
        self.provider = Provider()
        self.app = create_app(settings=self.settings, provider=self.provider)
        self.client = self.enterContext(TestClient(self.app))

    def upload(self, name='report.pdf', data=PDF_BYTES, **fields):
        response = self.client.post('/v1/files', data={'purpose':'user_data', **fields}, files={'file':(name,data)})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def infer(self, parts, **extra):
        return self.client.post('/v1/responses', json={'model':'kingogpt','input':[{'role':'user','content':parts}], **extra})

    def test_sdk_upload_content_metadata_paging_delete_and_restart(self):
        # Opaque user_data storage does not pretend to parse or execute uploads.
        with OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=self.client) as sdk:
            first = sdk.files.create(file=('한글.bin',b'\x00arbitrary\xff'),purpose='user_data')
            second = sdk.files.create(file=('report.pdf',PDF_BYTES),purpose='user_data',expires_after={'anchor':'created_at','seconds':3600})
            self.assertEqual(sdk.files.content(first.id).read(),b'\x00arbitrary\xff')
            self.assertEqual(first.bytes, len(b'\x00arbitrary\xff'))
            self.assertIsNone(first.expires_at)
            self.assertEqual(second.expires_at-second.created_at,3600)
            self.assertEqual([f.id for f in sdk.files.list(limit=1,order='asc')],[first.id,second.id])
            self.assertEqual([f.id for f in sdk.files.list(limit=1)],[second.id,first.id])
            self.assertEqual(list(sdk.files.list(purpose='batch')),[])
        with TestClient(create_app(settings=self.settings,provider=self.provider),headers={'authorization':'Bearer fixture'}) as restarted:
            self.assertEqual(restarted.get('/v1/files/'+first.id).json()['filename'],'한글.bin')
            content = restarted.get('/v1/files/'+first.id+'/content')
            self.assertIn("filename*=UTF-8''",content.headers['content-disposition'])
            self.assertEqual(content.headers['x-content-type-options'],'nosniff')
            self.assertEqual(content.content,b'\x00arbitrary\xff')
            self.assertEqual(restarted.delete('/v1/files/'+first.id).json(),{'id':first.id,'object':'file','deleted':True})
            self.assertEqual(restarted.get('/v1/files/'+first.id).status_code,404)
        self.assertEqual(self.path.stat().st_mode & 0o777,0o600)
        self.assertEqual(self.provider.calls,[])

    def test_ownership_applies_to_all_file_routes_cursors_and_inference(self):
        self.client.headers['authorization']='Bearer caller-a'
        file = self.upload()
        self.client.headers['authorization']='Bearer caller-b'
        for method,path in [('get',''),('get','/content'),('delete','')]:
            self.assertEqual(getattr(self.client,method)('/v1/files/'+file['id']+path).status_code,404)
        self.assertEqual(self.client.get('/v1/files').json()['data'],[])
        self.assertEqual(self.client.get('/v1/files',params={'after':file['id']}).status_code,400)
        response = self.infer([{'type':'input_file','file_id':file['id']}])
        self.assertEqual(response.status_code,400)
        self.assertEqual(response.json()['error']['code'],'file_not_found')
        self.assertEqual(self.provider.calls,[])
        self.client.headers['authorization']='Bearer caller-a'
        self.assertEqual(self.client.get('/v1/files/'+file['id']).status_code,200)

    def test_expiry_prunes_content_while_default_files_survive(self):
        with patch('time.time',return_value=10000):
            temporary = self.upload(**{'expires_after[anchor]':'created_at','expires_after[seconds]':'3600'})
            retained = self.upload()
        with patch('time.time',return_value=13600):
            self.assertEqual(self.client.get('/v1/files/'+temporary['id']).status_code,404)
            self.assertEqual(self.client.get('/v1/files/'+temporary['id']+'/content').status_code,404)
            self.assertEqual(self.infer([{'type':'input_file','file_id':temporary['id']}]).status_code,400)
            self.assertEqual(self.client.get('/v1/files/'+retained['id']).status_code,200)
        self.assertEqual(self.provider.calls,[])

    def test_uploaded_pdf_image_and_tool_files_materialize_and_survive_file_deletion(self):
        pdf = self.upload()
        photo = self.upload('pixel.png',png())
        csv = self.upload('records.csv',CSV_BYTES)
        items = [{'role':'user','content':[{'type':'input_file','file_id':pdf['id']},{'type':'input_image','file_id':photo['id'],'detail':'high'}]},
                 {'type':'function_call','call_id':'read-csv','name':'read_csv','arguments':'{}'},
                 {'type':'function_call_output','call_id':'read-csv','output':[{'type':'input_file','file_id':csv['id']}]}]
        first = self.client.post('/v1/responses',json={'model':'kingogpt','input':items,'stream':True})
        self.assertEqual(first.status_code,200,first.text)
        events=[json.loads(line[6:]) for line in first.text.splitlines() if line.startswith('data: ')]
        response_id=next(event['response']['id'] for event in events if event['type']=='response.completed')
        prompt,_,attachments=self.provider.calls[0]
        self.assertEqual([a['data'] for a in attachments],[PDF_BYTES,png(),CSV_BYTES])
        self.assertIn('TOOL RESULT read-csv',prompt)
        self.assertIn('Caller filename: "records.csv"',prompt)
        self.assertNotIn('base64',prompt)
        saved=self.client.get('/v1/responses/'+response_id+'/input_items',params={'order':'asc'}).json()['data']
        self.assertNotIn('file_id',saved[0]['content'][0])
        self.assertEqual(saved[0]['content'][1]['image_url'],URL)
        self.assertEqual(saved[2]['output'][0]['filename'],'records.csv')
        for file in (pdf,photo,csv):self.assertEqual(self.client.delete('/v1/files/'+file['id']).status_code,200)
        child=self.client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':response_id,'input':'Read the captured bytes again.','store':False})
        self.assertEqual(child.status_code,200,child.text)
        self.assertEqual([a['data'] for a in self.provider.calls[-1][2]],[PDF_BYTES,png(),CSV_BYTES])
        self.assertEqual(self.infer([{'type':'input_file','file_id':pdf['id']}]).status_code,400)

    def test_chat_pdf_id_and_stored_input_snapshot(self):
        pdf=self.upload()
        first=self.client.post('/v1/chat/completions',json={'model':'kingogpt','store':True,'messages':[{'role':'user','content':[{'type':'file','file':{'file_id':pdf['id']}}]}]})
        self.assertEqual(first.status_code,200,first.text)
        self.client.delete('/v1/files/'+pdf['id'])
        saved=self.client.get('/v1/chat/completions/'+first.json()['id']+'/messages').json()['data'][0]['content_parts'][0]['file']
        self.assertEqual(base64.b64decode(saved['file_data'].split(',',1)[1]),PDF_BYTES)
        self.assertEqual(saved['filename'],'report.pdf')

    def test_invalid_options_are_checked_before_file_lookup_or_download(self):
        with patch.object(self.app.state.file_store,'get') as lookup, patch('kingogpt.media.download_image',new_callable=AsyncMock) as download:
            result=self.infer([{'type':'input_file','file_id':'file-absent'},{'type':'input_image','image_url':'https://example.com/image'}],temperature=0)
            self.assertEqual(result.status_code,400)
            lookup.assert_not_called();download.assert_not_awaited()

    def test_missing_or_incompatible_id_precedes_remote_download(self):
        opaque=self.upload('archive.bin',b'\x00unsupported')
        with patch('kingogpt.media.download_image',new_callable=AsyncMock) as download:
            for part in ({'type':'input_file','file_id':'file-missing'},{'type':'input_image','file_id':opaque['id']}):
                result=self.infer([{'type':'input_image','image_url':'https://example.com/image'},part])
                self.assertEqual(result.status_code,400,result.text)
            download.assert_not_awaited()
        self.assertEqual(self.provider.calls,[])

    def test_repeated_ids_count_toward_shared_bytes_and_load_once(self):
        pdf=self.upload()
        part={'type':'input_file','file_id':pdf['id']}
        with patch.object(self.app.state.file_store,'get',wraps=self.app.state.file_store.get) as lookup:
            response=self.infer([part,part],store=False)
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(lookup.call_count,1)
        with patch('kingogpt.openai_server.MAX_IMAGE_BYTES',len(PDF_BYTES)+1):
            response=self.infer([part,part],store=False)
            self.assertEqual(response.status_code,400)

    def test_upload_validation_and_bounds_never_open_storage(self):
        invalid=[{'purpose':'batch'},{'expires_after[anchor]':'created_at'},
                 {'expires_after[anchor]':'created_at','expires_after[seconds]':'3599'},
                 {'expires_after[anchor]':'created_at','expires_after[seconds]':'2592001'}, {'extra':'field'}]
        for fields in invalid:
            response=self.client.post('/v1/files',data={'purpose':'user_data',**fields},files={'file':('a.bin',b'data')})
            self.assertEqual(response.status_code,400,response.text)
        for name,data in [('../outside.bin',b'data'),('empty.bin',b'')]:
            self.assertEqual(self.client.post('/v1/files',data={'purpose':'user_data'},files={'file':(name,data)}).status_code,400)
        with patch('kingogpt.file_uploads.MAX_FILE_BYTES',3):
            self.assertEqual(self.client.post('/v1/files',data={'purpose':'user_data'},files={'file':('a.bin',b'longer')}).status_code,400)
        self.assertFalse(self.path.exists())

    def test_pagination_invalid_limits_and_cursor_are_scoped(self):
        for query in ({'limit':0},{'limit':10001},{'limit':'1.5'},{'order':'other'},{'after':''},{'after':'file-absent'}):
            self.assertEqual(self.client.get('/v1/files',params=query).status_code,400)

    def test_delete_removes_original_blob_bytes_and_storage_errors_are_safe(self):
        marker=b'UNIQUE_FILE_BLOB_PRIVATE_CONTENT_329185'
        file=self.upload('private.bin',marker)
        self.assertIn(marker,self.path.read_bytes())
        self.client.delete('/v1/files/'+file['id'])
        self.assertNotIn(marker,self.path.read_bytes())
        with patch.object(self.app.state.file_store,'get',side_effect=FileStoreError('/private/path secret')):
            response=self.client.get('/v1/files/file-any')
        self.assertEqual(response.status_code,503)
        self.assertEqual(response.json()['error']['code'],'file_storage_unavailable')
        self.assertNotIn('secret',response.text)

    def test_authentication_precedes_multipart_read(self):
        with TestClient(create_app(settings=ServerSettings(api_key='configured'),provider=self.provider)) as client, patch('kingogpt.openai_server.read_upload',new_callable=AsyncMock) as read:
            self.assertEqual(client.post('/v1/files',content=b'bad').status_code,401)
            read.assert_not_awaited()

    def test_empty_file_lookups_and_listing_do_not_create_a_database(self):
        self.assertEqual(self.client.get('/v1/files').json()['data'],[])
        for method,path in [('get',''),('get','/content'),('delete','')]:
            self.assertEqual(getattr(self.client,method)('/v1/files/file-missing'+path).status_code,404)
        self.assertEqual(self.infer([{'type':'input_file','file_id':'file-missing'}]).status_code,400)
        self.assertFalse(self.path.exists())

    def test_upload_timeout_cancels_reader_without_storing_a_file(self):
        cancelled=[]
        async def slow(_request):
            try:await asyncio.Event().wait()
            finally:cancelled.append(True)
        settings=ServerSettings(response_store_path=self.path,request_timeout=.01)
        with TestClient(create_app(settings=settings,provider=self.provider)) as client, patch('kingogpt.openai_server.read_upload',side_effect=slow):
            response=client.post('/v1/files',content=b'pending')
        self.assertEqual(response.status_code,408)
        self.assertEqual(response.json()['error']['code'],'upload_timeout')
        self.assertEqual(cancelled,[True])
        self.assertFalse(self.path.exists())

    def test_two_api_instances_can_upload_and_page_the_same_store(self):
        from concurrent.futures import ThreadPoolExecutor
        with TestClient(create_app(settings=self.settings,provider=self.provider)) as other:
            def upload(index):
                client=self.client if index % 2 else other
                result=client.post('/v1/files',data={'purpose':'user_data'},files={'file':(f'{index}.txt',str(index).encode())})
                self.assertEqual(result.status_code,200,result.text)
                return result.json()['id']
            with ThreadPoolExecutor(max_workers=4) as pool:ids=list(pool.map(upload,range(16)))
            self.assertEqual(len(set(ids)),16)
            listed=self.client.get('/v1/files',params={'limit':10000}).json()['data']
            self.assertEqual({row['id'] for row in listed},set(ids))
            self.assertEqual(other.get('/v1/files/'+ids[0]).status_code,200)


class MultipartFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_truncated_and_disconnected_uploads_close_spooled_files(self):
        from starlette.datastructures import Headers
        from starlette.formparsers import MultiPartParser
        streams=[]
        original=MultiPartParser.on_headers_finished
        def track(parser):
            original(parser)
            if parser._current_part.file:streams.append(parser._current_part.file.file)
        body=(b'--boundary\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nuser_data\r\n'
              b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\n\r\npartial')
        for disconnect in (False,True):
            class Request:
                headers=Headers({'content-type':'multipart/form-data; boundary=boundary'})
                async def stream(self):
                    yield body
                    if disconnect:raise ClientDisconnect()
            with patch.object(MultiPartParser,'on_headers_finished',track):
                with self.assertRaises(ClientDisconnect if disconnect else UploadError):
                    await read_upload(Request())
        self.assertTrue(streams)
        self.assertTrue(all(stream.closed for stream in streams))

    async def test_chunked_body_limit_stops_consumption_and_closes_files(self):
        from starlette.datastructures import Headers
        class Request:
            headers=Headers({'content-type':'multipart/form-data; boundary=boundary'})
            consumed=0
            async def stream(self):
                self.consumed+=1
                yield b'X'*70000
                self.consumed+=1
                yield b'never consumed'
        request=Request()
        with patch('kingogpt.file_uploads.MAX_FILE_BYTES',1):
            with self.assertRaises(UploadError):await read_upload(request)
        self.assertEqual(request.consumed,1)


if __name__=='__main__':unittest.main()
