"""Dedicated audio endpoints keep protocol, auth, uploads and real media bounded."""
import asyncio
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock,Mock,patch
import wave

from fastapi.testclient import TestClient
import httpx
from starlette.datastructures import FormData,Headers,UploadFile

from kingogpt.audio import (AudioError,NativeAudioProvider,Speech,Transcription,
    convert_audio,read_transcription,MAX_UPLOAD_BYTES)
from kingogpt.openai_server import ServerSettings,create_app
from kingogpt.exceptions import AuthenticationError
from test_openai_server import FakeProvider

MP3=(Path(__file__).parent/'fixtures/audio/tone.mp3').read_bytes()

class AudioFixture:
    def __init__(self):self.calls=[]
    async def speech(self,options):self.calls.append(('speech',options));return MP3,'audio/mpeg'
    async def transcribe(self,upload):self.calls.append(('transcribe',upload));return {'text':'  actual transcript 서울\n'}

def speech(**changes):return {'model':'kingogpt-tts','input':'  Hello 서울\n','voice':'alloy',**changes}
def upload(**changes):return {'model':'kingogpt-transcribe',**changes}

class AudioAPITests(unittest.TestCase):
    def setUp(self):
        self.audio=AudioFixture();self.provider=FakeProvider('42')
        self.client=TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=self.provider,audio_provider=self.audio))
        self.client.__enter__()
    def tearDown(self):self.client.__exit__(None,None,None)

    def test_models_advertise_dedicated_aliases_without_claiming_chat_audio(self):
        models=self.client.get('/v1/models').json()['data']
        self.assertEqual([m['id'] for m in models],['kingogpt','kingogpt-tts','kingogpt-transcribe'])
        for m in models:self.assertEqual(self.client.get('/v1/models/'+m['id']).json(),m)
        self.assertEqual(models[1]['kingogpt']['endpoints'],['/v1/audio/speech'])
        self.assertEqual(models[2]['kingogpt']['max_upload_bytes'],MAX_UPLOAD_BYTES)
        self.assertNotIn('audio',models[0]['kingogpt']['modalities'])

    def test_binary_speech_preserves_text_and_returns_audio_bytes_without_response_storage(self):
        result=self.client.post('/v1/audio/speech',json=speech())
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(result.content,MP3);self.assertEqual(result.headers['content-type'],'audio/mpeg')
        self.assertEqual(self.audio.calls[0][1].input,'  Hello 서울\n')
        self.assertEqual(self.provider.calls,[])
        self.assertIsNone(self.client.app.state.response_store._db)

    def test_json_and_text_transcription_preserve_unicode_whitespace_and_file_bytes(self):
        for format in ['json','text']:
            response=self.client.post('/v1/audio/transcriptions',data=upload(response_format=format,prompt='문체',language='ko',temperature='0.25'),files={'file':('source.mp3',MP3,'audio/mpeg')})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['text'] if format=='json' else response.text,'  actual transcript 서울\n')
            sent=self.audio.calls[-1][1];self.assertEqual(sent.data,MP3);self.assertEqual(sent.fields,{'prompt':'문체','language':'ko','temperature':'0.25'})
        self.assertEqual(self.provider.calls,[])

    def test_invalid_speech_fields_fail_before_synthesis(self):
        cases=[{'model':'wrong'},{'input':''},{'input':'x'*4097},{'input':'bad\ud800'},{'voice':{'id':'voice_custom'}},
            {'voice':'unknown'},{'response_format':'bad'},{'stream_format':'sse'},{'instructions':'unsupported'},
            *[{'speed':v} for v in [True,None,'1',0,4.01,float('nan'),float('inf')]]]
        for changes in cases:
            with self.subTest(keys=list(changes)):
                body=speech(**changes)
                result=self.client.post('/v1/audio/speech',content=json.dumps(body),headers={'content-type':'application/json'})
                self.assertIn(result.status_code,[400,404],result.text)
        self.assertEqual(self.audio.calls,[])

    def test_large_or_nonobject_speech_body_is_rejected_before_synthesis(self):
        for data,status in [(b'x'*32769,413),(b'[]',400),(b'not-json',400)]:
            self.assertEqual(self.client.post('/v1/audio/speech',content=data).status_code,status)
        self.assertEqual(self.audio.calls,[])

    def test_authentication_precedes_audio_body_consumption(self):
        audio=AudioFixture()
        with TestClient(create_app(settings=ServerSettings(api_key='fixture-key'),provider=FakeProvider(),audio_provider=audio)) as client:
            for endpoint in ['speech','transcriptions']:
                self.assertEqual(client.post('/v1/audio/'+endpoint,content=b'invalid').status_code,401)
        self.assertEqual(audio.calls,[])

    def test_wrong_audio_model_does_not_fall_back_to_text_or_another_audio_model(self):
        response=self.client.post('/v1/audio/transcriptions',data=upload(model='kingogpt'),files={'file':('source.mp3',MP3)})
        self.assertEqual(response.status_code,404,response.text)
        response=self.client.post('/v1/chat/completions',json={'model':'kingogpt-tts','messages':[{'role':'user','content':'hello'}]})
        self.assertEqual(response.status_code,404,response.text)
        self.assertEqual(self.audio.calls,[]);self.assertEqual(self.provider.calls,[])

    def test_unsupported_transcription_controls_are_not_silently_ignored(self):
        for fields in [upload(response_format='verbose_json'),upload(response_format='srt'),upload(stream='true'),upload(**{'include[]':'logprobs'}),
                       upload(language='English'),upload(temperature='nan'),upload(temperature='-1')]:
            result=self.client.post('/v1/audio/transcriptions',data=fields,files={'file':('source.mp3',MP3)})
            self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(self.audio.calls,[])

    def test_duplicate_or_incomplete_multipart_is_rejected(self):
        result=self.client.post('/v1/audio/transcriptions',files=[('file',('source.mp3',MP3)),('model',(None,'kingogpt-transcribe')),('model',(None,'kingogpt-transcribe'))])
        self.assertEqual(result.status_code,400,result.text)
        result=self.client.post('/v1/audio/transcriptions',content=b'--partial\r\n',headers={'content-type':'multipart/form-data; boundary=partial'})
        self.assertEqual(result.status_code,400,result.text);self.assertEqual(self.audio.calls,[])

    def test_empty_and_oversized_audio_is_rejected(self):
        with patch('kingogpt.audio.MAX_UPLOAD_BYTES',4):
            for data in [b'',b'12345']:
                response=self.client.post('/v1/audio/transcriptions',data=upload(),files={'file':('source.wav',data,'audio/wav')})
                self.assertEqual(response.status_code,413,response.text)
        self.assertEqual(self.audio.calls,[])

    def test_upstream_errors_are_sanitized(self):
        self.audio.speech=AsyncMock(side_effect=httpx.HTTPStatusError('PRIVATE_BACKEND_BODY',request=httpx.Request('POST','https://example.invalid'),response=httpx.Response(429)))
        response=self.client.post('/v1/audio/speech',json=speech())
        self.assertEqual(response.status_code,429,response.text);self.assertNotIn('PRIVATE_BACKEND_BODY',response.text)


class AudioTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_mp3_selectors_and_transcription_fields_are_exact(self):
        seen=[]
        def route(request):
            seen.append(request)
            if request.url.path.endswith('/speech'):return httpx.Response(200,headers={'content-type':'audio/mpeg'},content=MP3)
            return httpx.Response(200,json={'text':'actual native text','usage':{'type':'duration','seconds':1},'private_backend_field':'not exposed'})
        original=httpx.AsyncClient
        def factory(**kwargs):return original(transport=httpx.MockTransport(route),**kwargs)
        provider=NativeAudioProvider(Mock(return_value=({},'synthetic-token',{},{})),speech_deployment='configured-tts',transcription_deployment='configured-stt')
        with patch('kingogpt.audio.httpx.AsyncClient',side_effect=factory):
            data,mime=await provider.speech(Speech('alias','  literal 서울\n','nova'))
            result=await provider.transcribe(Transcription('alias','source.mp3','audio/mpeg',MP3,{'prompt':'actual hint','temperature':'0.5'},'json'))
        self.assertEqual(data,MP3);self.assertEqual(mime,'audio/mpeg')
        self.assertEqual(json.loads(seen[0].content),{'provider_type':'azure','operation_type':'chat','model':'configured-tts','input':'  literal 서울\n','voice':'nova','response_format':'mp3','speed':1.0})
        self.assertIn(b'configured-stt',seen[1].content);self.assertIn(MP3,seen[1].content)
        self.assertEqual(result,{'text':'actual native text','usage':{'type':'duration','seconds':1}})

    async def test_native_authentication_refresh_is_once_without_generic_generation_retries(self):
        seen=[]
        def route(request):
            seen.append(request)
            return httpx.Response(401) if len(seen)==1 else httpx.Response(200,headers={'content-type':'audio/mpeg'},content=MP3)
        original=httpx.AsyncClient
        credentials=Mock(side_effect=[({},'old-fixture',{},{}),({},'new-fixture',{}, {})])
        with patch('kingogpt.audio.httpx.AsyncClient',side_effect=lambda **k:original(transport=httpx.MockTransport(route),**k)):
            result=await NativeAudioProvider(credentials).speech(Speech('alias','fixture','alloy'))
        self.assertEqual(result[0],MP3);self.assertEqual(credentials.call_args_list[1].kwargs,{'rejected_token':'old-fixture'})
        self.assertEqual(len(seen),2)

    async def test_invalid_upstream_audio_or_transcript_does_not_become_success(self):
        original=httpx.AsyncClient
        for body,mime in [(b'not audio','audio/mpeg'),(b'\xff\xf1'+b'x'*20,'audio/aac')]:
            with patch('kingogpt.audio.httpx.AsyncClient',side_effect=lambda **k:original(transport=httpx.MockTransport(lambda r:httpx.Response(200,headers={'content-type':mime},content=body)),**k)):
                with self.assertRaises(AudioError):await NativeAudioProvider(Mock(return_value=({},'fixture',{},{}))).speech(Speech('alias','fixture','alloy'))

    async def test_missing_converter_fails_before_native_generation(self):
        credentials=Mock()
        with patch('kingogpt.audio.shutil.which',return_value=None):
            with self.assertRaises(AudioError) as error:await NativeAudioProvider(credentials).speech(Speech('alias','fixture','alloy','wav'))
        self.assertEqual(error.exception.status,503);credentials.assert_not_called()

    async def test_invalid_native_transcription_and_excessive_response_are_rejected(self):
        original=httpx.AsyncClient
        provider=NativeAudioProvider(Mock(return_value=({},'fixture',{},{})))
        for body in [b'not-json',b'[]',b'{"text":1}',b'{"text":"\\ud800"}']:
            with patch('kingogpt.audio.httpx.AsyncClient',side_effect=lambda **k:original(transport=httpx.MockTransport(lambda r:httpx.Response(200,content=body)),**k)):
                with self.assertRaises(AudioError):await provider.transcribe(Transcription('alias','source.mp3','audio/mpeg',MP3,{},'json'))
        with patch('kingogpt.audio.MAX_NATIVE_BYTES',2),patch('kingogpt.audio.httpx.AsyncClient',side_effect=lambda **k:original(transport=httpx.MockTransport(lambda r:httpx.Response(200,content=MP3)),**k)):
            with self.assertRaises(AudioError) as result:await provider._request('/speech',json_body={})
        self.assertEqual(result.exception.code,'upstream_audio_too_large')

    async def test_authentication_failure_stops_after_one_refresh(self):
        original=httpx.AsyncClient;seen=[]
        def route(request):seen.append(request);return httpx.Response(403)
        credentials=Mock(return_value=({},'fixture',{},{}))
        with patch('kingogpt.audio.httpx.AsyncClient',side_effect=lambda **k:original(transport=httpx.MockTransport(route),**k)):
            with self.assertRaises(AuthenticationError):await NativeAudioProvider(credentials)._request('/speech',json_body={})
        self.assertEqual(len(seen),2);self.assertEqual(credentials.call_count,2)

    async def test_multipart_file_is_closed_after_invalid_option(self):
        file=io.BytesIO(MP3);uploaded=UploadFile(file,filename='source.mp3')
        form=FormData([('model','kingogpt-transcribe'),('file',uploaded),('response_format','bad')])
        request=Mock(headers=Headers({'content-type':'multipart/form-data; boundary=fixture'}))
        with patch('kingogpt.audio._CompleteParser') as parser:
            parser.return_value.parse=AsyncMock(return_value=form)
            with self.assertRaises(AudioError):await read_transcription(request)
        self.assertTrue(file.closed)


class AudioLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_cancels_native_generation_and_releases_capacity(self):
        cancelled=asyncio.Event();audio=AudioFixture()
        async def blocked(options):
            try:await asyncio.Event().wait()
            finally:cancelled.set()
        audio.speech=blocked
        app=create_app(settings=ServerSettings(request_timeout=.05,antislop_mode='off'),provider=FakeProvider(),audio_provider=audio)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://fixture') as client:
            response=await client.post('/v1/audio/speech',json=speech())
            self.assertEqual(response.status_code,504,response.text);self.assertTrue(cancelled.is_set())
            audio.speech=AudioFixture().speech
            self.assertEqual((await client.post('/v1/audio/speech',json=speech())).status_code,200)

    async def test_disconnect_cancels_native_generation(self):
        started=asyncio.Event();cancelled=asyncio.Event();audio=AudioFixture()
        async def blocked(options):
            started.set()
            try:await asyncio.Event().wait()
            finally:cancelled.set()
        audio.speech=blocked
        app=create_app(settings=ServerSettings(antislop_mode='off'),provider=FakeProvider(),audio_provider=audio)
        incoming=asyncio.Queue();incoming.put_nowait({'type':'http.request','body':json.dumps(speech()).encode(),'more_body':False})
        outgoing=[]
        async def send(message):outgoing.append(message)
        scope={'type':'http','asgi':{'version':'3.0'},'http_version':'1.1','method':'POST','scheme':'http',
            'path':'/v1/audio/speech','raw_path':b'/v1/audio/speech','query_string':b'',
            'headers':[(b'content-type',b'application/json')],'client':('fixture',1),'server':('fixture',80)}
        task=asyncio.create_task(app(scope,incoming.get,send))
        try:
            await asyncio.wait_for(started.wait(),1)
            incoming.put_nowait({'type':'http.disconnect'})
            await asyncio.wait_for(task,1)
        finally:
            if not task.done():task.cancel()
        self.assertTrue(cancelled.is_set())
        self.assertEqual(next(m['status'] for m in outgoing if m['type']=='http.response.start'),499)

    async def test_audio_and_text_share_the_existing_generation_semaphore(self):
        entered=asyncio.Event();release=asyncio.Event();audio=AudioFixture();text=FakeProvider('text fixture')
        async def blocked(options):entered.set();await release.wait();return MP3,'audio/mpeg'
        audio.speech=blocked
        app=create_app(settings=ServerSettings(antislop_mode='off'),provider=text,audio_provider=audio)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://fixture') as client:
            first=asyncio.create_task(client.post('/v1/audio/speech',json=speech()))
            await asyncio.wait_for(entered.wait(),1)
            second=asyncio.create_task(client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':'fixture'}]}))
            await asyncio.sleep(.02)
            self.assertEqual(text.calls,[])
            release.set()
            responses=await asyncio.wait_for(asyncio.gather(first,second),2)
        self.assertEqual([r.status_code for r in responses],[200,200]);self.assertEqual(len(text.calls),1)

    async def test_cancelled_upload_closes_partial_temporary_file(self):
        entered=asyncio.Event();files=[]
        async def chunks():
            yield b'--fixture\r\nContent-Disposition: form-data; name="file"; filename="source.mp3"\r\nContent-Type: audio/mpeg\r\n\r\n'+MP3
            entered.set();await asyncio.Event().wait()
        request=Mock(headers=Headers({'content-type':'multipart/form-data; boundary=fixture'}),stream=chunks)
        import tempfile
        original=tempfile.SpooledTemporaryFile
        def tracked(*a,**k):f=original(*a,**k);files.append(f);return f
        with patch('starlette.formparsers.SpooledTemporaryFile',side_effect=tracked):
            task=asyncio.create_task(read_transcription(request))
            await asyncio.wait_for(entered.wait(),1);task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
        self.assertTrue(files);self.assertTrue(all(f.closed for f in files))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg media integration prerequisite')
class AudioCodecTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_declared_container_is_independently_decodable(self):
        for format,codec in [('mp3','mp3'),('opus','opus'),('aac','aac'),('flac','flac'),('wav','pcm_s16le'),('pcm','pcm_s16le')]:
            result=await convert_audio(MP3,format,1.)
            args=['ffprobe','-v','error']+(['-f','s16le','-ar','24000','-ch_layout','mono'] if format=='pcm' else [])
            probe=subprocess.run(args+['-show_entries','stream=codec_name','-of','json','pipe:0'],input=result,capture_output=True)
            self.assertEqual(probe.returncode,0,(format,probe.stderr))
            self.assertEqual(json.loads(probe.stdout)['streams'][0]['codec_name'],codec)
            if format=='wav':
                with wave.open(io.BytesIO(result)) as wav:self.assertEqual((wav.getframerate(),wav.getnchannels(),wav.getsampwidth()),(24000,1,2))

    async def test_speed_changes_actual_sample_count_including_extreme_values(self):
        normal=await convert_audio(MP3,'pcm',1.)
        for speed in [.25,.5,2.,4.]:
            result=await convert_audio(MP3,'pcm',speed)
            self.assertAlmostEqual(len(result)/len(normal),1/speed,delta=.25)

    async def test_output_limit_kills_and_reaps_the_converter(self):
        processes=[];original=asyncio.create_subprocess_exec
        async def observed(*args,**kwargs):
            process=await original(*args,**kwargs);processes.append(process);return process
        with patch('kingogpt.audio.MAX_OUTPUT_BYTES',16),patch('kingogpt.audio.asyncio.create_subprocess_exec',side_effect=observed):
            with self.assertRaises(AudioError):await convert_audio(MP3,'pcm',1.)
        self.assertTrue(processes);self.assertIsNotNone(processes[0].returncode)

    async def test_cancellation_reaps_an_active_media_process(self):
        processes=[];started=asyncio.Event();original=asyncio.create_subprocess_exec
        async def delayed(*args,**kwargs):
            process=await original(sys.executable,'-c','import time; time.sleep(10)',**kwargs)
            processes.append(process);started.set();return process
        with patch('kingogpt.audio.asyncio.create_subprocess_exec',side_effect=delayed):
            task=asyncio.create_task(convert_audio(MP3,'pcm',1.))
            await asyncio.wait_for(started.wait(),1);await asyncio.sleep(0);task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
        self.assertIsNotNone(processes[0].returncode)
