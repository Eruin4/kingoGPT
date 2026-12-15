"""Native audio transport and bounded, fixed media conversion; no caller tools."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import io
import json
import math
import re
import shutil
import wave

import httpx
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from python_multipart.exceptions import MultipartParseError

from kingogpt.file_uploads import _CompleteParser
from kingogpt.exceptions import AuthenticationError


SPEECH_DEPLOYMENT = 'gpt-4o-mini-tts-gs-2025-12-15'
TRANSCRIPTION_DEPLOYMENT = 'gpt-4o-mini-transcribe-gs-2025-12-15'
AUDIO_URL = 'https://kingogpt.skku.edu/v2/athena/audios/m1'
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_NATIVE_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 256 * 1024 * 1024
VOICES = frozenset({'alloy','echo','fable','onyx','nova','shimmer'})
MIME = {'mp3':'audio/mpeg','opus':'audio/ogg','aac':'audio/aac',
        'flac':'audio/flac','wav':'audio/wav','pcm':'audio/pcm'}
INPUT_EXTENSIONS = frozenset({'flac','mp3','mp4','mpeg','mpga','m4a','ogg','wav','webm','aac'})


class AudioError(ValueError):
    def __init__(self, message, *, param=None, code='invalid_request_error', status=400):
        super().__init__(message)
        self.param, self.code, self.status = param, code, status


@dataclass(frozen=True)
class Speech:
    model: str
    input: str
    voice: str
    response_format: str = 'mp3'
    speed: float = 1.0


def speech_options(body):
    unknown = set(body)-{'model','input','voice','response_format','speed','stream_format'}
    if unknown:
        raise AudioError('Unsupported speech parameter.', param=sorted(unknown)[0], code='unsupported_parameter')
    for key in ('model','input','voice'):
        if not isinstance(body.get(key),str) or not body[key].strip():
            raise AudioError('Speech requires nonempty model, input and voice strings.', param=key)
    if len(body['input']) > 4096:
        raise AudioError('Speech input exceeds 4096 characters.', param='input')
    try: body['input'].encode('utf-8')
    except UnicodeError:
        raise AudioError('Speech input must contain valid Unicode.',param='input') from None
    if body['voice'] not in VOICES:
        raise AudioError('The native speech backend supports alloy, echo, fable, onyx, nova and shimmer.', param='voice', code='unsupported_parameter')
    format = body.get('response_format','mp3')
    if not isinstance(format,str) or format not in MIME:
        raise AudioError('Unsupported speech response format.',param='response_format',code='unsupported_parameter')
    speed = body.get('speed',1.0)
    if not isinstance(speed,(int,float)) or isinstance(speed,bool) or not .25 <= speed <= 4 or not math.isfinite(speed):
        raise AudioError('Speech speed must be a number between 0.25 and 4.',param='speed')
    if body.get('stream_format','audio') != 'audio':
        raise AudioError('Native speech supports binary audio delivery, not SSE speech events.',param='stream_format',code='unsupported_parameter')
    return Speech(body['model'],body['input'],body['voice'],format,float(speed))


@dataclass(frozen=True)
class Transcription:
    model: str
    filename: str
    content_type: str
    data: bytes
    fields: dict
    response_format: str


async def read_transcription(request):
    max_body = MAX_UPLOAD_BYTES + 262144
    length = request.headers.get('content-length')
    if length is not None and (not length.isascii() or not length.isdigit() or len(length)>12 or int(length)>max_body):
        raise AudioError('Audio upload body exceeds the gateway limit or has an invalid length.',param='file',code='file_size_exceeded',status=413)
    if not request.headers.get('content-type','').lower().startswith('multipart/form-data;'):
        raise AudioError('Transcription requires multipart/form-data.',param='file')
    async def bounded():
        total=0
        async for chunk in request.stream():
            total+=len(chunk)
            if total>max_body:
                raise AudioError('Audio upload exceeds the gateway limit.',param='file',code='file_size_exceeded',status=413)
            yield chunk
    parser=_CompleteParser(request.headers,bounded(),max_files=1,max_fields=8,max_part_size=131072)
    try: form=await parser.parse()
    except (MultiPartException,ValueError,MultipartParseError) as exc:
        if isinstance(exc,AudioError):raise
        raise AudioError('Malformed or excessive transcription upload.',param='file') from None
    try:
        entries=form.multi_items();values=dict(entries)
        allowed={'file','model','prompt','language','temperature','response_format','stream'}
        if len(entries)!=len(values):
            raise AudioError('Transcription fields must be unique.',param='body')
        unknown=set(values)-allowed
        if unknown:
            raise AudioError('Unsupported transcription parameter.',param=sorted(unknown)[0],code='unsupported_parameter')
        model=values.get('model')
        if not isinstance(model,str) or not model:
            raise AudioError('Transcription requires a model.',param='model')
        uploaded=values.get('file')
        if not isinstance(uploaded,UploadFile):
            raise AudioError('Provide one binary audio file.',param='file')
        filename=uploaded.filename
        if (not isinstance(filename,str) or not filename or len(filename)>255 or any(c in filename for c in ('/','\\'))
                or any(ord(c)<32 or ord(c)==127 for c in filename)):
            raise AudioError('Audio filename must be a basename of at most 255 characters.',param='file')
        try: filename.encode('utf-8')
        except UnicodeError:raise AudioError('Audio filename must contain valid Unicode.',param='file') from None
        if filename.rsplit('.',1)[-1].lower() not in INPUT_EXTENSIONS or '.' not in filename:
            raise AudioError('Unsupported audio file extension.',param='file',code='unsupported_parameter')
        format=values.get('response_format','json')
        if format not in ('json','text'):
            raise AudioError('This native transcription model supports json and text responses; timestamps and diarization are unavailable.',param='response_format',code='unsupported_parameter')
        if values.get('stream','false')!='false':
            raise AudioError('Native transcription streaming is unavailable.',param='stream',code='unsupported_parameter')
        fields={}
        for key in ('prompt','language','temperature'):
            if key not in values:continue
            value=values[key]
            if not isinstance(value,str):raise AudioError('Transcription options must be form strings.',param=key)
            try:value.encode('utf-8')
            except UnicodeError:raise AudioError('Transcription options must contain valid Unicode.',param=key) from None
            fields[key]=value
        if 'language' in fields and not re.fullmatch('[a-zA-Z]{2}',fields['language']):
            raise AudioError('Language must be an ISO-639-1 two-letter code.',param='language')
        if 'temperature' in fields:
            try:temperature=float(fields['temperature'])
            except ValueError:temperature=float('nan')
            if not math.isfinite(temperature) or not 0<=temperature<=1:
                raise AudioError('Transcription temperature must be between 0 and 1.',param='temperature')
        data=await uploaded.read(MAX_UPLOAD_BYTES+1)
        if not data or len(data)>MAX_UPLOAD_BYTES:
            raise AudioError('Audio file must be nonempty and at most 25 MiB.',param='file',code='file_size_exceeded',status=413)
        return Transcription(model,filename,uploaded.content_type or 'application/octet-stream',data,fields,format)
    finally:await form.close()


async def bounded_json(request):
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>32768:
            raise AudioError('Speech JSON body exceeds 32 KiB.',param='body',status=413,code='request_too_large')
        data.extend(chunk)
    try:body=json.loads(data)
    except (ValueError,UnicodeError,RecursionError):raise AudioError('Invalid speech JSON body.',param='body') from None
    if not isinstance(body,dict):raise AudioError('Speech body must be a JSON object.',param='body')
    return body


async def _read_bounded(response,limit):
    data=bytearray()
    async for chunk in response.aiter_bytes():
        if len(data)+len(chunk)>limit:
            raise AudioError('Native audio response exceeds the gateway limit.',status=502,code='upstream_audio_too_large')
        data.extend(chunk)
    return bytes(data)


class NativeAudioProvider:
    def __init__(self,credentials,*,speech_deployment=SPEECH_DEPLOYMENT,transcription_deployment=TRANSCRIPTION_DEPLOYMENT,timeout=120):
        self.credentials=credentials
        self.speech_deployment=speech_deployment
        self.transcription_deployment=transcription_deployment
        self.timeout=timeout

    async def _request(self,path,*,json_body=None,form=None,file=None):
        _,token,_,_=await asyncio.to_thread(self.credentials)
        for attempt in range(2):
            async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout,connect=10)) as client:
                kwargs={'json':json_body} if json_body is not None else {'data':form,'files':{'file':file}}
                async with client.stream('POST',AUDIO_URL+path,headers={'Authorization':'Bearer '+token},**kwargs) as response:
                    if response.status_code in (401,403):
                        if attempt:
                            raise AuthenticationError('Native audio authentication could not be refreshed.')
                    else:
                        response.raise_for_status()
                        return await _read_bounded(response,MAX_NATIVE_BYTES),response.headers.get('content-type','')
            _,token,_,_=await asyncio.to_thread(self.credentials,rejected_token=token)

    async def speech(self,options):
        if (options.response_format!='mp3' or options.speed!=1) and shutil.which('ffmpeg') is None:
            raise AudioError('Audio conversion is unavailable; install FFmpeg or request MP3 at speed 1.',status=503,code='audio_conversion_unavailable')
        # Native WAV responses were headerless. Always obtain verified MP3 and
        # perform declared format/speed transformations on those actual bytes.
        body={'provider_type':'azure','operation_type':'chat','model':self.speech_deployment,
              'input':options.input,'voice':options.voice,'response_format':'mp3','speed':1.0}
        data,content_type=await self._request('/speech',json_body=body)
        mime=content_type.split(';',1)[0].strip().lower()
        mp3_frame=(len(data)>=4 and data[0]==255 and data[1]&224==224 and data[1]&6==2 and data[1]&24!=8)
        if mime not in ('audio/mpeg','audio/mp3','application/octet-stream') or len(data)<10 or not (data.startswith(b'ID3') or mp3_frame):
            raise AudioError('Native speech did not return MP3 audio.',status=502,code='invalid_upstream_audio')
        return await convert_audio(data,options.response_format,options.speed),MIME[options.response_format]

    async def transcribe(self,upload):
        form={'provider_type':'azure','operation_type':'chat','model':self.transcription_deployment,'response_format':'json',**upload.fields}
        data,_=await self._request('/transcriptions',form=form,file=(upload.filename,upload.data,upload.content_type))
        try:
            body=json.loads(data)
            if not isinstance(body,dict) or not isinstance(body.get('text'),str):raise ValueError()
            result={k:body[k] for k in ('text','usage','logprobs') if k in body}
            json.dumps(result,ensure_ascii=False,allow_nan=False).encode('utf-8')
            return result
        except (ValueError,TypeError,UnicodeError):
            raise AudioError('Native transcription returned an invalid response.',status=502,code='invalid_upstream_audio') from None


def _tempo(speed):
    factors=[]
    while speed<.5:factors.append(.5);speed/=.5
    while speed>2:factors.append(2.);speed/=2
    if speed!=1:factors.append(speed)
    return ','.join('atempo='+format(value,'.12g') for value in factors)


async def convert_audio(data,format,speed):
    if format=='mp3' and speed==1:return data
    executable=shutil.which('ffmpeg')
    if executable is None:
        raise AudioError('Audio conversion is unavailable; install FFmpeg or request MP3 at speed 1.',status=503,code='audio_conversion_unavailable')
    codecs={'mp3':['-c:a','libmp3lame','-f','mp3'], 'opus':['-c:a','libopus','-f','ogg'],
            'aac':['-c:a','aac','-f','adts'],'flac':['-c:a','flac','-f','flac'],
            'wav':['-c:a','pcm_s16le','-ar','24000','-ac','1','-f','s16le'],
            'pcm':['-c:a','pcm_s16le','-ar','24000','-ac','1','-f','s16le']}
    args=[executable,'-hide_banner','-loglevel','error','-nostdin','-xerror','-protocol_whitelist','pipe','-f','mp3','-i','pipe:0','-map','0:a:0','-vn','-sn','-dn']
    if speed!=1:args+=['-af',_tempo(speed)]
    args+=codecs[format]+['pipe:1']
    process=await asyncio.create_subprocess_exec(*args,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL)
    async def write():
        try:process.stdin.write(data);await process.stdin.drain()
        except (BrokenPipeError,ConnectionResetError):pass
        finally:process.stdin.close()
    writer=asyncio.create_task(write());output=bytearray()
    try:
        while True:
            chunk=await process.stdout.read(65536)
            if not chunk:break
            output.extend(chunk)
            if len(output)>MAX_OUTPUT_BYTES:
                raise AudioError('Converted audio exceeds the gateway limit.',status=502,code='audio_output_too_large')
        await writer
        if await process.wait()!=0 or not output:
            raise AudioError('Native speech could not be converted to the requested format.',status=502,code='invalid_upstream_audio')
    finally:
        writer.cancel()
        try:
            with suppress(asyncio.CancelledError):await writer
        finally:
            if process.returncode is None:
                process.kill();await process.wait()
    if format=='wav':
        target=io.BytesIO()
        with wave.open(target,'wb') as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(24000);wav.writeframes(output)
        return target.getvalue()
    return bytes(output)
