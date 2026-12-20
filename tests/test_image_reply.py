import argparse
import asyncio
import json
import re
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from kingogpt import api_solver, async_transport
from kingogpt.image_reply import ImageReplyFrame
from kingogpt.openai_server import ServerSettings, _prepare_chat_request, create_app
from kingogpt.tool_protocol import ToolProtocolError
from tests.test_media import URL
from tests.test_upstream_stop import PendingGeneration
from tests.test_openai_server import FakeProvider

PRELUDE = '```python\nfrom PIL import Image\n# native inspection\n```\n\n'


class FramedProvider:
    def __init__(self, answer, bad_attempts=0):
        self.answer = answer
        self.bad_attempts = bad_attempts
        self.calls = []

    async def complete_async(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt,instruction,images))
        key = re.findall(r'<(final_[0-9a-f]{32})>', prompt + (instruction or ''))[-1]
        raw = 'unframed reply' if len(self.calls)<=self.bad_attempts else PRELUDE+f'<{key}>'+self.answer+f'</{key}>'
        if on_chunk:
            for part in (PRELUDE,raw[len(PRELUDE):]):
                await on_chunk(part)
        return raw


def body(endpoint, stream=False, **extra):
    return {'model':'kingogpt','stream':stream,('input' if endpoint=='responses' else 'messages'):[
        {'role':'system','content':'Follow the application instruction.'},
        {'role':'user','content':[{'type':'text','text':'Read the image.'},
            {'type':'image_url','image_url':{'url':URL}}]},
    ],**extra}


def delivered(response,endpoint,stream):
    if not stream:
        data=response.json()
        return data['output'][0]['content'][0]['text'] if endpoint=='responses' else data['choices'][0]['message']['content']
    events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
    return ''.join(e['delta'] for e in events if e.get('type')=='response.output_text.delta') if endpoint=='responses' else ''.join(e['choices'][0]['delta'].get('content','') for e in events if 'choices' in e and e['choices'])


class ImageFrameTests(unittest.TestCase):
    def test_native_inspection_precedes_final_caller_decision_only_in_media_mode(self):
        tool={'type':'function','function':{'name':'record','parameters':{'type':'object'}}}
        settings=ServerSettings(upstream_mode='playground_vision')
        prepared=_prepare_chat_request(body('chat/completions',tools=[tool],tool_choice='required'),settings)
        self.assertIn('First inspect the actual supplied images',prepared['instruction'])
        self.assertIn('does not disable native visual inspection',prepared['instruction'])
        self.assertIn('Do not execute the caller operation itself',prepared['instruction'])
        plain=_prepare_chat_request({'model':'kingogpt','tools':[tool],
            'messages':[{'role':'user','content':'Use caller record.'}]},settings)
        self.assertIsNone(plain['image_frame'])
        self.assertNotIn('First inspect',plain['instruction'])

    def test_text_streams_keep_trailing_spaces_when_image_analysis_mode_is_selected(self):
        literal='  first line\n<!-- tools: none -->\nend  '
        for mode in ('auto','playground_vision'):
            for endpoint in ('chat/completions','responses'):
                for stream in (False,True):
                    provider=FakeProvider(literal,chunks=[literal[:-2],'  '])
                    request={'model':'kingogpt','stream':stream,
                        ('input' if endpoint=='responses' else 'messages'):[{'role':'user','content':'Return literal.'}]}
                    with TestClient(create_app(settings=ServerSettings(upstream_mode=mode),provider=provider)) as client:
                        response=client.post('/v1/'+endpoint,json=request)
                    self.assertEqual(delivered(response,endpoint,stream),literal)

    def test_only_outer_native_prelude_is_removed_and_literal_payload_is_unchanged(self):
        frame=ImageReplyFrame()
        for value in ('','  first\n<!-- tools: literal -->\nlast  ', '🐦 한글\n```python\nprint("literal")\n```\n', '<final_other>literal</final_other>'):
            for prefix in ('',PRELUDE,PRELUDE*3):
                raw=prefix+frame.opening+value+frame.closing+'\n'
                self.assertEqual(frame.unwrap(raw),value)

    def test_missing_ambiguous_or_surrounded_frames_fail_instead_of_guessing(self):
        frame=ImageReplyFrame()
        good=frame.opening+'answer'+frame.closing
        for raw in ('answer',good+good,good+' extra','extra '+good,
                    '```json\n{}\n```\n'+good, frame.opening+'truncated',
                    '<final_wrong>answer</final_wrong>',PRELUDE*129+good):
            with self.subTest(raw=raw[:70]),self.assertRaises(ToolProtocolError):
                frame.unwrap(raw)

    def test_api_both_endpoints_streams_preserve_payload_and_never_publish_native_code(self):
        value='  first\n<!-- tools: literal -->\n🐦\n```python\ncaller code\n```\nend  '
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                provider=FramedProvider(value)
                with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
                    response=client.post('/v1/'+endpoint,json=body(endpoint,stream))
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(delivered(response,endpoint,stream),value)
                self.assertNotIn('native inspection',response.text)
                self.assertNotIn('final_',response.text)
                prompt,instruction,images=provider.calls[0]
                self.assertIn('Follow the application instruction.',instruction)
                self.assertNotIn('Follow the application instruction.',prompt)
                self.assertTrue(images)

    def test_json_and_client_function_payloads_still_require_validation(self):
        tool={'type':'function','function':{'name':'record','parameters':{'type':'object','properties':{'count':{'type':'integer'}},'required':['count'],'additionalProperties':False}}}
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                provider=FramedProvider('{"count":2}')
                fmt={'response_format':{'type':'json_object'}} if endpoint!='responses' else {'text':{'format':{'type':'json_object'}}}
                with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
                    response=client.post('/v1/'+endpoint,json=body(endpoint,stream,**fmt))
                self.assertEqual(json.loads(delivered(response,endpoint,stream)),{'count':2})
        provider=FramedProvider('{"operation":"op_1","parameters":{"count":2}}')
        with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
            response=client.post('/v1/chat/completions',json=body('chat/completions',tools=[tool],tool_choice='required'))
        call=response.json()['choices'][0]['message']['tool_calls'][0]
        self.assertEqual(call['function']['name'],'record')
        self.assertEqual(json.loads(call['function']['arguments']),{'count':2})

    def test_malformed_frame_repair_is_bounded_and_failed_stream_leaks_no_reply(self):
        for endpoint in ('chat/completions','responses'):
            provider=FramedProvider('correct',bad_attempts=1)
            with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
                response=client.post('/v1/'+endpoint,json=body(endpoint))
            self.assertEqual(delivered(response,endpoint,False),'correct')
            self.assertEqual(len(provider.calls),2)
            provider=FramedProvider('unused',bad_attempts=10)
            with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
                response=client.post('/v1/'+endpoint,json=body(endpoint,True))
            self.assertIn('invalid_model_output',response.text)
            self.assertNotIn('unframed reply',response.text)
            self.assertEqual(len(provider.calls),3)

    def test_text_calls_do_not_enable_native_tool_and_image_frames_are_per_request(self):
        settings=ServerSettings(upstream_mode='playground_vision')
        first=_prepare_chat_request(body('chat/completions'),settings)
        second=_prepare_chat_request(body('chat/completions'),settings)
        self.assertNotEqual(first['image_frame'].key,second['image_frame'].key)
        text=_prepare_chat_request({'model':'kingogpt','messages':[{'role':'user','content':'hello'}]},settings)
        self.assertEqual(text['upstream_mode'],'playground')
        self.assertIsNone(text['image_frame'])
        payload=api_solver.build_payload({'id':7},'hello',argparse.Namespace(),upstream_mode=text['upstream_mode'])
        self.assertEqual(payload['tools'],[])
        native=api_solver.build_payload({'id':7},'image',argparse.Namespace(),upstream_mode=first['upstream_mode'])
        self.assertEqual(native['tools'],[{'type':'code_interpreter'}])

    def test_metadata_and_plain_stop_describe_and_apply_to_final_payload(self):
        provider=FramedProvider('kept<END>discarded')
        with TestClient(create_app(settings=ServerSettings(upstream_mode='playground_vision'),provider=provider)) as client:
            metadata=client.get('/v1/models').json()['data'][0]['kingogpt']
            response=client.post('/v1/chat/completions',json=body('chat/completions',True,stop='<END>'))
        self.assertEqual(delivered(response,'chat/completions',True),'kept')
        self.assertEqual(metadata['instruction_delivery']['images'],'native_instruction')
        self.assertEqual(metadata['image_processing'],'native_code_interpreter')
        self.assertEqual(metadata['image_streaming'],'buffered_validated')


class ImageFrameCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_image_stream_close_never_stops_a_placeholder_thread(self):
        source=PendingGeneration(1)
        calls=[]
        def route(request):
            calls.append(request)
            return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=source)
        client=httpx.AsyncClient(transport=httpx.MockTransport(route))
        with patch('kingogpt.async_transport.httpx.AsyncClient',return_value=client):
            task=asyncio.create_task(async_transport.chat_via_api('fixture-token',{'id':7},'inspect',
                argparse.Namespace(request_timeout=10),files=[{'id':'image','name':'image.png'}],upstream_mode='playground_vision'))
            await asyncio.wait_for(source.waiting.wait(),1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await asyncio.wait_for(task,2)
        self.assertTrue(source.closed)
        self.assertEqual(len(calls),1)
        request=json.loads(calls[0].content)
        self.assertEqual(request['tools'],[{'type':'code_interpreter'}])
        self.assertEqual(request['files'][0]['id'],'image')
