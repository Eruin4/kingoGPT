"""Caller-supplied citations reach native context with original part offsets."""
import copy
import json
import unittest
from unittest.mock import AsyncMock,patch
from fastapi.testclient import TestClient
from kingogpt.openai_server import OpenAIAPIError,ServerSettings,_prepare_chat_request,create_app
from kingogpt.tool_adapter import render_messages
from kingogpt.tool_protocol import history_transcript
from test_literal_transcript import unpack_frames
from test_openai_server import FakeProvider


def first_frame(rendered):
    start=rendered.index('The following ordered message headers retain original roles')
    return unpack_frames(rendered[start:],1)[0]

TEXT='  🌿 서울 source \\n\n'
ANNOTATIONS=[{'type':'url_citation','url':'https://example.invalid/current?q=%5Cn','title':'원문 🌿','start_index':3,'end_index':8},
    {'type':'file_citation','file_id':'file_fixture','filename':'caller.txt','index':4},
    {'type':'container_file_citation','container_id':'cntr_fixture','file_id':'file_out','filename':'result.txt','start_index':3,'end_index':8},
    {'type':'file_path','file_id':'file_path_fixture','index':1}]

def item():
    return {'type':'message','id':'msg_citations','role':'assistant','status':'completed','phase':'final_answer',
        'content':[{'type':'output_text','text':'prefix\n','annotations':[]},
                   {'type':'output_text','text':TEXT,'annotations':copy.deepcopy(ANNOTATIONS)}]}

class AnnotationHistoryTests(unittest.TestCase):
    def test_plain_renderer_uses_exact_part_frames_instead_of_losing_metadata(self):
        prior=item();self.assertEqual(first_frame(render_messages([prior])),prior)
        self.assertEqual(first_frame(history_transcript([prior])),prior)

    def test_empty_annotations_leave_existing_plain_rendering_unchanged(self):
        self.assertEqual(render_messages([{'role':'assistant','content':[{'type':'output_text','text':TEXT,'annotations':[]}]}]),'ASSISTANT\n'+TEXT)

    def test_native_modes_keep_metadata_and_original_text_with_and_without_tool_decisions(self):
        for mode in ['chat','playground','playground_vision']:
            for tools in [[],[{'type':'function','name':'record','function':{'name':'record','parameters':{'type':'object','properties':{}}}}]]:
                # Internal prepare consumes Chat-shaped definitions even for
                # a Responses input. The public conversion is covered below.
                with self.subTest(mode=mode,tools=bool(tools)):
                    prior=item();body={'model':'kingogpt','messages':[prior,{'role':'user','content':'Read citation metadata'}],'tools':tools}
                    prepared=_prepare_chat_request(body,ServerSettings(upstream_mode=mode),response_input=True)
                    for literal in [TEXT,ANNOTATIONS[0]['url'],ANNOTATIONS[0]['title']]:self.assertIn(literal,prepared['prompt'])
                    self.assertEqual(first_frame(prepared['prompt'])['content'],prior['content'])

    def test_responses_normal_stream_and_tool_paths_store_exact_input_without_fabricating_annotations(self):
        for stream in [False,True]:
            for tools in [[],[{'type':'function','name':'record','parameters':{'type':'object','properties':{}}}]]:
                with self.subTest(stream=stream,tools=bool(tools)):
                    answer=json.dumps({'tools':[],'operation':'finish','answer':'42'}) if tools else '42'
                    provider=FakeProvider(answer)
                    with TestClient(create_app(settings=ServerSettings(antislop_mode='off',tool_attempts=1),provider=provider)) as client:
                        response=client.post('/v1/responses',json={'model':'kingogpt','input':[item(),{'role':'user','content':'Next task'}],'stream':stream,'tools':tools})
                        self.assertEqual(response.status_code,200,response.text)
                        if stream:
                            events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
                            payload=next(e['response'] for e in events if e['type']=='response.completed')
                        else:payload=response.json()
                        saved=client.get('/v1/responses/'+payload['id']+'/input_items',params={'order':'asc'}).json()['data']
                        self.assertEqual(saved[0],item())
                        self.assertEqual(payload['output'][0]['content'][0]['annotations'],[])
                        self.assertEqual(first_frame(provider.calls[0]['prompt'])['content'],item()['content'])

    def test_invalid_annotation_shape_fails_before_media_or_inference(self):
        provider=FakeProvider()
        with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client,patch('kingogpt.openai_server.resolve_images',new_callable=AsyncMock) as media:
            for value in [None,False,7,'invalid',[1],[None]]:
                prior=item();prior['content'][1]['annotations']=value
                response=client.post('/v1/responses',json={'model':'kingogpt','input':[prior]})
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(response.json()['error']['param'],'input.0.content.1.annotations')
            media.assert_not_called()
        self.assertEqual(provider.calls,[])

    def test_annotations_are_assistant_responses_text_metadata(self):
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=FakeProvider())) as client:
            for role in ['user','system','developer','tool']:
                message={'role':role,'content':[{'type':'input_text','text':'fixture','annotations':ANNOTATIONS}]}
                if role=='tool':continue
                response=client.post('/v1/responses',json={'model':'kingogpt','input':[message]})
                self.assertEqual(response.status_code,400,response.text)
            response=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'assistant','content':item()['content']}]})
            self.assertEqual(response.status_code,400,response.text)

    def test_non_json_annotation_data_has_precise_error_path(self):
        for value in [[{'type':'url_citation','index':float('nan')}],[{'title':'invalid\ud800'}]]:
            prior=item();prior['content'][1]['annotations']=value
            with self.assertRaises(OpenAIAPIError) as error:
                _prepare_chat_request({'model':'kingogpt','messages':[prior]},ServerSettings(),response_input=True)
            self.assertIn('Annotations',str(error.exception))

    def test_previous_response_and_conversation_context_keep_original_citations(self):
        provider=FakeProvider('42')
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client:
            conversation=client.post('/v1/conversations',json={'items':[item()]}).json()
            first=client.post('/v1/responses',json={'model':'kingogpt','conversation':conversation['id'],'input':'First task'})
            self.assertEqual(first.status_code,200,first.text)
            self.assertEqual(first_frame(provider.calls[-1]['prompt'])['content'],item()['content'])
            second=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first.json()['id'],'input':'Next task'})
            self.assertEqual(second.status_code,200,second.text)
            self.assertEqual(first_frame(provider.calls[-1]['prompt'])['content'],item()['content'])

    def test_annotated_text_can_mix_with_literal_refusal_without_duplication(self):
        prior=item();prior['content'].insert(1,{'type':'refusal','refusal':'Earlier literal refusal\n'})
        self.assertEqual(first_frame(render_messages([prior])),prior)

    def test_citation_identifiers_are_metadata_and_do_not_resolve_or_fetch_files(self):
        provider=FakeProvider('42')
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client,patch('kingogpt.media.download_image') as download:
            response=client.post('/v1/responses',json={'model':'kingogpt','input':[item(),{'role':'user','content':'Read the metadata only'}]})
            self.assertEqual(response.status_code,200,response.text);download.assert_not_called()
