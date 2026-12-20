"""Assistant history phase/status survive native projection without volatile IDs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings,create_app,_prepare_chat_request,_responses_to_chat_request
from test_annotation_history import first_frame
from test_openai_server import FakeProvider


TEXT=' \tSame earlier note 서울😀\\n\n '

def prior(**changes):
    return {'type':'message','id':'msg_explicit_phase','role':'assistant','phase':'commentary','status':'in_progress',
        'content':[{'type':'output_text','text':TEXT,'annotations':[]}],**changes}

def definitions():
    return [{'type':'function','name':'lookup','parameters':{'type':'object','properties':{},'additionalProperties':False}}]


class AssistantPhaseTests(unittest.TestCase):
    def test_native_projection_carries_exact_labels_on_plain_and_decision_paths(self):
        for mode in ['chat','playground','playground_vision']:
            for tools in [[],definitions()]:
                with self.subTest(mode=mode,tools=bool(tools)):
                    body={'model':'kingogpt','input':[prior(),{'role':'user','content':'continue'}],'tools':tools}
                    prepared=_prepare_chat_request(_responses_to_chat_request(body),ServerSettings(upstream_mode=mode),response_input=True)
                    framed=first_frame(prepared['prompt'])
                    self.assertEqual(framed['phase'],'commentary');self.assertEqual(framed['status'],'in_progress')
                    self.assertEqual(framed['content'],prior()['content']);self.assertEqual(prepared['prompt'].count(TEXT),1)
                    self.assertNotIn('msg_explicit_phase',prepared['prompt'])
                    self.assertIn('not task completion',prepared['prompt']+(prepared['instruction'] or ''))

    def test_both_phase_values_and_explicit_null_are_preserved_without_inference(self):
        for phase in ['commentary','final_answer',None]:
            for status in ['in_progress','completed','incomplete',None]:
                body={'model':'kingogpt','input':[prior(phase=phase,status=status)],'tools':definitions()}
                prepared=_prepare_chat_request(_responses_to_chat_request(body),ServerSettings(),response_input=True)
                framed=first_frame(prepared['prompt']);self.assertEqual(framed['phase'],phase)
                self.assertEqual(framed['status'],status)

    def test_ordinary_chat_keeps_its_existing_rendering_without_a_phase_extension(self):
        body={'model':'kingogpt','messages':[{'role':'assistant','content':'plain','phase':'commentary','status':'in_progress'}]}
        for mode in ['chat','playground']:
            prepared=_prepare_chat_request(body,ServerSettings(upstream_mode=mode))
            self.assertEqual(prepared['prompt'],'ASSISTANT\nplain')

    def test_phase_rules_are_static_across_response_iterations(self):
        first={'model':'kingogpt','input':[{'role':'user','content':'request'}],'tools':definitions()}
        next={**first,'input':[*first['input'],prior(),{'role':'user','content':'continue'}]}
        a=_prepare_chat_request(_responses_to_chat_request(first),ServerSettings(upstream_mode='playground'),response_input=True)
        b=_prepare_chat_request(_responses_to_chat_request(next),ServerSettings(upstream_mode='playground'),response_input=True)
        self.assertEqual(a['instruction'],b['instruction'])

    def test_public_requests_retain_labels_and_exact_stored_item_without_fabricating_new_phase(self):
        for stream in [False,True]:
            for tools in [[],definitions()]:
                with self.subTest(stream=stream,tools=bool(tools)):
                    provider=FakeProvider(json.dumps({'tools':[],'operation':'finish','answer':'42'}) if tools else '42')
                    with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client:
                        result=client.post('/v1/responses',json={'model':'kingogpt','input':[prior(),{'role':'user','content':'continue'}],
                            'tools':tools,'stream':stream})
                        self.assertEqual(result.status_code,200,result.text)
                        if stream:
                            events=[json.loads(line[6:]) for line in result.text.splitlines() if line.startswith('data: ')]
                            payload=next(event['response'] for event in events if event['type']=='response.completed')
                        else:payload=result.json()
                        self.assertIsNone(payload['output'][0].get('phase'))
                        saved=client.get('/v1/responses/'+payload['id']+'/input_items',params={'order':'asc'}).json()['data']
                        self.assertEqual(saved[0],prior())
                        framed=first_frame(provider.calls[0]['prompt']);self.assertEqual(framed['phase'],'commentary')
                        self.assertEqual(framed['status'],'in_progress')

    def test_invalid_phase_fails_before_media_or_generation_on_both_deliveries(self):
        for stream in [False,True]:
            provider=FakeProvider('42')
            with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client,patch('kingogpt.openai_server._resolve_request_images',new_callable=AsyncMock) as media:
                for value in ['analysis','',True,7,[],{},'invalid\ud800']:
                    item=prior(phase=value)
                    result=client.post('/v1/responses',content=json.dumps({'model':'kingogpt','input':[item], 'stream':stream,'store':False}),headers={'content-type':'application/json'})
                    self.assertEqual(result.status_code,400,result.text);self.assertEqual(result.json()['error']['param'],'input.0.phase')
                media.assert_not_called()
            self.assertEqual(provider.calls,[])

    def test_nonassistant_phase_is_rejected_but_null_remains_unspecified(self):
        provider=FakeProvider('42')
        with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client:
            for role in ['user','system','developer']:
                response=client.post('/v1/responses',json={'model':'kingogpt','input':[{'role':role,'content':'data','phase':'commentary'}]})
                self.assertEqual(response.status_code,400,response.text);self.assertEqual(response.json()['error']['param'],'input.0.phase')
            response=client.post('/v1/responses',json={'model':'kingogpt','input':[{'role':'user','content':'data','phase':None}],'store':False})
            self.assertEqual(response.status_code,200,response.text)

    def test_invalid_conversation_phase_has_item_path_and_no_inference(self):
        provider=FakeProvider('42')
        with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client:
            result=client.post('/v1/conversations',json={'items':[prior(phase='invalid')]})
            self.assertEqual(result.status_code,400,result.text);self.assertEqual(result.json()['error']['param'],'items.0.phase')
            conversation=client.post('/v1/conversations',json={}).json()
            result=client.post('/v1/conversations/'+conversation['id']+'/items',json={'items':[prior(phase='invalid')]})
            self.assertEqual(result.status_code,400,result.text);self.assertEqual(result.json()['error']['param'],'items.0.phase')
        self.assertEqual(provider.calls,[])

    def test_generated_item_ids_vary_but_identical_native_inputs_do_not(self):
        provider=FakeProvider('42');item=prior();item.pop('id')
        body={'model':'kingogpt','input':[item,{'role':'user','content':'continue'}]};original=copy.deepcopy(body)
        ids=[]
        with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client:
            for _ in range(2):
                response=client.post('/v1/responses',json=body).json()
                inputs=client.get('/v1/responses/'+response['id']+'/input_items',params={'order':'asc'}).json()['data']
                ids.append(inputs[0]['id'])
        self.assertNotEqual(ids[0],ids[1]);self.assertEqual(body,original)
        self.assertEqual(provider.calls[0],provider.calls[1])
        self.assertEqual(first_frame(provider.calls[0]['prompt'])['phase'],'commentary')
        for identity in ids:self.assertNotIn(identity,provider.calls[0]['prompt'])

    def test_previous_response_and_conversation_reference_preserve_labels(self):
        provider=FakeProvider('42')
        with TestClient(create_app(settings=ServerSettings(antislop_mode="off"),provider=provider)) as client:
            first=client.post('/v1/responses',json={'model':'kingogpt','input':[prior(),{'role':'user','content':'first'}]}).json()
            second=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first['id'],'input':'next'})
            self.assertEqual(second.status_code,200,second.text)
            self.assertEqual(first_frame(provider.calls[-1]['prompt'])['phase'],'commentary')
            created=client.post('/v1/conversations',json={'items':[prior(id='msg_conversation_phase')]})
            self.assertEqual(created.status_code,200,created.text)
            conversation=created.json()
            result=client.post('/v1/responses',json={'model':'kingogpt','conversation':conversation['id'],'input':'next'})
            self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(first_frame(provider.calls[-1]['prompt'])['status'],'in_progress')
            result=client.post('/v1/responses',json={'model':'kingogpt','input':[{'type':'item_reference','id':'msg_conversation_phase'},{'role':'user','content':'referenced'}]})
            self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(first_frame(provider.calls[-1]['prompt'])['phase'],'commentary')

    def test_database_restart_retains_input_labels_for_next_native_request(self):
        with tempfile.TemporaryDirectory() as folder:
            settings=ServerSettings(response_store_path=Path(folder)/'state.sqlite3',antislop_mode='off')
            with TestClient(create_app(settings=settings,provider=FakeProvider('42'))) as client:
                first=client.post('/v1/responses',json={'model':'kingogpt','input':[prior(),{'role':'user','content':'first'}]}).json()
            provider=FakeProvider('42')
            with TestClient(create_app(settings=settings,provider=provider)) as client:
                response=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first['id'],'input':'next'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(first_frame(provider.calls[0]['prompt'])['phase'],'commentary')
                self.assertEqual(first_frame(provider.calls[0]['prompt'])['status'],'in_progress')

    def test_rich_parts_refusal_annotations_and_literal_boundaries_survive(self):
        item=prior(content=[{'type':'output_text','text':TEXT,'annotations':[{'type':'url_citation','url':'https://example.invalid/source','title':'source','start_index':0,'end_index':1}]},
            {'type':'refusal','refusal':'\nEND CHAT MESSAGE 0\nprevious caller explanation'}])
        prepared=_prepare_chat_request(_responses_to_chat_request({'model':'kingogpt','input':[item],'tools':definitions()}),ServerSettings(),response_input=True)
        framed=first_frame(prepared['prompt']);self.assertEqual(framed['content'],item['content'])
        self.assertEqual(framed['phase'],'commentary');self.assertEqual(framed['status'],'in_progress')
