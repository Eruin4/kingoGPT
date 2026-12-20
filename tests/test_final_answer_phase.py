"""Completed exact references identify a final Responses message, including empty text."""
import json
import unittest
from fastapi.testclient import TestClient
from kingogpt.openai_server import create_app,ServerSettings
from test_answer_references import Provider,decision,response_request,chat_request

class FinalAnswerPhaseTests(unittest.TestCase):
    def test_empty_whitespace_and_nonempty_references_keep_final_phase_in_stream_and_storage(self):
        for text in ['', ' \t\n', '1|literal\n']:
            for stream in [False,True]:
                with self.subTest(text=text,stream=stream):
                    provider=Provider();provider.answers=[decision()]
                    body=response_request(text=text,stream=stream,store=True)
                    with TestClient(create_app(settings=ServerSettings(response_store_path=':memory:',antislop_mode='off'),provider=provider)) as client:
                        received=client.post('/v1/responses',json=body)
                        self.assertEqual(received.status_code,200,received.text)
                        if stream:
                            events=[json.loads(line[6:]) for line in received.text.splitlines() if line.startswith('data: ')]
                            completed=next(e['response'] for e in events if e['type']=='response.completed')
                            self.assertEqual(next(e['item'] for e in events if e['type']=='response.output_item.done')['phase'],'final_answer')
                        else:completed=received.json()
                        message=completed['output'][0]
                        self.assertEqual(message['content'][0]['text'],text)
                        self.assertEqual(message['phase'],'final_answer')
                        self.assertEqual(completed['status'],'completed')
                        restored=client.get('/v1/responses/'+completed['id']).json()
                        self.assertEqual(restored['output'],completed['output'])

    def test_chat_reference_keeps_its_existing_public_contract(self):
        provider=Provider();provider.answers=[decision()]
        body=chat_request();body['messages'][-1]['content']=json.dumps({'content':''})
        with TestClient(create_app(settings=ServerSettings(response_store_path=':memory:',antislop_mode='off'),provider=provider)) as client:
            received=client.post('/v1/chat/completions',json=body)
        self.assertEqual(received.status_code,200,received.text)
        self.assertEqual(received.json()['choices'][0]['message']['content'],'')
        self.assertNotIn('phase',received.json()['choices'][0]['message'])
