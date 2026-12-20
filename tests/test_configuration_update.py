"""Responses conversation configuration survives stored and stateless turns."""
import json
import unittest

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app


SCHEMA_TEXT = {'format': {'type': 'json_schema', 'name': 'value', 'strict': True, 'schema': {
    'type': 'object', 'properties': {'value': {'type': 'integer'}},
    'required': ['value'], 'additionalProperties': False,
}}}
PLAIN_TEXT = {'format': {'type': 'text'}}


def update(**fields):
    return {'type': 'configuration_update', **fields}


def user(text):
    return {'role': 'user', 'content': text}


class Provider:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None, *, reasoning_effort=None):
        self.calls.append((prompt, reasoning_effort))
        answer = '{"value":42}' if 'OUTPUT FORMAT:' in instruction else 'plain'
        if on_chunk is not None:
            on_chunk(answer)
        return answer


class ConfigurationUpdateTests(unittest.TestCase):
    def setUp(self):
        self.provider = Provider()
        client = TestClient(create_app(settings=ServerSettings(antislop_mode='off'), provider=self.provider))
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

    def respond(self, **body):
        response = self.client.post('/v1/responses', json={'model': 'kingogpt', **body})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_stored_and_manual_continuations_apply_latest_update_per_setting(self):
        base = {'reasoning': {'effort': 'low'}, 'text': PLAIN_TEXT}
        first = self.respond(input='Start.', **base)
        second = self.respond(previous_response_id=first['id'], input=[
            update(reasoning={'effort': 'high'}, id=None), update(text=SCHEMA_TEXT), user('Continue.'),
        ], **base)
        third = self.respond(previous_response_id=second['id'], input=[update(text=PLAIN_TEXT), user('Explain.')], **base)
        fourth = self.respond(previous_response_id=third['id'], input=[update(reasoning={'effort': 'medium'}), user('Finish.')])
        self.assertEqual(second['reasoning'], base['reasoning'])
        self.assertEqual(second['text'], SCHEMA_TEXT)
        self.assertEqual(json.loads(second['output'][0]['content'][0]['text']), {'value': 42})
        for response in (third, fourth):
            self.assertEqual(response['text'], PLAIN_TEXT)
            self.assertEqual(response['output'][0]['content'][0]['text'], 'plain')
        listed = self.client.get(f"/v1/responses/{fourth['id']}/input_items", params={'order': 'asc'}).json()['data']
        saved_updates = [item for item in listed if item['type'] == 'configuration_update']
        self.assertEqual([item.get('reasoning') for item in saved_updates], [
            {'effort': 'high'}, None, None, {'effort': 'medium'},
        ])
        self.assertEqual(len({item['id'] for item in saved_updates}), len(saved_updates))
        self.respond(input=[*listed, user('A further turn.')], store=False, **base)
        self.assertEqual([effort for _, effort in self.provider.calls], ['low', 'high', 'high', 'medium', 'medium'])
        self.assertTrue(all('configuration_update' not in prompt for prompt, _ in self.provider.calls))

    def test_conversation_items_can_change_effort_without_generating(self):
        created = self.client.post('/v1/conversations', json={'items': [update(reasoning={'effort': 'medium'})]})
        self.assertEqual(created.status_code, 200, created.text)
        conversation = created.json()['id']
        items_url = f'/v1/conversations/{conversation}/items'
        appended = self.client.post(items_url, json={'items': [update(reasoning={'effort': 'high'})]})
        self.assertEqual(appended.status_code, 200, appended.text)
        self.assertEqual(self.provider.calls, [])
        self.respond(conversation=conversation, input='Continue.')
        identity = appended.json()['data'][0]['id']
        deleted = self.client.delete(f'{items_url}/{identity}')
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.respond(conversation=conversation, input='Continue again.')
        self.assertEqual([effort for _, effort in self.provider.calls], ['high', 'medium'])

    def test_invalid_updates_and_standalone_compaction_fail_before_inference(self):
        for item, param in [
            (update(), 'input.0'),
            (update(reasoning={'effort': 'none'}), 'input.0.reasoning.effort'),
            (update(reasoning={'effort': 'high'}, status='in_progress'), 'input.0.status'),
            (update(text={'format': {'type': 'json_schema', 'name': 'invalid', 'schema': {'type': 'array'}}}),
             'input.0.text.format'),
        ]:
            with self.subTest(item=item):
                response = self.client.post('/v1/responses', json={'model': 'kingogpt', 'input': [item, user('Hi.')]})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()['error']['param'], param)
        response = self.client.post('/v1/responses/compact', json={
            'model': 'kingogpt', 'input': [update(reasoning={'effort': 'high'}), user('Compact this.')],
        })
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['error']['code'], 'unsupported_parameter')
        self.assertEqual(self.provider.calls, [])
