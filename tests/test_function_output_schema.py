"""Responses output schemas are caller data throughout tool discovery."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from openai import OpenAI
from kingogpt.openai_server import ServerSettings, create_app

SCHEMA = {'type': 'object', 'properties': {'OUTPUT_CONTRACT_MARKER': {'type': 'integer'}},
          'required': ['OUTPUT_CONTRACT_MARKER'], 'additionalProperties': False}
SEARCH = {'type': 'tool_search', 'execution': 'client', 'description': 'Discover caller tools.',
          'parameters': {'type': 'object', 'properties': {'goal': {'type': 'string'}},
                         'required': ['goal'], 'additionalProperties': False}}


def function(**extra):
    return {'type': 'function', 'name': 'lookup', 'description': 'Look up caller values.',
            'parameters': {'type': 'object', 'properties': {'key': {'type': 'string'}},
                           'required': ['key'], 'additionalProperties': False},
            'strict': False, **extra}


def decision(number=1, **parameters):
    return json.dumps({'operation': f'op_{number}', 'parameters': parameters})


class Provider:
    def __init__(self):
        self.answers = []
        self.prompts = []

    def complete(self, prompt, instruction=None, on_chunk=None, **kwargs):
        self.prompts.append(prompt + (instruction or ''))
        return self.answers.pop(0)


class FunctionOutputSchemaTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.provider = Provider()
        self.app = create_app(settings=ServerSettings(response_store_path=root/'responses.sqlite3',
                              tool_attempts=1, antislop_mode='off'), provider=self.provider)
        self.http = self.enterContext(TestClient(self.app, headers={'Authorization': 'Bearer fixture'}))
        self.sdk = OpenAI(api_key='fixture', base_url='http://testserver/v1', http_client=self.http,
                          max_retries=0, _strict_response_validation=True)

    def test_real_sdk_eager_schema_reaches_model_and_survives_response_storage(self):
        self.provider.answers = [decision(key='sample')]
        first = self.sdk.responses.create(model='kingogpt', input='Read sample.',
                                          tools=[function(output_schema=SCHEMA)], tool_choice='required')
        self.assertEqual(first.tools[0].output_schema, SCHEMA)
        self.assertEqual(first.output[0].type, 'function_call')
        self.assertIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])
        saved = self.sdk.responses.retrieve(first.id)
        self.assertEqual(saved.tools[0].output_schema, SCHEMA)
        self.provider.answers = ['The caller returned 42.']
        result = self.sdk.responses.create(model='kingogpt', previous_response_id=first.id,
            tools=[function(output_schema=SCHEMA)], tool_choice='none', input=[{
                'type': 'function_call_output', 'call_id': first.output[0].call_id,
                'output': '{"OUTPUT_CONTRACT_MARKER":42}',
            }])
        self.assertEqual(result.output_text, 'The caller returned 42.')
        self.assertIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])

    def test_empty_schema_is_distinct_from_absent_or_null(self):
        for schema, expected in [(None, False), ({}, True)]:
            with self.subTest(schema=schema):
                self.provider.answers = [decision(key='sample')]
                tool = function(output_schema=schema)
                response = self.sdk.responses.create(model='kingogpt', input='Lookup.', tools=[tool],
                                                     tool_choice='required', store=False)
                self.assertEqual(response.output[0].type, 'function_call')
                self.assertEqual('Expected function result JSON schema:' in self.provider.prompts[-1], expected)

    def test_invalid_output_schemas_fail_before_inference_or_media(self):
        invalid = ['bad', 1, False, [], {'type': 'not-a-json-schema-type'},
                   {'$ref': 'https://example.invalid/schema'}]
        with patch('kingogpt.media.download_image', new_callable=AsyncMock) as download:
            for schema in invalid:
                with self.subTest(schema=schema):
                    response = self.http.post('/v1/responses', json={
                        'model': 'kingogpt', 'input': [{'role': 'user', 'content': [
                            {'type': 'input_image', 'image_url': 'https://example.com/image.png'}]}],
                        'tools': [function(output_schema=schema)], 'background': True,
                    })
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json()['error']['param'], 'tools.0.output_schema')
            download.assert_not_awaited()
        self.assertEqual(self.provider.prompts, [])

    def test_invalid_namespace_member_reports_member_path(self):
        group = {'type': 'namespace', 'name': 'crm', 'description': 'Caller data.',
                 'tools': [function(output_schema=[])]}
        response = self.http.post('/v1/responses', json={'model': 'kingogpt', 'input': 'x', 'tools': [group]})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['error']['param'], 'tools.0.tools.0.output_schema')
        self.assertEqual(self.provider.prompts, [])

    def _search(self, tool):
        self.provider.answers = [decision(goal='find lookup')]
        response = self.sdk.responses.create(model='kingogpt', input='Find lookup.',
            tools=[SEARCH, tool], tool_choice='required')
        self.assertEqual(response.output[0].type, 'tool_search_call')
        return response

    def test_client_search_hides_schema_until_discovered_and_preserves_it(self):
        tool = function(output_schema=SCHEMA, defer_loading=True)
        first = self._search(tool)
        self.assertNotIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])
        self.provider.answers = [decision(2, key='sample')]
        second = self.sdk.responses.create(model='kingogpt', previous_response_id=first.id,
            tools=[SEARCH, tool], tool_choice='required', input=[{
                'type': 'tool_search_output', 'execution': 'client',
                'call_id': first.output[0].call_id, 'tools': [tool],
            }])
        self.assertEqual(second.output[0].type, 'function_call')
        self.assertIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])
        replay = self.sdk.responses.input_items.list(second.id, order='asc').data
        loaded = next(x for x in replay if x.type == 'tool_search_output')
        self.assertEqual(loaded.tools[0].output_schema, SCHEMA)

    def test_conflicting_discovered_output_schema_fails_before_inference(self):
        tool = function(output_schema=SCHEMA, defer_loading=True)
        first = self._search(tool)
        changed = {'type': 'object', 'properties': {'OTHER': {'type': 'string'}}}
        calls_before = len(self.provider.prompts)
        response = self.http.post('/v1/responses', json={
            'model': 'kingogpt', 'previous_response_id': first.id, 'tools': [SEARCH, tool],
            'tool_choice': 'required', 'input': [{
                'type': 'tool_search_output', 'execution': 'client',
                'call_id': first.output[0].call_id,
                'tools': [function(output_schema=changed, defer_loading=True)],
            }],
        })
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(len(self.provider.prompts), calls_before)

    def test_hosted_search_returns_schema_and_shows_it_only_after_loading(self):
        tool = function(output_schema=SCHEMA, defer_loading=True)
        self.provider.answers = [decision(paths=['lookup']), decision(key='sample')]
        result = self.sdk.responses.create(model='kingogpt', input='Look up sample.',
                                           tools=[{'type': 'tool_search'}, tool], tool_choice='required')
        self.assertEqual([x.type for x in result.output], ['tool_search_call', 'tool_search_output', 'function_call'])
        self.assertEqual(result.output[1].tools[0].output_schema, SCHEMA)
        self.assertNotIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[0])
        self.assertIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[1])

    def test_missing_and_null_schema_are_equivalent_for_rediscovery(self):
        tool = function(defer_loading=True)
        first = self._search(tool)
        self.provider.answers = [decision(2, key='sample')]
        response = self.sdk.responses.create(model='kingogpt', previous_response_id=first.id,
            tools=[SEARCH, tool], tool_choice='required', input=[{
                'type': 'tool_search_output', 'execution': 'client',
                'call_id': first.output[0].call_id,
                'tools': [function(output_schema=None, defer_loading=True)],
            }])
        self.assertEqual(response.output[0].type, 'function_call')

    def test_namespaced_function_schema_reaches_model(self):
        group = {'type': 'namespace', 'name': 'crm', 'description': 'Caller data.',
                 'tools': [function(output_schema=SCHEMA)]}
        self.provider.answers = [decision(key='sample')]
        result = self.sdk.responses.create(model='kingogpt', input='Lookup.', tools=[group], tool_choice='required')
        self.assertEqual((result.output[0].type, result.output[0].namespace), ('function_call', 'crm'))
        self.assertIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])

    def test_invalid_schema_in_added_or_discovered_tool_fails_at_its_own_path(self):
        added = self.http.post('/v1/responses', json={'model': 'kingogpt', 'input': [{
            'type': 'additional_tools', 'role': 'developer', 'tools': [function(output_schema=[])],
        }]})
        self.assertEqual(added.status_code, 400, added.text)
        self.assertEqual(added.json()['error']['param'], 'input.0.tools.0.output_schema')
        self.assertEqual(self.provider.prompts, [])
        tool = function(defer_loading=True)
        first = self._search(tool)
        before = len(self.provider.prompts)
        discovered = self.http.post('/v1/responses', json={'model': 'kingogpt',
            'previous_response_id': first.id, 'tools': [SEARCH, tool], 'input': [{
                'type': 'tool_search_output', 'execution': 'client', 'call_id': first.output[0].call_id,
                'tools': [function(output_schema='invalid', defer_loading=True)],
            }]})
        self.assertEqual(discovered.status_code, 400, discovered.text)
        self.assertEqual(discovered.json()['error']['param'], 'input.2.tools.0.output_schema')  # Stored items precede this output.
        self.assertEqual(len(self.provider.prompts), before)

    def test_json_boolean_and_number_schemas_remain_distinct(self):
        tool = function(output_schema={'enum': [True]}, defer_loading=True)
        first = self._search(tool)
        before = len(self.provider.prompts)
        response = self.http.post('/v1/responses', json={'model': 'kingogpt',
            'previous_response_id': first.id, 'tools': [SEARCH, tool], 'input': [{
                'type': 'tool_search_output', 'execution': 'client', 'call_id': first.output[0].call_id,
                'tools': [function(output_schema={'enum': [1]}, defer_loading=True)],
            }]})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(len(self.provider.prompts), before)

    def test_omitted_and_null_schema_produce_identical_operation_prompts(self):
        from kingogpt.openai_server import _normalize_tools, _responses_tools_to_chat_tools
        from kingogpt.tool_protocol import decision_prompt
        messages = [{'role': 'user', 'content': 'Look up sample.'}]
        absent = _normalize_tools(_responses_tools_to_chat_tools([function()]), response_input=True)
        null = _normalize_tools(_responses_tools_to_chat_tools([function(output_schema=None)]), response_input=True)
        self.assertEqual(decision_prompt(messages, absent, 'required'), decision_prompt(messages, null, 'required'))

    def test_chat_does_not_gain_an_undocumented_output_schema_protocol(self):
        self.provider.answers = [decision(key='sample')]
        spec = {k: v for k, v in function(output_schema=SCHEMA).items() if k != 'type'}
        result = self.http.post('/v1/chat/completions', json={'model': 'kingogpt',
            'messages': [{'role': 'user', 'content': 'Lookup.'}],
            'tools': [{'type': 'function', 'function': spec}], 'tool_choice': 'required'})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertNotIn('OUTPUT_CONTRACT_MARKER', self.provider.prompts[-1])

    def test_invalid_unicode_schema_fails_as_a_parameter_error(self):
        request = {'model': 'kingogpt', 'input': 'x',
                   'tools': [function(output_schema={'description': '\ud800'})]}
        response = self.http.post('/v1/responses', content=json.dumps(request).encode('ascii'),
                                  headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['error']['param'], 'tools.0.output_schema')
        self.assertEqual(self.provider.prompts, [])

    def test_schema_with_local_reference_is_kept_in_model_context(self):
        schema = {'$defs': {'value': {'type': 'integer'}}, '$ref': '#/$defs/value'}
        self.provider.answers = [decision(key='sample')]
        response = self.sdk.responses.create(model='kingogpt', input='Lookup.',
            tools=[function(output_schema=schema)], tool_choice='required', store=False)
        self.assertEqual(response.tools[0].output_schema, schema)
        self.assertIn('#/$defs/value', self.provider.prompts[-1])

    def test_openapi_version_matches_package_version(self):
        import importlib.metadata
        import re
        import kingogpt
        root = Path(kingogpt.__file__).resolve().parent.parent
        project = root / 'pyproject.toml'
        if project.exists():
            match = re.search(r'^version\s*=\s*"([^"]+)"', project.read_text(), re.MULTILINE)
            self.assertIsNotNone(match)
            expected = match.group(1)
        else:
            expected = importlib.metadata.version('kingogpt')
        self.assertEqual(self.app.openapi()['info']['version'], expected)
