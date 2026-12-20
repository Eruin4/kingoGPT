"""Native model selection stays explicit, isolated and truthful about identity."""
import argparse
import asyncio
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import httpx
import requests

from kingogpt import api_solver, shared
from kingogpt.client import KingoGPTClient
from kingogpt.exceptions import AuthenticationError
from kingogpt.native_models import DEFAULT_NATIVE_MODEL, LEGACY_NATIVE_MODEL, TERRA_NATIVE_MODEL, NativeModelConfig
from kingogpt.openai_server import KingoGPTProvider, ServerSettings, create_app
from test_media import URL
from test_openai_server import FakeProvider


ALTERNATE = NativeModelConfig('azure', 'gpt-5.1', 'gpt-5.1-gs-2025-11-13')


def frame(text='fixture answer'):
    return 'data: '+json.dumps({'code':'200','data':{'documents':[{
        'replies':{'type':'text','text':text}, 'is_sse_finished':True,
        'finish_reason':'stop',
    }]}})+'\n\n'


class NativeModelConfigTests(unittest.TestCase):
    def test_opt_in_aliases_route_models_on_one_gateway(self):
        settings = ServerSettings(enable_gpt61_aliases=True, native_reasoning_effort='medium', antislop_mode='off')
        sol, terra = DEFAULT_NATIVE_MODEL, TERRA_NATIVE_MODEL
        calls = []
        original_client = httpx.AsyncClient

        def route(request):
            body = json.loads(request.content)
            calls.append(body['llms']['model_config'])
            answer = ('{"summary":"Earlier arithmetic work."}' if 'Create a concise factual checkpoint' in body['instruction']
                      else 'fixture answer')
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, content=frame(answer))

        with (patch.object(KingoGPTProvider, '_credentials', return_value=({}, 'fixture', {}, {'id': 7})),
              patch('kingogpt.async_transport.httpx.AsyncClient',
                    side_effect=lambda **kw: original_client(transport=httpx.MockTransport(route), **kw)),
              TestClient(create_app(settings=settings)) as client):
            models = {model['id']: model['kingogpt'] for model in client.get('/v1/models').json()['data']}
            self.assertEqual(set(models), {'kingogpt', sol.model_name, terra.model_name, 'kingogpt-tts', 'kingogpt-transcribe'})
            for native in (sol, terra):
                fetched = client.get(f'/v1/models/{native.model_name}').json()['kingogpt']
                self.assertEqual(fetched, models[native.model_name])
                self.assertEqual(fetched['native_model']['requested_selector'], native.as_dict())
                self.assertEqual(fetched['upstream_mode'], 'playground_vision')

            first = client.post('/v1/responses', json={'model': 'kingogpt', 'input': 'Start.'}).json()
            self.assertEqual(first['model'], 'kingogpt')
            follow = client.post('/v1/responses', json={'model': terra.model_name, 'input': 'Continue.',
                'previous_response_id': first['id'], 'reasoning': {'effort': 'high'}}).json()
            self.assertEqual(follow['model'], terra.model_name)
            self.assertEqual(client.get(f"/v1/responses/{follow['id']}").json(), follow)

            chat = client.post('/v1/chat/completions', json={'model': sol.model_name, 'stream': True,
                'messages': [{'role': 'user', 'content': 'Start.'}], 'reasoning_effort': 'low'})
            self.assertEqual(chat.status_code, 200, chat.text)
            chunks = [json.loads(line[6:]) for line in chat.text.splitlines()
                      if line.startswith('data: {')]
            self.assertTrue(chunks)
            self.assertTrue(all(chunk['model'] == sol.model_name for chunk in chunks))

            compact = client.post('/v1/responses/compact', json={'model': terra.model_name,
                                                                 'previous_response_id': follow['id']})
            self.assertEqual(compact.status_code, 200, compact.text)
            inputs = [*compact.json()['output'], {'role': 'user', 'content': 'Continue.'}]
            incompatible = client.post('/v1/responses', json={'model': sol.model_name, 'input': inputs})
            self.assertEqual(incompatible.status_code, 400, incompatible.text)
            self.assertEqual(incompatible.json()['error']['code'], 'invalid_compaction')
            background = client.post('/v1/responses', json={'model': terra.model_name, 'input': inputs,
                                                             'background': True, 'stream': True})
            self.assertEqual(background.status_code, 200, background.text)
            events = [json.loads(line[6:]) for line in background.text.splitlines() if line.startswith('data: {')]
            completed, = [event['response'] for event in events if event['type'] == 'response.completed']
            self.assertTrue(all(event['response']['model'] == terra.model_name for event in events if 'response' in event))
            self.assertEqual(client.get(f"/v1/responses/{completed['id']}").json()['model'], terra.model_name)

            def checkpoint_for(response_id):
                items = client.get(f'/v1/responses/{response_id}/input_items').json()['data']
                checkpoint, = [item for item in items if item['type'] == 'compaction']
                return checkpoint

            original = checkpoint_for(completed['id'])
            switched_request = {'model': sol.model_name, 'previous_response_id': completed['id'], 'input': 'Switch model.'}
            switched = client.post('/v1/responses', json=switched_request)
            self.assertEqual(switched.status_code, 200, switched.text)
            switched_id = switched.json()['id']
            rebound = checkpoint_for(switched_id)
            self.assertEqual(rebound['id'], original['id'])
            self.assertNotEqual(rebound['encrypted_content'], original['encrypted_content'])
            self.assertEqual(checkpoint_for(completed['id']), original)
            denied = client.post('/v1/responses', json=switched_request, headers={'Authorization': 'Bearer other'})
            self.assertEqual(denied.json()['error']['code'], 'previous_response_not_found')

            compacted = client.post('/v1/responses', json={'model': sol.model_name, 'previous_response_id': switched_id,
                                                           'input': [{'type': 'compaction_trigger'}]})
            self.assertEqual(compacted.status_code, 200, compacted.text)
            self.assertEqual(compacted.json()['output'][0]['type'], 'compaction')
            continued = client.post('/v1/responses', json={'model': terra.model_name, 'input': 'Switch back.',
                                                            'previous_response_id': compacted.json()['id']})
            self.assertEqual(continued.status_code, 200, continued.text)
            self.assertEqual(continued.json()['model'], terra.model_name)

            for unknown in ('missing', 'kingogpt-tts', {'name': 'invalid'}):
                rejected = client.post('/v1/responses', json={'model': unknown, 'input': 'Unknown'})
                self.assertEqual(rejected.status_code, 404, rejected.text)
                self.assertEqual(rejected.json()['error']['code'], 'model_not_found')

        self.assertEqual(calls, [{**native.as_dict(), 'reasoning_effort': effort} for native, effort in (
            (sol, 'medium'), (terra, 'high'), (sol, 'low'), (terra, 'medium'),
            (terra, 'medium'), (sol, 'medium'), (sol, 'medium'), (terra, 'medium'),
        )])

    def test_alias_configuration_preserves_primary_route_and_text_only_mode(self):
        with patch.dict(os.environ, {'KINGOGPT_ENABLE_GPT61_ALIASES': 'true'}, clear=True):
            self.assertTrue(ServerSettings.from_env().enable_gpt61_aliases)
        with patch.dict(os.environ, {'KINGOGPT_ENABLE_GPT61_ALIASES': 'unexpected'}):
            with self.assertRaisesRegex(ValueError, 'KINGOGPT_ENABLE_GPT61_ALIASES'):
                ServerSettings.from_env()
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            ServerSettings(enable_gpt61_aliases=True, model_id=TERRA_NATIVE_MODEL.model_name)
        settings = ServerSettings(enable_gpt61_aliases=True, upstream_mode='playground', model_id=DEFAULT_NATIVE_MODEL.model_name)
        with TestClient(create_app(settings=settings)) as client:
            models = client.get('/v1/models').json()['data']
            self.assertEqual([model['id'] for model in models[:2]], ['gpt-6.1-sol', 'gpt-6.1-terra'])
            self.assertTrue(all(model['kingogpt']['modalities'] == ['text'] for model in models[:2]))

    def test_request_effort_overrides_default_on_both_endpoints(self):
        settings = ServerSettings(native_reasoning_effort='medium', antislop_mode='off')
        provider = KingoGPTProvider(settings)
        seen = []
        original_client = httpx.AsyncClient

        def route(request):
            seen.append(json.loads(request.content)['llms']['model_config']['reasoning_effort'])
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, content=frame())

        with (patch.object(provider, '_credentials', return_value=({}, 'fixture', {}, {'id': 7})),
              patch('kingogpt.async_transport.httpx.AsyncClient',
                    side_effect=lambda **kw: original_client(transport=httpx.MockTransport(route), **kw)),
              TestClient(create_app(settings=settings, provider=provider)) as client):
            chat = client.post('/v1/chat/completions', json={
                'model': 'kingogpt', 'messages': [{'role': 'user', 'content': 'Hello'}],
                'reasoning_effort': 'low', 'stream': True,
            })
            self.assertEqual(chat.status_code, 200, chat.text)
            self.assertIn('fixture answer', chat.text)
            response = client.post('/v1/responses', json={
                'model': 'kingogpt', 'input': 'Hello', 'reasoning': {'effort': 'high', 'summary': None},
            })
            self.assertEqual(response.status_code, 200, response.text)
            previous = response.json()
            self.assertEqual(previous['reasoning']['effort'], 'high')
            followup = client.post('/v1/responses', json={
                'model': 'kingogpt', 'input': 'Continue', 'previous_response_id': previous['id'],
            })
            self.assertEqual(followup.status_code, 200, followup.text)
        self.assertEqual(seen, ['low', 'high', 'medium'])

    def test_explicit_media_effort_is_forwarded_without_changing_media_default(self):
        for model in (DEFAULT_NATIVE_MODEL, TERRA_NATIVE_MODEL):
            settings = ServerSettings(native_model_config=model, upstream_mode='playground_vision',
                                      native_reasoning_effort='medium', antislop_mode='off')
            body = {'model': 'kingogpt', 'store': False, 'input': [{'role': 'user', 'content': [
                {'type': 'input_image', 'image_url': URL},
            ]}]}
            provider = KingoGPTProvider(settings)
            seen = []

            async def media_reply(token, user, prompt, args, *, upstream_mode, **kwargs):
                payload = api_solver.build_payload(user, prompt, args, upstream_mode=upstream_mode)
                seen.append(payload['llms']['model_config'].get('reasoning_effort'))
                begin = prompt.rsplit('<final_', 1)[1].partition('>')[0]
                return f'<final_{begin}>fixture answer</final_{begin}>'

            with (self.subTest(model=model.model_name),
                  patch.object(provider, '_credentials', return_value=({}, 'fixture', {}, {'id': 7})),
                  patch('kingogpt.openai_server.upload_images_async', return_value=[{'id': 1, 'name': 'fixture.png'}]),
                  patch('kingogpt.async_transport.chat_via_api', side_effect=media_reply),
                  TestClient(create_app(settings=settings, provider=provider)) as client):
                for options in ({'reasoning': {'effort': 'high'}}, {}):
                    reply = client.post('/v1/responses', json={**body, **options})
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertEqual(reply.json()['output'][0]['content'][0]['text'], 'fixture answer')
                self.assertEqual(seen, ['high', None])

    def test_effort_errors_are_reported_before_inference(self):
        provider = FakeProvider()
        cases = [
            ('/v1/responses', {'input': 'hi', 'reasoning': {'effort': 'none'}}, 'reasoning.effort'),
            ('/v1/responses', {'input': 'hi', 'reasoning': {'summary': 'auto'}}, 'reasoning.summary'),
            ('/v1/responses', {'input': 'hi', 'reasoning': {'mode': 'pro'}}, 'reasoning.mode'),
            ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}],
                                      'reasoning_effort': 'xhigh'}, 'reasoning_effort'),
            ('/v1/responses', {'input': [{'role': 'user', 'content': [
                {'type': 'input_image', 'image_url': URL},
            ]}], 'reasoning': {'effort': 'high'}}, 'reasoning.effort'),
        ]
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            for path, body, param in cases:
                with self.subTest(param=param):
                    reply = client.post(path, json={'model': 'kingogpt', **body})
                    self.assertEqual(reply.status_code, 400, reply.text)
                    self.assertEqual(reply.json()['error']['param'], param)
                    self.assertEqual(reply.json()['error']['code'], 'unsupported_parameter')
        self.assertEqual(provider.calls, [])

    def test_server_default_effort_is_forwarded_only_for_text(self):
        with patch.dict(os.environ, {'KINGOGPT_NATIVE_REASONING_EFFORT': 'high'}, clear=True):
            settings = ServerSettings.from_env()
        provider = KingoGPTProvider(settings)
        for mode in ('chat', 'playground', 'playground_vision'):
            with self.subTest(mode=mode):
                args = provider._request_args(mode, None, has_media=mode != 'playground')
                selected = api_solver.build_payload({'id': 7}, 'text', args, upstream_mode=mode)
                config = selected['llms']['model_config']
                if mode == 'playground':
                    self.assertEqual(config['reasoning_effort'], 'high')
                else:
                    self.assertNotIn('reasoning_effort', config)
        default = KingoGPTProvider(ServerSettings())
        payload = api_solver.build_payload({'id': 7}, 'text', default.args, upstream_mode='playground')
        self.assertEqual(payload['llms']['model_config'], DEFAULT_NATIVE_MODEL.as_dict())

        with TestClient(create_app(settings=settings, provider=FakeProvider())) as client:
            model = client.get('/v1/models/kingogpt').json()
            self.assertEqual(client.get('/v1/models').json()['data'][0], model)
        reported = model['kingogpt']['native_model']
        self.assertEqual(reported['requested_reasoning_effort'], 'high')
        self.assertEqual(reported['reasoning_effort_scope'], 'text_playground')
        self.assertFalse(reported['independently_attested'])

    def test_legacy_chat_configured_effort_only_applies_to_text(self):
        settings = ServerSettings(upstream_mode='chat', native_reasoning_effort='medium')
        provider = KingoGPTProvider(settings)
        response = Mock(status_code=200, headers={'Content-Type': 'text/event-stream'})
        response.iter_lines.side_effect = lambda **kwargs: [frame().encode()]
        with (patch.object(provider, '_credentials', return_value=({}, 'fixture', {}, {'id': 7})),
              patch('kingogpt.api_solver.requests.post', return_value=response) as post):
            self.assertEqual(provider.complete('hello'), 'fixture answer')
            self.assertEqual(provider.complete('hello', reasoning_effort='low'), 'fixture answer')
        self.assertEqual([
            call.kwargs['json']['llms']['model_config']['reasoning_effort'] for call in post.call_args_list
        ], ['medium', 'low'])
        media_args = provider._request_args('chat', None, has_media=True)
        payload = api_solver.build_payload({'id': 7}, 'media', media_args)
        self.assertNotIn('reasoning_effort', payload['llms']['model_config'])
        with TestClient(create_app(settings=settings, provider=FakeProvider())) as client:
            reported = client.get('/v1/models/kingogpt').json()['kingogpt']['native_model']
            self.assertEqual(reported['reasoning_effort_scope'], 'text_chat')

    def test_reasoning_effort_validates_supported_values_and_routes_at_startup(self):
        for effort in ('low', 'medium', 'high'):
            self.assertEqual(ServerSettings(native_reasoning_effort=effort).native_reasoning_effort, effort)
        for value in ('', 'none', 'max', 'LOW'):
            with (self.subTest(value=value), patch.dict(os.environ,
                    {'KINGOGPT_NATIVE_REASONING_EFFORT': value}, clear=True),
                    self.assertRaisesRegex(ValueError, 'must be low, medium, or high')):
                ServerSettings.from_env()
        terra = ServerSettings(native_model_config=TERRA_NATIVE_MODEL, upstream_mode='playground',
                               native_reasoning_effort='medium')
        self.assertEqual(terra.native_reasoning_effort, 'medium')
        for model, route in ((LEGACY_NATIVE_MODEL, 'chat'), (ALTERNATE, 'playground')):
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, 'requires the GPT-6.1 Sol'):
                ServerSettings(native_model_config=model, upstream_mode=route, native_reasoning_effort='low')

    def test_missing_setting_preserves_exact_default_for_all_native_routes(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ServerSettings.from_env().native_model_config, DEFAULT_NATIVE_MODEL)
        for route in ['chat','playground','playground_vision']:
            args=argparse.Namespace(scenario_id='fixture')
            payload=api_solver.build_payload({'id':7},'hello',args,upstream_mode=route)
            self.assertEqual(payload['llms']['model_config'],{
                'provider':'azure','model_name':'gpt-6.1-sol','deployment_name':'gpt-6.1-sol'})

    def test_explicit_previous_default_keeps_existing_media_routes(self):
        for route in ['auto','chat','playground','playground_vision']:
            with self.subTest(route=route),patch.dict(os.environ, {
                    'KINGOGPT_NATIVE_MODEL_CONFIG':json.dumps(LEGACY_NATIVE_MODEL.as_dict()),
                    'KINGOGPT_UPSTREAM_MODE':route},clear=True):
                settings=ServerSettings.from_env()
            self.assertEqual(settings.native_model_config,LEGACY_NATIVE_MODEL)
            args=argparse.Namespace(scenario_id='fixture',native_model_config=settings.native_model_config)
            payload=api_solver.build_payload({'id':7},'hello',args,
                                            upstream_mode='playground' if route=='auto' else route)
            self.assertEqual(payload['llms']['model_config'],LEGACY_NATIVE_MODEL.as_dict())

    def test_explicit_environment_selector_is_independent_of_public_alias(self):
        with patch.dict(os.environ, {'KINGOGPT_NATIVE_MODEL_CONFIG':json.dumps(ALTERNATE.as_dict()),
                                    'KINGOGPT_UPSTREAM_MODE':'playground','KINGOGPT_MODEL_ID':'kingogpt-text'}, clear=True):
            settings=ServerSettings.from_env()
        self.assertEqual(settings.native_model_config,ALTERNATE)
        self.assertEqual(settings.model_id,'kingogpt-text')

    def test_invalid_json_schema_and_duplicate_keys_fail_without_echoing_contents(self):
        sentinel='PRIVATE_CONFIG_SENTINEL'
        valid=ALTERNATE.as_dict()
        invalid=['',sentinel,'null','[]','true',json.dumps({}),json.dumps({**valid,'api_key':sentinel}),
                 json.dumps({k:v for k,v in valid.items() if k!='provider'}),
                 '{"provider":"'+sentinel+'","provider":"azure","model_name":"x","deployment_name":"y"}',
                 '['*1200+']'*1200, 'x'*4097]
        for field in valid:
            invalid += [json.dumps({**valid,field:value}) for value in [None,False,7,{},[], '', ' x','x\n','a\x00b','x'*201]]
        for value in invalid:
            with self.subTest(value_type=type(value).__name__),self.assertRaises(ValueError) as error:
                NativeModelConfig.from_json(value)
            self.assertNotIn(sentinel,str(error.exception))

    def test_explicit_invalid_environment_is_not_silently_replaced_by_default(self):
        for value in ['', 'null', '{"model_name":"x"}']:
            with patch.dict(os.environ, {'KINGOGPT_NATIVE_MODEL_CONFIG':value},clear=True),self.assertRaises(ValueError):
                ServerSettings.from_env()

    def test_cli_and_python_reuse_sessions_only_with_the_same_model_selector(self):
        terra = TERRA_NATIVE_MODEL
        env = {'KINGOGPT_NATIVE_MODEL_CONFIG': json.dumps(terra.as_dict())}
        prompt_hash = api_solver.create_prompt_hash('')
        default_key = api_solver.build_state_key('report', prompt_hash)
        self.assertEqual(default_key, f'report::{prompt_hash}')
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'token.json')
            shared.write_token_cache(path, {'access_token': 'fake', 'session_prompt_state': {
                default_key: {'chatRoomId': 14, 'chatThreadId': 91},
            }})

            def credentials(args):
                return shared.load_token_cache(path), 'fake', {}, {'id': 7}

            with patch.dict(os.environ, env, clear=True), \
                 patch.object(api_solver, 'load_or_refresh_token', side_effect=credentials), \
                 patch.object(api_solver, 'chat_via_api', return_value=('first', 14, 99)) as complete:
                argv = ['kingogpt', '--token-cache', path, '--session-key', 'report', 'start']
                with patch('sys.argv', argv), patch.object(api_solver, 'configure_output'):
                    self.assertEqual(api_solver.main(), 0)
                self.assertIsNone(complete.call_args.kwargs['chat_thread_id'])
                self.assertEqual(complete.call_args.args[3].native_model_config, terra)
                for model, thread in [(None, 99), (DEFAULT_NATIVE_MODEL, 91)]:
                    with self.subTest(model=model):
                        complete.return_value = ('resumed', 14, thread)
                        client = KingoGPTClient(token_cache=path, session_key='report', native_model_config=model)
                        self.assertEqual(client.chat('continue'), 'resumed')
                        self.assertEqual(complete.call_args.kwargs['chat_thread_id'], thread)
                        self.assertEqual(complete.call_args.args[3].native_model_config, model or terra)

    def test_native_chat_effort_changes_on_the_same_cli_and_python_thread(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'token.json')
            shared.write_token_cache(path, {'access_token': 'fake'})
            seen = []

            def credentials(args):
                return shared.load_token_cache(path), 'fake', {}, {'id': 7}

            def generate(token, user, prompt, args, *, chat_room_id, chat_thread_id, **kwargs):
                payload = api_solver.build_payload(user, prompt, args, chat_room_id=chat_room_id,
                                                   chat_thread_id=chat_thread_id)
                seen.append((payload.get('chat_threads_id'), payload['llms']['model_config'].get('reasoning_effort')))
                return 'answer', 14, 92

            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(api_solver, 'load_or_refresh_token', side_effect=credentials),
                  patch.object(api_solver, 'chat_via_api', side_effect=generate)):
                argv = ['kingogpt', '--token-cache', path, '--session-key', 'report',
                        '--reasoning-effort', 'low', 'start']
                with patch('sys.argv', argv), patch.object(api_solver, 'configure_output'):
                    self.assertEqual(api_solver.main(), 0)
                client = KingoGPTClient(token_cache=path, session_key='report')
                self.assertEqual(client.chat('follow-up', reasoning_effort='high'), 'answer')
                self.assertEqual(client.chat('follow-up using the upstream default'), 'answer')
            self.assertEqual(seen, [(None, 'low'), (92, 'high'), (92, None)])

    def test_native_chat_rejects_effort_before_auth_for_unverified_selector(self):
        env = {'KINGOGPT_NATIVE_MODEL_CONFIG': json.dumps(ALTERNATE.as_dict())}
        with (patch.dict(os.environ, env, clear=True),
              patch.object(api_solver, 'load_or_refresh_token') as authenticate):
            client = KingoGPTClient()
            for effort in ('high', 'none'):
                with self.assertRaisesRegex(ValueError, 'Reasoning effort'):
                    client.chat('start', reasoning_effort=effort)
            with (patch('sys.argv', ['kingogpt', '--reasoning-effort', 'high', 'start']),
                  patch.object(api_solver, 'configure_output'), patch('builtins.print')):
                self.assertEqual(api_solver.main(), 1)
            authenticate.assert_not_called()

    def test_alternate_models_require_verified_text_route(self):
        for route in ['auto','chat','playground_vision']:
            with self.subTest(route=route),self.assertRaisesRegex(ValueError,'media routing is not verified'):
                ServerSettings(native_model_config=ALTERNATE,upstream_mode=route)
        self.assertEqual(ServerSettings(native_model_config=ALTERNATE,upstream_mode='playground').native_model_config,ALTERNATE)

    def test_terra_has_explicit_hosted_media_route(self):
        for route in ('chat', 'auto'):
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, 'playground_vision for media'):
                ServerSettings(native_model_config=TERRA_NATIVE_MODEL, upstream_mode=route)
        settings = ServerSettings(native_model_config=TERRA_NATIVE_MODEL, upstream_mode='playground_vision')
        with TestClient(create_app(settings=settings, provider=FakeProvider())) as client:
            metadata = client.get('/v1/models/kingogpt').json()['kingogpt']
        self.assertEqual(metadata['native_model']['requested_selector'], TERRA_NATIVE_MODEL.as_dict())
        self.assertEqual(metadata['instruction_delivery']['images'], 'native_instruction')
        self.assertIn('image', metadata['modalities'])
        self.assertIn('inline_base64', metadata['file_input'])

    def test_wrong_internal_config_types_and_invalid_fields_fail_early(self):
        for value in [None,{},ALTERNATE.as_dict(),'alternate']:
            with self.subTest(config_type=type(value).__name__),self.assertRaises(ValueError):
                ServerSettings(native_model_config=value)
        for value in [None,False,'','x\ny']:
            with self.subTest(field_type=type(value).__name__),self.assertRaises(ValueError):
                NativeModelConfig(model_name=value)

    def test_frozen_settings_and_payloads_cannot_contaminate_other_requests(self):
        with self.assertRaises(FrozenInstanceError):
            ALTERNATE.model_name='changed'
        args=argparse.Namespace(native_model_config=ALTERNATE)
        first=api_solver.build_payload({'id':7},'first',args,upstream_mode='playground')
        first['llms']['model_config']['model_name']='changed'
        second=api_solver.build_payload({'id':7},'second',args,upstream_mode='playground')
        self.assertEqual(second['llms']['model_config'],ALTERNATE.as_dict())
        self.assertEqual(DEFAULT_NATIVE_MODEL.model_name,'gpt-6.1-sol')

    def test_synchronous_provider_forwards_selected_model_without_mutating_shared_default(self):
        response=Mock(status_code=200,headers={'Content-Type':'text/event-stream'})
        response.iter_lines.side_effect=lambda **kwargs: [frame().encode()]
        selected=KingoGPTProvider(ServerSettings(native_model_config=ALTERNATE,upstream_mode='playground'))
        default=KingoGPTProvider(ServerSettings())
        credentials=({},'synthetic-token',{}, {'id':7})
        with patch.object(KingoGPTProvider,'_credentials',return_value=credentials),patch('kingogpt.api_solver.requests.post',return_value=response) as post:
            for provider in [selected,default,selected]:
                self.assertEqual(provider.complete('hello'),'fixture answer')
        configs=[call.kwargs['json']['llms']['model_config'] for call in post.call_args_list]
        self.assertEqual(configs,[ALTERNATE.as_dict(),DEFAULT_NATIVE_MODEL.as_dict(),ALTERNATE.as_dict()])
        self.assertEqual(response.close.call_count,3)

    def test_upstream_rejection_preserves_selected_config_and_does_not_fall_back(self):
        provider=KingoGPTProvider(ServerSettings(native_model_config=ALTERNATE,upstream_mode='playground'))
        response=Mock(status_code=400)
        credentials=({},'synthetic-token',{}, {'id':7})
        with patch.object(provider,'_credentials',return_value=credentials),patch('kingogpt.api_solver.requests.post',return_value=response) as post:
            with self.assertRaises(requests.HTTPError):provider.complete('hello')
        post.assert_called_once()
        self.assertEqual(post.call_args.kwargs['json']['llms']['model_config'],ALTERNATE.as_dict())

    def test_model_metadata_exposes_configured_text_selector_without_identity_claim(self):
        settings=ServerSettings(native_model_config=ALTERNATE,upstream_mode='playground',model_id='text-alias')
        with TestClient(create_app(settings=settings,provider=FakeProvider())) as client:
            models=client.get('/v1/models').json()['data']
            self.assertEqual([m['id'] for m in models],['text-alias','text-alias-tts','text-alias-transcribe'])
            self.assertEqual(models[0]['id'],'text-alias')
            self.assertEqual(client.get('/v1/models/text-alias').json(),models[0])
        metadata=models[0]['kingogpt']
        self.assertEqual(metadata['native_model'],{'requested_selector':ALTERNATE.as_dict(),
            'identity_source':'server_configuration','independently_attested':False})
        self.assertEqual(metadata['modalities'],['text'])
        self.assertEqual(metadata['image_input'],[])
        self.assertEqual(metadata['file_input'],[])


class NativeModelAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_aliases_share_initial_validation_and_refresh_a_rejected_token_once(self):
        settings = ServerSettings(enable_gpt61_aliases=True, max_concurrency=2, antislop_mode='off')
        models = ('gpt-6.1-sol', 'gpt-6.1-terra')
        rejected = set()
        attempts = []
        both_started = asyncio.Event()

        async def generate(token, user, prompt, args, **kwargs):
            model = args.native_model_config.model_name
            attempts.append((model, token))
            if token == 'old-token':
                rejected.add(model)
                if rejected == set(models):
                    both_started.set()
                await both_started.wait()
                raise AuthenticationError('Synthetic rejected token.')
            self.assertEqual(user['id'], 7)
            return model

        old = ({}, 'old-token', {'userId': 7}, {'id': 7})
        authenticated = {'access_token': 'fresh-token'}
        app = create_app(settings=settings)
        with (patch.object(api_solver, 'load_or_refresh_token', return_value=old) as initial,
              patch.object(api_solver, 'refresh_token_cache', return_value=authenticated) as refresh,
              patch.object(api_solver, 'resolve_access_token', return_value='fresh-token'),
              patch.object(api_solver, 'ensure_token_is_fresh', return_value={'userId': 7}),
              patch.object(api_solver, 'fetch_user_profile', return_value={}) as profile,
              patch('kingogpt.async_transport.chat_via_api', side_effect=generate)):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://testserver',
            ) as client:
                replies = await asyncio.wait_for(asyncio.gather(*(client.post('/v1/responses', json={
                    'model': model, 'input': 'Hello.',
                }) for model in models)), 5)
                primary = await client.post('/v1/responses', json={'model': 'kingogpt', 'input': 'Hello.'})
            initial.assert_called_once()
            refresh.assert_called_once()
            self.assertEqual(refresh.call_args.kwargs, {'rejected_token': 'old-token'})
            profile.assert_called_once_with('fresh-token')
        for model, response in zip((*models, models[0]), (*replies, primary), strict=True):
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['output'][0]['content'][0]['text'], model)
        self.assertCountEqual(attempts, [(model, token) for model in models for token in ('old-token', 'fresh-token')]
                              + [(models[0], 'fresh-token')])

    async def test_simultaneous_providers_keep_their_own_native_selectors(self):
        selected=KingoGPTProvider(ServerSettings(native_model_config=ALTERNATE,upstream_mode='playground'))
        default=KingoGPTProvider(ServerSettings())
        seen=[];clients=[];original_client=httpx.AsyncClient
        def route(request):
            seen.append(json.loads(request.content)['llms']['model_config'])
            return httpx.Response(200,headers={'Content-Type':'text/event-stream'},content=frame())
        def factory(**kwargs):
            client=original_client(transport=httpx.MockTransport(route),**kwargs);clients.append(client);return client
        credentials=({},'synthetic-token',{}, {'id':7})
        with patch.object(KingoGPTProvider,'_credentials',return_value=credentials),patch('kingogpt.async_transport.httpx.AsyncClient',side_effect=factory):
            answers=await asyncio.gather(selected.complete_async('alternate'),default.complete_async('default'))
        self.assertEqual(answers,['fixture answer','fixture answer'])
        self.assertCountEqual(seen,[ALTERNATE.as_dict(),DEFAULT_NATIVE_MODEL.as_dict()])
        self.assertTrue(all(client.is_closed for client in clients))
