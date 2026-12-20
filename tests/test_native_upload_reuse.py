"""Request-bound upload reuse must preserve auth, isolation and exact attachments."""
import asyncio
import copy
import json
import re
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient

from kingogpt.exceptions import AuthenticationError
from kingogpt.openai_server import (KingoGPTProvider, ServerSettings, create_app,
                                   _complete_message, _prepare_chat_request)
from kingogpt.native_uploads import native_upload_scope
from test_media import URL, png


def settings():
    return ServerSettings(upstream_mode='playground_vision', response_store_path=':memory:', antislop_mode='off')


def provider(config=None):
    result = KingoGPTProvider(config or settings())
    result._credentials = Mock(return_value=({}, 'synthetic-old', {}, {'id': 1}))
    return result


def body(endpoint='chat/completions', stream=False):
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer'], 'additionalProperties': False}
    if endpoint == 'chat/completions':
        return {'model': 'kingogpt', 'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': URL}}]}],
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'Result', 'strict': True, 'schema': schema}}, 'stream': stream}
    return {'model': 'kingogpt', 'input': [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': URL}]}],
            'text': {'format': {'type': 'json_schema', 'name': 'Result', 'strict': True, 'schema': schema}}, 'stream': stream, 'store': False}


def framed(prompt, valid):
    key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
    value = {'answer': 'verified' if valid else 17}
    return '<' + key + '>' + json.dumps(value) + '</' + key + '>'


def prepared():
    return _prepare_chat_request(body(), settings())


def transient_error():
    response = httpx.Response(503, request=httpx.Request('POST', 'https://example.invalid'))
    return httpx.HTTPStatusError('synthetic failure', request=response.request, response=response)


class NativeUploadRequestTests(unittest.TestCase):
    def test_hosted_schema_discovery_shares_upload_without_running_caller_function(self):
        native = provider()
        request = body('responses')
        request.pop('text')
        request.update(tool_choice='required', tools=[{'type': 'tool_search'}, {'type': 'namespace', 'name': 'records', 'description': 'Caller record tools.', 'tools': [
            {'type': 'function', 'name': 'lookup', 'defer_loading': True, 'parameters': {'type': 'object', 'properties': {'key': {'type': 'string'}}, 'required': ['key'], 'additionalProperties': False}}
        ]}])
        files = []
        async def query(token, user, prompt, args, **kwargs):
            files.append(copy.deepcopy(kwargs['files']))
            key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
            decision = {'operation': 'op_1', 'parameters': {'paths': ['records']} if len(files) == 1 else {'key': 'sample'}}
            return '<' + key + '>' + json.dumps(decision) + '</' + key + '>'
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
             TestClient(create_app(settings=settings(), provider=native)) as client:
            result = client.post('/v1/responses', json=request)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual([item['type'] for item in result.json()['output']], ['tool_search_call', 'tool_search_output', 'function_call'])
        self.assertEqual(result.json()['output'][-1]['name'], 'lookup')
        self.assertEqual(len(files), 2)
        self.assertEqual(files[0], files[1])
        uploads.assert_awaited_once()

    def test_prose_regeneration_shares_the_request_upload(self):
        native = provider()
        request = body()
        request.pop('response_format')
        config = replace(settings(), antislop_mode='enforce')
        answers = ['A tapestry of ideas, a testament to progress. Delve into this.', 'The server binds port 8080. Set timeout_ms to 250.']
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(copy.deepcopy(kwargs['files']))
            key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
            return '<' + key + '>' + answers[len(calls) - 1] + '</' + key + '>'
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
             TestClient(create_app(settings=config, provider=native)) as client:
            result = client.post('/v1/chat/completions', json=request)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['choices'][0]['message']['content'], answers[1])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        uploads.assert_awaited_once()

    def test_sync_provider_uses_only_an_explicit_scope_and_preserves_duplicates(self):
        native = provider()
        image = {'name': 'image-1.png', 'data': png(), 'mime': 'image/png'}
        images = [image, copy.deepcopy(image)]
        files = [{'id': 'one', 'name': image['name']}, {'id': 'two', 'name': image['name']}]
        with patch('kingogpt.openai_server.upload_images', return_value=files) as upload, \
             patch('kingogpt.api_solver.chat_via_api', return_value=('answer', None, None)) as query:
            with native_upload_scope(native):
                native.complete('first', images=images)
                native.complete('second', images=copy.deepcopy(images))
            native.complete('third', images=images)
        self.assertEqual(upload.call_count, 2)
        self.assertTrue(all(call.kwargs['files'] == files for call in query.call_args_list))

    def test_schema_repair_reuses_upload_for_both_endpoints_and_stream_flags(self):
        for endpoint in ['chat/completions', 'responses']:
            for stream in [False, True]:
                with self.subTest(endpoint=endpoint, stream=stream):
                    native = provider()
                    files = [{'id': 'owned-upload', 'name': 'image-1.png'}]
                    calls = []
                    async def query(token, user, prompt, args, **kwargs):
                        calls.append(copy.deepcopy(kwargs['files']))
                        return framed(prompt, len(calls) == 2)
                    with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=files)) as upload, \
                         patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
                         TestClient(create_app(settings=settings(), provider=native)) as client:
                        result = client.post('/v1/' + endpoint, json=body(endpoint, stream))
                    self.assertEqual(result.status_code, 200, result.text)
                    self.assertIn('verified', result.text)
                    self.assertEqual(calls, [files, files])
                    upload.assert_awaited_once()

    def test_separate_public_requests_upload_independently(self):
        native = provider()
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(copy.deepcopy(kwargs['files']))
            return framed(prompt, len(calls) % 2 == 0)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(side_effect=[[{'id': 'first', 'name': 'image-1.png'}], [{'id': 'second', 'name': 'image-1.png'}]])) as upload, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
             TestClient(create_app(settings=settings(), provider=native)) as client:
            for _ in range(2):
                result = client.post('/v1/chat/completions', json=body())
                self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(upload.await_count, 2)
        self.assertEqual([f[0]['id'] for f in calls], ['first', 'first', 'second', 'second'])

    def test_chat_choices_share_only_their_own_requests_upload(self):
        for mode in ['playground_vision', 'chat']:
            for stream in [False, True]:
                with self.subTest(mode=mode, stream=stream):
                    config = replace(settings(), upstream_mode=mode)
                    request = body(stream=stream)
                    request.pop('response_format')
                    request.update(n=2, store=True)
                    calls = []

                    async def upload(token, images):
                        return [{'id': f'upload-{len(calls)}', 'name': images[0]['name']}]

                    async def query(token, user, prompt, args, **kwargs):
                        calls.append(kwargs['files'][0]['id'])
                        answer = f'Choice {len(calls)}'
                        if mode == 'playground_vision':
                            key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
                            return f'<{key}>{answer}</{key}>'
                        if kwargs.get('on_chunk') is not None:
                            await kwargs['on_chunk'](answer)
                        return answer

                    with patch('kingogpt.openai_server.upload_images_async', side_effect=upload) as uploads, \
                         patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
                         TestClient(create_app(settings=config, provider=provider(config))) as client:
                        for offset in [0, 2]:
                            response = client.post('/v1/chat/completions', json=request)
                            self.assertEqual(response.status_code, 200, response.text)
                            if stream:
                                first_event = next(line[6:] for line in response.text.splitlines()
                                                   if line.startswith('data: '))
                                response = client.get('/v1/chat/completions/' + json.loads(first_event)['id'])
                            choices = response.json()['choices']
                            self.assertEqual([choice['message']['content'] for choice in choices],
                                             [f'Choice {offset + 1}', f'Choice {offset + 2}'])
                    self.assertEqual(uploads.await_count, 2)
                    self.assertEqual(calls, ['upload-0', 'upload-0', 'upload-2', 'upload-2'])


class NativeUploadAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_changed_bytes_name_mime_or_order_cannot_reuse_wrong_batch(self):
        image = {'name': 'image-1.png', 'data': png(), 'mime': 'image/png'}
        second = {**image, 'name': 'image-2.png'}
        original = [image, second]
        variants = [[{**image, 'data': png() + b'changed'}, second], [{**image, 'name': 'renamed.png'}, second],
                    [{**image, 'mime': 'image/webp'}, second], [second, image], [image, second, second]]
        for changed in variants:
            with self.subTest(changed=changed[0]['name'], size=len(changed)):
                native = provider()
                with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
                     patch('kingogpt.async_transport.chat_via_api', new=AsyncMock(return_value='answer')):
                    with native_upload_scope(native):
                        await native.complete_async('original', images=original)
                        await native.complete_async('changed', images=changed)
                self.assertEqual(uploads.await_count, 2)
                self.assertEqual(uploads.await_args_list[1].args[1], changed)

    async def test_other_provider_cannot_read_or_replace_scope_owner_upload(self):
        first, other = provider(), provider()
        image = {'name': 'image-1.png', 'data': png(), 'mime': 'image/png'}
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(side_effect=[[{'id': 'first', 'name': image['name']}], [{'id': 'other', 'name': image['name']}]])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', new=AsyncMock(return_value='answer')) as queries:
            with native_upload_scope(first):
                await first.complete_async('one', images=[image])
                await other.complete_async('two', images=[image])
                await first.complete_async('three', images=[image])
        self.assertEqual(uploads.await_count, 2)
        self.assertEqual([c.kwargs['files'][0]['id'] for c in queries.await_args_list], ['first', 'other', 'first'])

    async def test_inherited_child_context_cannot_keep_upload_after_scope_ends(self):
        native = provider()
        image = {'name': 'image-1.png', 'data': png(), 'mime': 'image/png'}
        release = asyncio.Event()
        async def child():
            await release.wait()
            await native.complete_async('after scope', images=[image])
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': image['name']}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', new=AsyncMock(return_value='answer')):
            with native_upload_scope(native):
                await native.complete_async('before scope ends', images=[image])
                task = asyncio.create_task(child())
            release.set()
            await task
        self.assertEqual(uploads.await_count, 2)

    async def test_concurrent_request_repairs_cannot_share_uploads(self):
        native = provider()
        batches, calls = [], {}
        async def upload(token, images):
            value = [{'id': 'upload-' + str(len(batches)), 'name': images[0]['name']}]
            batches.append(value)
            await asyncio.sleep(0)
            return value
        async def query(token, user, prompt, args, **kwargs):
            key = re.findall(r'<(final_[0-9a-f]{32})>', prompt)[-1]
            calls.setdefault(key, []).append(copy.deepcopy(kwargs['files']))
            await asyncio.sleep(0)
            return framed(prompt, len(calls[key]) == 2)
        with patch('kingogpt.openai_server.upload_images_async', side_effect=upload), \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            results = await asyncio.gather(*[_complete_message(native, asyncio.Semaphore(2), settings(), prepared()) for _ in range(2)])
        self.assertTrue(all(r[1]['content'] == '{"answer": "verified"}' for r in results))
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(len(v) == 2 and v[0] == v[1] for v in calls.values()))
        self.assertEqual(len({v[0][0]['id'] for v in calls.values()}), 2)

    async def test_auth_rejection_discards_cached_upload_before_refresh(self):
        native = provider()
        native._credentials.side_effect = [({}, 'synthetic-old', {}, {'id': 1}), ({}, 'synthetic-old', {}, {'id': 1}), ({}, 'synthetic-new', {}, {'id': 1})]
        calls = []
        async def upload(token, images):
            return [{'id': token + '-upload', 'name': images[0]['name']}]
        async def query(token, user, prompt, args, **kwargs):
            calls.append((token, kwargs['files'][0]['id']))
            if len(calls) == 2:
                raise AuthenticationError('synthetic rejection')
            return framed(prompt, len(calls) == 3)
        with patch('kingogpt.openai_server.upload_images_async', side_effect=upload) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            result = await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        self.assertIn('verified', result[1]['content'])
        self.assertEqual(uploads.await_count, 2)
        self.assertEqual(calls, [('synthetic-old', 'synthetic-old-upload'), ('synthetic-old', 'synthetic-old-upload'), ('synthetic-new', 'synthetic-new-upload')])
        self.assertEqual(native._credentials.call_args.kwargs, {'rejected_token': 'synthetic-old'})

    async def test_new_credential_between_decisions_requires_new_upload(self):
        native = provider()
        native._credentials.side_effect = [({}, token, {}, {'id': 1}) for token in ['synthetic-old', 'synthetic-new']]
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(token)
            return framed(prompt, len(calls) == 2)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        self.assertEqual(uploads.await_count, 2)
        self.assertEqual([c.args[0] for c in uploads.await_args_list], calls)

    async def test_transient_transport_retry_keeps_same_request_upload(self):
        native = provider()
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(copy.deepcopy(kwargs['files']))
            if len(calls) == 2:
                raise transient_error()
            return framed(prompt, len(calls) == 3)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query), \
             patch('kingogpt.openai_server.asyncio.sleep', new=AsyncMock()) as sleep:
            await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        uploads.assert_awaited_once()
        self.assertEqual(calls, [calls[0]] * 3)
        sleep.assert_awaited_once_with(2)

    async def test_transport_mutation_cannot_poison_next_generation_metadata(self):
        native = provider()
        expected = [{'id': 'upload', 'name': 'image-1.png', 'nested': {'value': 'original'}}]
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(copy.deepcopy(kwargs['files']))
            kwargs['files'][0]['nested']['value'] = 'changed'
            return framed(prompt, len(calls) == 2)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=copy.deepcopy(expected))) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        uploads.assert_awaited_once()
        self.assertEqual(calls, [expected, expected])

    async def test_cancellation_ends_scope_and_later_request_uploads_again(self):
        native = provider()
        reached = asyncio.Event()
        calls = []
        async def query(token, user, prompt, args, **kwargs):
            calls.append(kwargs['files'][0]['id'])
            if len(calls) == 2:
                reached.set()
                await asyncio.Event().wait()
            return framed(prompt, len(calls) == 3)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(side_effect=[[{'id': 'before', 'name': 'image-1.png'}], [{'id': 'after', 'name': 'image-1.png'}]])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            task = asyncio.create_task(_complete_message(native, asyncio.Semaphore(1), settings(), prepared()))
            await asyncio.wait_for(reached.wait(), timeout=3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        self.assertEqual(uploads.await_count, 2)
        self.assertEqual(calls, ['before', 'before', 'after'])

    async def test_exhausted_invalid_answers_end_scope(self):
        native = provider()
        calls = 0
        async def query(token, user, prompt, args, **kwargs):
            nonlocal calls
            calls += 1
            return framed(prompt, calls == 4)
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', side_effect=query):
            with self.assertRaises(Exception) as error:
                await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
            self.assertEqual(error.exception.code, 'invalid_model_output')
            await _complete_message(native, asyncio.Semaphore(1), settings(), prepared())
        self.assertEqual(uploads.await_count, 2)

    async def test_direct_provider_calls_without_request_scope_remain_independent(self):
        native = provider()
        image = {'name': 'image-1.png', 'data': png(), 'mime': 'image/png'}
        with patch('kingogpt.openai_server.upload_images_async', new=AsyncMock(return_value=[{'id': 'upload', 'name': 'image-1.png'}])) as uploads, \
             patch('kingogpt.async_transport.chat_via_api', new=AsyncMock(return_value='answer')):
            await native.complete_async('one', images=[image])
            await native.complete_async('two', images=[image])
        self.assertEqual(uploads.await_count, 2)
