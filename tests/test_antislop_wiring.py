import asyncio
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from kingogpt.openai_server import (
    ServerSettings, _prepare_chat_request, _stream_chat_completion,
    _stream_response, create_app,
)


SLOPPY = 'A tapestry of ideas, a testament to progress. Delve into this.'
CLEAN = 'The HTTP server binds port 8080. Set timeout_ms to 250.'
PATHS = ('/v1/chat/completions', '/v1/responses')
LOGGER = 'kingogpt.antislop'


class SequenceProvider:
    def __init__(self, answers, chunks=None):
        self.answers = list(answers)
        self.calls = []
        self.chunks = chunks

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append((prompt, instruction, on_chunk is not None))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if on_chunk:
            for chunk in self.chunks or [answer]:
                on_chunk(chunk)
        return answer


class AsyncSequenceProvider(SequenceProvider):
    async def complete_async(self, prompt, instruction=None, on_chunk=None):
        answer = self.complete(prompt, instruction)
        if on_chunk:
            for chunk in self.chunks or [answer]:
                await on_chunk(chunk)
        return answer


def request_body(path, stream=False, tools=False):
    body = {'model': 'kingogpt', 'stream': stream}
    if stream:
        # Full byte equality is meaningful only without independent random padding.
        body['stream_options'] = {'include_obfuscation':False}
    if path.endswith('responses'):
        body['input'] = 'Explain the server.'
    else:
        body['messages'] = [{'role': 'user', 'content': 'Explain the server.'}]
        if stream:
            body['stream_options']['include_usage'] = True
    if tools:
        function = {'name': 'read_file', 'parameters': {'type': 'object', 'properties': {}}}
        body['tools'] = ([{'type': 'function', **function}] if path.endswith('responses')
                         else [{'type': 'function', 'function': function}])
    return body


def output_text(response, path, stream=False):
    if not stream:
        payload = response.json()
        if path.endswith('responses'):
            return payload['output'][0]['content'][0]['text']
        return payload['choices'][0]['message']['content']
    payloads = [json.loads(line[6:]) for line in response.text.splitlines()
                if line.startswith('data: ') and line != 'data: [DONE]']
    if path.endswith('responses'):
        return ''.join(p['delta'] for p in payloads if p.get('type') == 'response.output_text.delta')
    return ''.join(p['choices'][0]['delta'].get('content', '') for p in payloads if p.get('choices'))


class WiringTests(unittest.TestCase):
    def invoke(self, mode, provider, path, stream=False, tools=False, threshold=50, upstream_mode='auto'):
        settings = ServerSettings(antislop_mode=mode, antislop_threshold=threshold, upstream_mode=upstream_mode)
        # Freeze generated IDs and timestamps to compare full wire bytes.
        with patch('kingogpt.openai_server.uuid.uuid4', return_value=SimpleNamespace(hex='fake-id')), \
             patch('kingogpt.openai_server.time.time', return_value=123456), \
             TestClient(create_app(settings=settings, provider=provider)) as client:
            response = client.post(path, json=request_body(path, stream, tools))
        self.assertEqual(response.status_code, 200, response.text)
        return response

    def test_detect_preserves_all_response_bytes_and_records_once(self):
        for path in PATHS:
            for stream in (False, True):
                for tools in (False, True):
                    with self.subTest(path=path, stream=stream, tools=tools):
                        answer = ('<decision>{"operation":"finish","answer":' + json.dumps(SLOPPY) +
                                  '}</decision>') if tools else SLOPPY
                        off = self.invoke('off', SequenceProvider([answer],chunks=[SLOPPY[:4],SLOPPY[4:]]), path, stream, tools)
                        provider = SequenceProvider([answer], chunks=[SLOPPY[:4], SLOPPY[4:]])
                        with self.assertLogs(LOGGER, level='INFO') as captured:
                            detect = self.invoke('detect', provider, path, stream, tools)
                        self.assertEqual(off.content, detect.content)
                        self.assertEqual(len(provider.calls), 1)
                        self.assertEqual(len(captured.records), 1)
                        result = captured.records[0].antislop
                        self.assertGreater(result['initial']['slop_index'], 100)
                        self.assertIsNone(result['regenerated'])
                        self.assertEqual(json.loads(captured.records[0].getMessage())['event'], 'antislop.completed')
                        self.assertNotIn('tapestry', captured.output[0])

    def test_off_loads_no_data_runs_no_detection_and_logs_nothing(self):
        with patch('kingogpt.openai_server._slop_detector', side_effect=AssertionError('disabled')), \
             self.assertNoLogs(LOGGER):
            for path in PATHS:
                for stream in (False, True):
                    provider = SequenceProvider([SLOPPY])
                    response = self.invoke('off', provider, path, stream)
                    self.assertEqual(output_text(response, path, stream), SLOPPY)
                    self.assertEqual(len(provider.calls), 1)

    def test_internal_metadata_is_excluded_from_scoring(self):
        answer = CLEAN + '<!-- tools: ' + SLOPPY + ' -->'
        for path in PATHS:
            for stream in (False, True):
                provider = SequenceProvider([answer], chunks=[CLEAN + '<!-- too', 'ls: ' + SLOPPY + ' -->'])
                with self.assertLogs(LOGGER) as captured:
                    response = self.invoke('detect', provider, path, stream, upstream_mode='chat')
                self.assertEqual(output_text(response, path, stream), CLEAN)
                self.assertEqual(captured.records[0].antislop['initial']['slop_index'], 0)

    def test_enforce_one_regeneration_both_apis_sync_async_and_stream(self):
        for provider_type in (SequenceProvider, AsyncSequenceProvider):
            for path in PATHS:
                for stream in (False, True):
                    with self.subTest(provider=provider_type.__name__, path=path, stream=stream):
                        provider = provider_type([SLOPPY, CLEAN])
                        with self.assertLogs(LOGGER) as captured:
                            response = self.invoke('enforce', provider, path, stream)
                        self.assertEqual(output_text(response, path, stream), CLEAN)
                        self.assertEqual(len(provider.calls), 2)
                        self.assertEqual(provider.calls[0][0], provider.calls[1][0])
                        self.assertIn('testament to', provider.calls[1][1])
                        self.assertEqual(captured.records[0].antislop['selected_attempt'], 1)
                        if stream:
                            self.assertNotIn('tapestry', response.text)

    def test_enforce_retains_original_if_regeneration_is_worse_or_tied(self):
        for candidate in (SLOPPY, 'delve', 'delve delve delve'):
            with self.subTest(candidate=candidate):
                provider = SequenceProvider([SLOPPY, candidate])
                with self.assertLogs(LOGGER) as captured:
                    response = self.invoke('enforce', provider, PATHS[0])
                self.assertEqual(output_text(response, PATHS[0]), SLOPPY)
                self.assertEqual(len(provider.calls), 2)
                self.assertEqual(captured.records[0].antislop['selected_attempt'], 0)

    def test_enforce_returns_better_even_if_still_above_threshold(self):
        candidate = 'delve. ' + CLEAN
        provider = SequenceProvider([SLOPPY, candidate])
        with self.assertLogs(LOGGER) as captured:
            response = self.invoke('enforce', provider, PATHS[1])
        self.assertEqual(output_text(response, PATHS[1]), candidate)
        record = captured.records[0].antislop
        self.assertGreater(record['regenerated']['slop_index'], 50)
        self.assertLess(record['regenerated']['slop_index'], record['initial']['slop_index'])
        self.assertEqual(len(provider.calls), 2)

    def test_regeneration_failure_retains_original_and_no_exception_text_in_logs(self):
        fake_credential = 'fake-regeneration-credential-for-test'
        for path in PATHS:
            for stream in (False, True):
                provider = SequenceProvider([SLOPPY, RuntimeError(fake_credential)])
                with self.assertLogs(LOGGER) as captured:
                    response = self.invoke('enforce', provider, path, stream)
                self.assertEqual(output_text(response, path, stream), SLOPPY)
                self.assertEqual(len(provider.calls), 2)
                self.assertTrue(captured.records[0].antislop['regeneration_failed'])
                self.assertNotIn(fake_credential, str(captured.output))
                self.assertNotIn(fake_credential, response.text)

    def test_clean_or_threshold_equal_does_not_regenerate(self):
        for text, threshold in ((CLEAN, 0), ('delve', 1000)):
            provider = SequenceProvider([text])
            with self.assertLogs(LOGGER):
                response = self.invoke('enforce', provider, PATHS[0], threshold=threshold)
            self.assertEqual(output_text(response, PATHS[0]), text)
            self.assertEqual(len(provider.calls), 1)

    def test_empty_regeneration_is_a_failure(self):
        provider = SequenceProvider([SLOPPY, '   '])
        with self.assertLogs(LOGGER) as captured:
            response = self.invoke('enforce', provider, PATHS[0])
        self.assertEqual(output_text(response, PATHS[0]), SLOPPY)
        self.assertTrue(captured.records[0].antislop['regeneration_failed'])
        self.assertEqual(len(provider.calls), 2)

    def test_tool_prose_is_scored_and_regenerated_without_protocol_text(self):
        def decision(text):
            return '<decision>{"operation":"finish","answer":' + json.dumps(text) + '}</decision>'
        for path in PATHS:
            for stream in (False, True):
                provider = SequenceProvider([decision(SLOPPY), decision(CLEAN)])
                with self.assertLogs(LOGGER):
                    response = self.invoke('enforce', provider, path, stream, tools=True)
                self.assertEqual(output_text(response, path, stream), CLEAN)
                self.assertEqual(len(provider.calls), 2)

    def test_tool_calls_are_not_rewritten(self):
        tool = '<decision>{"operation":"op_1","parameters":{}}</decision>'
        for path in PATHS:
            provider = SequenceProvider([tool])
            with self.assertLogs(LOGGER) as captured:
                self.invoke('enforce', provider, path, tools=True)
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual(captured.records[0].antislop['initial']['word_count'], 0)

    def test_invalid_regenerated_decision_does_not_start_tool_repair_loop(self):
        original = '<decision>{"operation":"finish","answer":' + json.dumps(SLOPPY) + '}</decision>'
        for candidate in ('invalid decision', '<decision>{"operation":"op_1","parameters":{}}</decision>'):
            provider = SequenceProvider([original, candidate])
            with self.assertLogs(LOGGER) as captured:
                response = self.invoke('enforce', provider, PATHS[0], tools=True)
            self.assertEqual(output_text(response, PATHS[0]), SLOPPY)
            self.assertEqual(len(provider.calls), 2)
            self.assertTrue(captured.records[0].antislop['regeneration_failed'])

    def test_config_defaults_env_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ServerSettings.from_env().antislop_mode, 'detect')
        with patch.dict(os.environ, {'ANTISLOP_MODE': 'enforce', 'ANTISLOP_THRESHOLD': '12.5',
                                     'ANTISLOP_DATA_DIR': 'custom-data'}, clear=True):
            settings = ServerSettings.from_env()
            self.assertEqual(settings.antislop_mode, 'enforce')
            self.assertEqual(settings.antislop_threshold, 12.5)
            self.assertEqual(settings.antislop_data_dir, Path('custom-data'))
        for mode in ('disabled', '', 'ENFORCE'):
            with self.assertRaises(ValueError):
                ServerSettings(antislop_mode=mode)
        for threshold in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ServerSettings(antislop_threshold=threshold)


class StreamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_detect_scores_only_final_assembled_client_text(self):
        for stream_func in (_stream_chat_completion, _stream_response):
            released = asyncio.Event()
            emitted = asyncio.Event()
            first = 'DELVE ' + CLEAN + ' '

            class Provider:
                async def complete_async(self, prompt, instruction=None, on_chunk=None):
                    await on_chunk(first)
                    emitted.set()
                    await released.wait()
                    await on_chunk('a testament to tests.')
                    return 'This return value differs from the emitted text.'

            settings = ServerSettings(antislop_mode='detect')
            prepared = _prepare_chat_request(request_body(PATHS[0]), settings)
            events = []

            async def consume():
                async for event in stream_func(Provider(), asyncio.Semaphore(1), settings, prepared, {}):
                    events.append(event)

            with patch('kingogpt.openai_server._record_slop') as record:
                task = asyncio.create_task(consume())
                await asyncio.wait_for(emitted.wait(), 1)
                # First delta is delivered while upstream remains incomplete.
                await asyncio.sleep(0)
                self.assertIn('DELVE', ''.join(events))
                record.assert_not_called()
                released.set()
                await asyncio.wait_for(task, 1)
                record.assert_called_once()
                result = record.call_args.args[1]
                self.assertIn('delve', {h.pattern for h in result.hits})
                self.assertIn('testament to', {h.pattern for h in result.hits})
                expected = first + 'a testament to tests.'
                self.assertEqual(result.word_count, len(expected.split()))

    async def test_failed_partial_stream_is_not_scored_or_regenerated(self):
        for stream_func in (_stream_chat_completion, _stream_response):
            class Provider:
                async def complete_async(self, prompt, instruction=None, on_chunk=None):
                    await on_chunk(SLOPPY)
                    raise RuntimeError('fake upstream interruption')
            settings = ServerSettings()
            prepared = _prepare_chat_request(request_body(PATHS[0]), settings)
            with patch('kingogpt.openai_server._record_slop') as record:
                events = [event async for event in stream_func(
                    Provider(), asyncio.Semaphore(1), settings, prepared, {})]
            record.assert_not_called()
            self.assertIn('upstream_error', ''.join(events))

    async def test_cancel_during_regeneration_propagates_and_releases_slot(self):
        from kingogpt.openai_server import _complete_message
        entered = asyncio.Event()
        calls = []

        class Provider:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                calls.append(instruction)
                if len(calls) == 1:
                    return SLOPPY
                entered.set()
                await asyncio.Event().wait()

        settings = ServerSettings(antislop_mode='enforce')
        prepared = _prepare_chat_request(request_body(PATHS[0]), settings)
        semaphore = asyncio.Semaphore(1)
        task = asyncio.create_task(_complete_message(Provider(), semaphore, settings, prepared))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(calls), 2)
        self.assertFalse(semaphore.locked())
