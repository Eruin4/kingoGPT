import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
import requests

from kingogpt.openai_server import KingoGPTProvider, ServerSettings


def failure(status=500, **headers):
    response = httpx.Response(status, headers=headers, request=httpx.Request('POST', 'https://example.invalid'))
    return httpx.HTTPStatusError('upstream failure', request=response.request, response=response)


class UpstreamRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = KingoGPTProvider(ServerSettings())
        self.provider._credentials = Mock(return_value=({}, 'test-token', {}, {'id': 1}))

    async def test_transient_failure_recovers_without_duplicate_output(self):
        chunks = []

        async def success(*args, on_chunk=None, **kwargs):
            await on_chunk('answer')
            return 'answer'

        calls = 0

        async def upstream(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise failure()
            return await success(*args, **kwargs)

        async def emit(chunk):
            chunks.append(chunk)

        with patch('kingogpt.async_transport.chat_via_api', side_effect=upstream), \
             patch('kingogpt.openai_server.asyncio.sleep', new_callable=AsyncMock) as sleep:
            self.assertEqual(await self.provider.complete_async('prompt', on_chunk=emit), 'answer')
        self.assertEqual(chunks, ['answer'])
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(2)

    async def test_retry_budget_and_retry_after(self):
        with patch('kingogpt.async_transport.chat_via_api', side_effect=failure(503, **{'Retry-After': '9'})) as upstream, \
             patch('kingogpt.openai_server.asyncio.sleep', new_callable=AsyncMock) as sleep:
            with self.assertRaises(httpx.HTTPStatusError):
                await self.provider.complete_async('prompt')
        self.assertEqual(upstream.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [9, 9])

    async def test_permanent_errors_and_long_retry_after_fail_immediately(self):
        for exc in (failure(400), failure(413), failure(429, **{'Retry-After': '120'}), ValueError('bad payload')):
            with self.subTest(exc=exc), \
                 patch('kingogpt.async_transport.chat_via_api', side_effect=exc) as upstream, \
                 patch('kingogpt.openai_server.asyncio.sleep', new_callable=AsyncMock) as sleep:
                with self.assertRaises(type(exc)):
                    await self.provider.complete_async('prompt')
                self.assertEqual(upstream.call_count, 1)
                sleep.assert_not_awaited()

    async def test_never_retries_after_a_chunk(self):
        async def partial(*args, on_chunk=None, **kwargs):
            await on_chunk('partial')
            raise failure()

        with patch('kingogpt.async_transport.chat_via_api', side_effect=partial) as upstream, \
             patch('kingogpt.openai_server.asyncio.sleep', new_callable=AsyncMock) as sleep:
            with self.assertRaises(httpx.HTTPStatusError):
                await self.provider.complete_async('prompt', on_chunk=AsyncMock())
        self.assertEqual(upstream.call_count, 1)
        sleep.assert_not_awaited()

    async def test_cancel_during_backoff_stops_request(self):
        with patch('kingogpt.async_transport.chat_via_api', side_effect=failure()) as upstream, \
             patch('kingogpt.openai_server.asyncio.sleep', side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await self.provider.complete_async('prompt')
        self.assertEqual(upstream.call_count, 1)

    def test_sync_provider_recovers_http_failure(self):
        response = requests.Response()
        response.status_code = 502
        exc = requests.HTTPError('upstream failure', response=response)
        with patch('kingogpt.api_solver.chat_via_api', side_effect=[exc, ('answer', None, None)]) as upstream, \
             patch('kingogpt.openai_server.time.sleep') as sleep:
            self.assertEqual(self.provider.complete('prompt'), 'answer')
        self.assertEqual(upstream.call_count, 2)
        sleep.assert_called_once_with(2)
