"""Cleanup targets only disposable native threads owned by this invocation."""
import argparse
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

import anyio
import httpx

from kingogpt import api_solver, async_transport
from kingogpt.exceptions import BackendError, NativeIncompleteError, UpstreamTimeoutError
from kingogpt.openai_server import KingoGPTProvider, ServerSettings
from test_upstream_stop import PendingGeneration


def event(*, thread=123, finished=True, reason="stop"):
    doc = {"replies":{"text":"answer"}, "is_sse_finished":finished, "finish_reason":reason}
    if thread is not None:
        doc["chat_threads_id"] = thread
    return 'data: ' + json.dumps({"data":{"documents":[doc]}}) + '\n\n'


def args(timeout=10):
    return argparse.Namespace(request_timeout=timeout, scenario_id="scenario")


class SyncCleanupTests(unittest.TestCase):
    def invoke(self, **kwargs):
        return api_solver.chat_via_api("synthetic-token", {"id":7}, "hello", args(),
                                      verbose=False, delete_after_use=True, **kwargs)

    def test_success_closes_stream_before_deleting_observed_thread(self):
        response = Mock(status_code=200, headers={"Content-Type":"text/event-stream"})
        response.iter_lines.return_value = event().splitlines()
        def deleted(token, thread, **kwargs):
            response.close.assert_called_once()
            self.assertEqual((token, thread, kwargs), ("synthetic-token", 123, {"timeout":2}))
        with patch.object(api_solver, "_open_query_stream", return_value=response), \
             patch.object(api_solver, "delete_chat_thread", side_effect=deleted) as delete, \
             patch.object(api_solver.requests, "post") as stop:
            self.assertEqual(self.invoke(chat_room_id=99)[0], "answer")
        delete.assert_called_once()
        stop.assert_not_called()

    def test_failed_incomplete_or_callback_aborted_streams_stop_then_delete(self):
        for failure in ("truncated", "incomplete", "callback"):
            with self.subTest(failure=failure):
                response = Mock(status_code=200, headers={"Content-Type":"text/event-stream"})
                response.iter_lines.return_value = event(finished=failure != "truncated",
                    reason="length" if failure == "incomplete" else "stop").splitlines()
                order = []
                response.close.side_effect = lambda: order.append("close")
                stopped = Mock(status_code=200)
                def stop(*a, **kw):
                    order.append("stop")
                    self.assertEqual(kw["json"]["chat_threads_id"], 123)
                    self.assertEqual(kw["timeout"], 2)
                    return stopped
                callback = Mock(side_effect=RuntimeError("callback")) if failure == "callback" else None
                error = {"truncated":BackendError, "incomplete":NativeIncompleteError, "callback":RuntimeError}[failure]
                with patch.object(api_solver, "_open_query_stream", return_value=response), \
                     patch.object(api_solver.requests, "post", side_effect=stop), \
                     patch.object(api_solver, "delete_chat_thread", side_effect=lambda *a, **kw: order.append("delete")), \
                     self.assertRaises(error):
                    self.invoke(on_chunk=callback)
                self.assertEqual(order, ["close", "stop", "delete"])
                stopped.close.assert_called_once()

    def test_cleanup_failures_do_not_expose_details_or_discard_answer(self):
        response = Mock(status_code=200, headers={"Content-Type":"text/event-stream"})
        response.iter_lines.return_value = event().splitlines()
        with patch.object(api_solver, "_open_query_stream", return_value=response), \
             patch.object(api_solver, "delete_chat_thread", side_effect=RuntimeError("private detail")), \
             self.assertLogs("kingogpt.api_solver", level="WARNING") as logs:
            self.assertEqual(self.invoke()[0], "answer")
        self.assertNotIn("private detail", " ".join(logs.output))

    def test_placeholder_absent_and_persistent_thread_ids_are_never_deleted(self):
        for mode, thread in (("playground", 1), ("playground_vision", 1), ("chat", None)):
            with self.subTest(mode=mode):
                response = Mock(status_code=200, headers={"Content-Type":"text/event-stream"})
                response.iter_lines.return_value = event(thread=thread).splitlines()
                with patch.object(api_solver, "_open_query_stream", return_value=response), \
                     patch.object(api_solver, "delete_chat_thread") as delete:
                    self.assertEqual(self.invoke(upstream_mode=mode)[0], "answer")
                delete.assert_not_called()
        with patch.object(api_solver, "_open_query_stream") as query, self.assertRaises(ValueError):
            self.invoke(chat_thread_id=456)
        query.assert_not_called()


class AsyncCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, route, **kwargs):
        client = httpx.AsyncClient(transport=httpx.MockTransport(route))
        with patch.object(async_transport.httpx, "AsyncClient", return_value=client):
            return await async_transport.chat_via_api("synthetic-token", {"id":7}, "hello", args(),
                                                      delete_after_use=True, **kwargs)

    async def test_success_and_failures_close_then_delete_only_current_thread(self):
        for failure in (None, "truncated", "incomplete", "callback"):
            with self.subTest(failure=failure):
                calls = []
                source = httpx.Response(200, headers={"Content-Type":"text/event-stream"},
                    text=event(finished=failure != "truncated", reason="length" if failure == "incomplete" else "stop"))
                def route(request):
                    calls.append(request)
                    if request.url.path.endswith("/queries"):
                        return source
                    self.assertTrue(source.is_closed)
                    return httpx.Response(200, json={"code":200})
                callback = AsyncMock(side_effect=RuntimeError("callback")) if failure == "callback" else None
                if failure is None:
                    self.assertEqual(await self.invoke(route), "answer")
                else:
                    error = {"truncated":BackendError, "incomplete":NativeIncompleteError, "callback":RuntimeError}[failure]
                    with self.assertRaises(error):
                        await self.invoke(route, on_chunk=callback)
                self.assertEqual([r.method for r in calls], ["POST", "DELETE"] if failure is None else ["POST", "POST", "DELETE"])
                self.assertEqual(calls[-1].url.path, "/v2/datahub/chats/threads/123")
                self.assertEqual(calls[-1].extensions["timeout"]["read"], 2)
                if failure:
                    self.assertEqual(json.loads(calls[1].content)["chat_threads_id"], 123)

    async def test_cancel_and_timeout_stop_then_delete_after_stream_closes(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                source = PendingGeneration(123)
                calls = []
                async def route(request):
                    calls.append(request)
                    if request.url.path.endswith("/queries"):
                        return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, stream=source)
                    self.assertTrue(source.closed)
                    await asyncio.sleep(0)
                    return httpx.Response(200)
                client = httpx.AsyncClient(transport=httpx.MockTransport(route))
                with patch.object(async_transport.httpx, "AsyncClient", return_value=client):
                    task = asyncio.create_task(async_transport.chat_via_api("synthetic-token", {"id":7}, "hello",
                        args(0.02 if timeout else 10), delete_after_use=True))
                    await asyncio.wait_for(source.waiting.wait(), 1)
                    if not timeout:
                        task.cancel()
                    with self.assertRaises(UpstreamTimeoutError if timeout else asyncio.CancelledError):
                        await asyncio.wait_for(task, 1)
                self.assertEqual([r.url.path for r in calls], ["/v2/athena/chats/m1/queries",
                    "/v2/athena/chats/m1/queries/stop", "/v2/datahub/chats/threads/123"])
                self.assertTrue(client.is_closed)

    async def test_anyio_disconnect_cancellation_shields_cleanup(self):
        source = PendingGeneration(123)
        deleted = asyncio.Event()
        async def route(request):
            if request.method == "DELETE":
                await asyncio.sleep(0)
                deleted.set()
                return httpx.Response(200)
            if request.url.path.endswith("/stop"):
                await asyncio.sleep(0)
                return httpx.Response(200)
            return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, stream=source)
        async with anyio.create_task_group() as group:
            group.start_soon(self.invoke, route)
            await source.waiting.wait()
            group.cancel_scope.cancel()
        self.assertTrue(deleted.is_set())

    async def test_playground_placeholder_and_missing_ids_never_delete(self):
        for mode, thread in (("playground", 1), ("playground_vision", 1), ("chat", None)):
            calls = []
            def route(request):
                calls.append(request)
                return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, text=event(thread=thread))
            self.assertEqual(await self.invoke(route, upstream_mode=mode), "answer")
            self.assertEqual(len(calls), 1)

    async def test_retained_thread_requires_echo_and_only_deletes_the_confirmed_thread(self):
        for wrong_echo in (456, 1, None):
            with self.subTest(wrong_echo=wrong_echo):
                requests = []
                replies = iter([event(thread=123), event(thread=wrong_echo)])

                def route(request):
                    requests.append(request)
                    if request.method == 'DELETE':
                        return httpx.Response(200)
                    return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, text=next(replies))

                make_client = httpx.AsyncClient
                thread = async_transport.RetainedChat('synthetic-token', {'id': 7}, args(), 99)
                with patch.object(async_transport.httpx, 'AsyncClient', side_effect=lambda **kw:
                                  make_client(transport=httpx.MockTransport(route), **kw)):
                    self.assertEqual(await thread.send('initial'), 'answer')
                    with self.assertRaises(BackendError):
                        await thread.send('continuation')
                    await thread.close()
                self.assertNotIn('chat_threads_id', json.loads(requests[0].content))
                self.assertEqual(json.loads(requests[1].content)['chat_threads_id'], 123)
                self.assertEqual(requests[2].url.path, '/v2/datahub/chats/threads/123')

    async def test_delete_errors_preserve_answer_and_original_generation_error(self):
        for completed in (True, False):
            def route(request):
                if request.method == "DELETE":
                    raise httpx.ConnectError("private detail")
                if request.url.path.endswith("/stop"):
                    return httpx.Response(500, text="private detail")
                return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, text=event(finished=completed))
            with self.assertLogs("kingogpt.async_transport", level="WARNING") as logs:
                if completed:
                    self.assertEqual(await self.invoke(route), "answer")
                else:
                    with self.assertRaises(BackendError):
                        await self.invoke(route)
            self.assertNotIn("private detail", " ".join(logs.output))

    async def test_delete_timeout_has_a_separate_bounded_deadline(self):
        async def route(request):
            if request.method == "DELETE":
                await asyncio.Event().wait()
            return httpx.Response(200, headers={"Content-Type":"text/event-stream"}, text=event())
        original_wait_for = asyncio.wait_for
        deadlines = []
        async def short_wait_for(awaitable, timeout):
            deadlines.append(timeout)
            return await original_wait_for(awaitable, 0.01 if timeout == 2 else timeout)
        with patch.object(async_transport.asyncio, "wait_for", side_effect=short_wait_for), \
             self.assertLogs("kingogpt.async_transport", level="WARNING"):
            self.assertEqual(await self.invoke(route), "answer")
        self.assertEqual(deadlines, [10, 2])


class ProviderCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_provider_paths_enable_native_cleanup(self):
        provider = KingoGPTProvider(ServerSettings(upstream_mode="chat"))
        provider._credentials = Mock(return_value=({}, "synthetic-token", {}, {"id":7}))
        with patch.object(api_solver, "chat_via_api", return_value=("answer", 14, 123)) as sync:
            self.assertEqual(provider.complete("hello"), "answer")
        self.assertTrue(sync.call_args.kwargs["delete_after_use"])
        self.assertIsNone(sync.call_args.kwargs["chat_thread_id"])
        with patch.object(async_transport, "chat_via_api", new=AsyncMock(return_value="answer")) as query:
            self.assertEqual(await provider.complete_async("hello"), "answer")
        self.assertTrue(query.call_args.kwargs["delete_after_use"])
