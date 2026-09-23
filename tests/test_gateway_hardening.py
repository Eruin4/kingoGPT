import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from kingogpt import agent, async_transport
from kingogpt.exceptions import AuthenticationError, BackendError
from kingogpt.openai_server import (
    KingoGPTProvider, ServerSettings, _prepare_chat_request, _start_stream,
    _stop_stream, _stream_chat_completion, _stream_response, create_app,
)


class FakeProvider:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append(prompt)
        text = '<decision>{"operation":"finish","answer":"done"}</decision>'
        if on_chunk:
            on_chunk(text)
        return text


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeProvider()
        self.client = TestClient(create_app(provider=self.provider))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def reject(self, path, body, param):
        response = self.client.post(path, json={"model": "kingogpt", **body})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["error"]["param"], param)
        self.assertEqual(self.provider.calls, [])

    def test_invalid_chat_shapes_fail_before_inference(self):
        base = {"messages": [{"role": "user", "content": "hello"}]}
        cases = [
            ({"tool_choice": {"function": "bad"}}, "tool_choice"),
            ({"tool_choice": {"type": "function", "function": []}}, "tool_choice"),
            ({"messages": [{"role": "nonsense", "content": "hi"}]}, "messages.0.role"),
            ({"messages": [{"role": [], "content": "hi"}]}, "messages.0.role"),
            ({"messages": [{"role": "user", "content": 17}]}, "messages.0.content"),
            ({"messages": [{"role": "assistant", "tool_calls": ["bad"]}]}, "messages.0.tool_calls.0"),
            ({"messages": [{"role": "tool", "content": "hi"}]}, "messages.0.tool_call_id"),
            ({"stream_options": "bad"}, "stream_options"),
            ({"stream_options": {"include_usage": "true"}}, "stream_options.include_usage"),
            ({"stream": "true"}, "stream"),
            ({"parallel_tool_calls": []}, "parallel_tool_calls"),
        ]
        for extra, param in cases:
            with self.subTest(extra=extra):
                self.reject("/v1/chat/completions", {**base, **extra}, param)

    def test_unsupported_controls_on_both_endpoints(self):
        controls = {
            "max_tokens": 1, "max_completion_tokens": 1, "max_output_tokens": 1,
            "stop": ["END"], "temperature": 0, "top_p": 1,
            "response_format": {"type": "json_object"},
            "text": {"format": {"type": "json_schema"}},
            "reasoning": {"effort": "high"}, "n": 2,
        }
        for path, base in [("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/v1/responses", {"input": "hi"})]:
            for param, value in controls.items():
                with self.subTest(path=path, param=param):
                    self.reject(path, {**base, param: value}, param)

    def test_media_rejected_on_both_endpoints(self):
        for part in [{"type": "image_url", "image_url": {"url": "https://example.invalid/image"}},
                     {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                     {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]:
            messages = [{"role": "user", "content": [{"type": "text", "text": "describe"}, part]}]
            for path, field in [("/v1/chat/completions", "messages"), ("/v1/responses", "input")]:
                with self.subTest(path=path, part=part):
                    self.reject(path, {field: messages}, f"{field}.0.content.1")

    def test_text_defaults_still_work(self):
        response = self.client.post("/v1/chat/completions", json={
            "model": "kingogpt", "messages": [{"role": "developer", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            "response_format": {"type": "text"}, "n": 1, "temperature": None,
        })
        self.assertEqual(response.status_code, 200)
        response = self.client.post("/v1/responses", json={
            "model": "kingogpt", "input": "hello", "text": {"format": {"type": "text"}},
        })
        self.assertEqual(response.status_code, 200)


def frame(text, **fields):
    return ("data: " + json.dumps({"code": "200", "data": {"documents": [
        {"replies": {"text": text}, **fields}]}}, ensure_ascii=False) + "\n\n").encode()


class BlockingStream(httpx.AsyncByteStream):
    def __init__(self, *, partial=True):
        self.waiting = asyncio.Event()
        self.closed = False
        self.partial = partial

    async def __aiter__(self):
        if self.partial:
            yield frame("partial response long enough to flush the cleaner")
        self.waiting.set()
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class CancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_failure_closes_suspended_generator(self):
        for path in ("/v1/chat/completions", "/v1/responses"):
            with self.subTest(path=path):
                source = BlockingStream()
                transport = httpx.MockTransport(lambda request: httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, stream=source))
                client = httpx.AsyncClient(transport=transport)
                provider = KingoGPTProvider(ServerSettings())
                app = create_app(provider=provider)
                body = {"model": "kingogpt", "stream": True}
                body.update({"input": "hello"} if path.endswith("responses") else
                            {"messages": [{"role": "user", "content": "hello"}]})

                async def receive():
                    return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

                async def send(message):
                    if b"partial response" in message.get("body", b""):
                        raise OSError("Connection closed during send")

                scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                         "method": "POST", "path": path, "raw_path": path.encode(),
                         "root_path": "", "query_string": b"", "scheme": "http",
                         "http_version": "1.1", "headers": [(b"content-type", b"application/json")],
                         "server": ("test", 80), "client": ("test", 1234)}
                with patch.object(provider, "_credentials", return_value=({}, "fake", {}, {"id": 1})), \
                     patch.object(async_transport.httpx, "AsyncClient", return_value=client):
                    with self.assertRaises(ClientDisconnect):
                        await asyncio.wait_for(app(scope, receive, send), 2)
                self.assertTrue(source.closed)
                self.assertTrue(client.is_closed)

    async def test_asgi_disconnect_closes_upstream(self):
        for path in ("/v1/chat/completions", "/v1/responses"):
            with self.subTest(path=path):
                source = BlockingStream()
                transport = httpx.MockTransport(lambda request: httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, stream=source))
                client = httpx.AsyncClient(transport=transport)
                provider = KingoGPTProvider(ServerSettings())
                app = create_app(provider=provider)
                body = {"model": "kingogpt", "stream": True}
                body.update({"input": "hello"} if path.endswith("responses") else
                            {"messages": [{"role": "user", "content": "hello"}]})
                sent_request = False
                output = []

                async def receive():
                    nonlocal sent_request
                    if not sent_request:
                        sent_request = True
                        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
                    await source.waiting.wait()
                    return {"type": "http.disconnect"}

                async def send(message):
                    output.append(message)

                scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                         "method": "POST", "path": path, "raw_path": path.encode(),
                         "root_path": "", "query_string": b"", "scheme": "http",
                         "http_version": "1.1", "headers": [(b"content-type", b"application/json")],
                         "server": ("test", 80), "client": ("test", 1234)}
                with patch.object(provider, "_credentials", return_value=({}, "fake", {}, {"id": 1})), \
                     patch.object(async_transport.httpx, "AsyncClient", return_value=client):
                    await asyncio.wait_for(app(scope, receive, send), 2)
                self.assertTrue(source.closed)
                self.assertTrue(client.is_closed)
                self.assertEqual(output[0]["status"], 200)

    async def test_disconnect_closes_upstream_and_releases_slot(self):
        for factory in (_stream_chat_completion, _stream_response):
            for partial in (True, False):
                for tools in (False, True):
                    with self.subTest(factory=factory.__name__, partial=partial, tools=tools):
                        source = BlockingStream(partial=partial)
                        transport = httpx.MockTransport(lambda request: httpx.Response(
                            200, headers={"Content-Type": "text/event-stream"}, stream=source))
                        client = httpx.AsyncClient(transport=transport)
                        provider = KingoGPTProvider(ServerSettings())
                        settings = ServerSettings()
                        semaphore = asyncio.Semaphore(1)
                        body = {"model": "kingogpt", "messages": [{"role": "user", "content": "hi"}]}
                        if tools:
                            body["tools"] = [{"type": "function", "function": {
                                "name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
                        prepared = _prepare_chat_request(body, settings)

                        async def consume():
                            async for _ in factory(provider, semaphore, settings, prepared, {}):
                                pass

                        with patch.object(provider, "_credentials", return_value=({}, "fake", {}, {"id": 1})), \
                             patch.object(async_transport.httpx, "AsyncClient", return_value=client):
                            consumer = asyncio.create_task(consume())
                            try:
                                await asyncio.wait_for(source.waiting.wait(), 2)
                                self.assertTrue(semaphore.locked())
                                consumer.cancel()
                                with self.assertRaises(asyncio.CancelledError):
                                    await asyncio.wait_for(consumer, 2)
                                self.assertTrue(source.closed)
                                self.assertTrue(client.is_closed)
                                await asyncio.wait_for(semaphore.acquire(), 0.5)
                                semaphore.release()
                            finally:
                                consumer.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await consumer

    async def test_cancel_queued_request_does_not_call_provider(self):
        provider = AsyncMock()
        semaphore = asyncio.Semaphore(0)
        queue, task = _start_stream(provider, semaphore, {"prompt": "hi", "instruction": None})
        await asyncio.sleep(0)
        await _stop_stream(task)
        provider.complete_async.assert_not_called()
        self.assertTrue(queue.empty())

    async def test_slow_consumer_has_bounded_buffer_and_cleans_up(self):
        stopped = asyncio.Event()
        produced = []

        class Provider:
            async def complete_async(self, prompt, instruction, on_chunk):
                try:
                    for i in range(1000):
                        produced.append(i)
                        await on_chunk("chunk")
                finally:
                    stopped.set()

        semaphore = asyncio.Semaphore(1)
        queue, task = _start_stream(Provider(), semaphore, {"prompt": "hi", "instruction": None})
        await asyncio.sleep(0)
        self.assertEqual(queue.qsize(), 16)
        self.assertEqual(len(produced), 17)
        await _stop_stream(task)
        self.assertTrue(stopped.is_set())
        self.assertFalse(semaphore.locked())


class AsyncTransportTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, content, *, status=200, content_type="text/event-stream"):
        transport = httpx.MockTransport(lambda request: httpx.Response(
            status, headers={"Content-Type": content_type}, content=content))
        client = httpx.AsyncClient(transport=transport)
        chunks = []

        async def emit(chunk):
            chunks.append(chunk)

        with patch.object(async_transport.httpx, "AsyncClient", return_value=client):
            try:
                answer = await async_transport.chat_via_api(
                    "fake", {"id": 1}, "hi", KingoGPTProvider(ServerSettings()).args, on_chunk=emit)
                return answer, chunks
            finally:
                self.assertTrue(client.is_closed)

    async def test_unicode_heartbeats_and_completion(self):
        answer, chunks = await self.invoke(b": heartbeat\n\n" + frame("ignore", event="check") +
            frame("안녕 ") + frame("세상", is_sse_finished=True, finish_reason="stop"))
        self.assertEqual(answer, "안녕 세상")
        self.assertEqual(chunks, ["안녕 ", "세상"])
        self.assertEqual((await self.invoke(frame("ok") + b"data: [DONE]"))[0], "ok")

    async def test_incomplete_invalid_and_failed_streams_close(self):
        for content in (frame("partial"), b"data: bad\n\n", b"data: [DONE]\n\n",
                        frame("partial", is_sse_finished=True, finish_reason="length")):
            with self.subTest(content=content), self.assertRaises(BackendError):
                await self.invoke(content)
        with self.assertRaises(AuthenticationError):
            await self.invoke(b"", status=401)
        with self.assertRaises(BackendError):
            await self.invoke(b"<html>", content_type="text/html")

    async def test_refresh_only_before_first_chunk(self):
        provider = KingoGPTProvider(ServerSettings())
        state = ({}, "fake", {}, {"id": 1})
        with patch.object(provider, "_credentials", return_value=state) as auth, \
             patch.object(async_transport, "chat_via_api", new=AsyncMock(
                 side_effect=[AuthenticationError("expired"), "ok"])) as chat:
            self.assertEqual(await provider.complete_async("hi"), "ok")
            self.assertEqual(chat.await_count, 2)
            self.assertEqual(auth.call_count, 2)

        async def partial(*args, **kwargs):
            await kwargs["on_chunk"]("partial")
            raise AuthenticationError("expired")

        with patch.object(provider, "_credentials", return_value=state) as auth, \
             patch.object(async_transport, "chat_via_api", side_effect=partial) as chat:
            with self.assertRaises(AuthenticationError):
                await provider.complete_async("hi")
            self.assertEqual(chat.await_count, 1)
            auth.assert_called_once()


class AgentModelTests(unittest.TestCase):
    def test_cli_model_default_environment_and_override(self):
        for env, extra, expected in [("", [], "kingogpt"), ("custom", [], "custom"),
                                     ("custom", ["--model", "override"], "override")]:
            with self.subTest(env=env, extra=extra), \
                 patch.dict(os.environ, {"KINGOGPT_MODEL_ID": env}), \
                 patch("sys.argv", ["kingogpt-agent", *extra, "hello"]), \
                 patch.object(agent, "run_agent", new=AsyncMock(return_value=0)) as run:
                with self.assertRaises(SystemExit) as exit:
                    agent.main()
                self.assertEqual(exit.exception.code, 0)
                self.assertEqual(run.call_args.args[0].model, expected)

    def test_local_custom_model_reaches_embedded_gateway(self):
        provider = FakeProvider()
        settings_seen = []

        def embedded(*, settings):
            settings_seen.append(settings)
            return create_app(settings=settings, provider=provider)

        with tempfile.TemporaryDirectory() as root, \
             patch("sys.argv", ["kingogpt-agent", "--local", "--workspace", root,
                   "--run-dir", str(Path(root, "run")), "--model", "custom-model", "hello"]), \
             patch("kingogpt.openai_server.create_app", side_effect=embedded), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exit:
                agent.main()
            self.assertEqual(exit.exception.code, 0)
        self.assertEqual(settings_seen[0].model_id, "custom-model")
        self.assertEqual(len(provider.calls), 1)
