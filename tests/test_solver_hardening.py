import argparse
import asyncio
import base64
import json
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from kingogpt import api_solver, async_transport, shared, sse, token_capture
from kingogpt.exceptions import AuthenticationError, BackendError, TokenCaptureError, TokenExpiredError, UpstreamTimeoutError, UserProfileError


FAKE_SECRET = "fake-private-credential"  # antislop: ignore[hardcoded-secret] synthetic credential for mocked tests


def jwt(payload):
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return "fake." + encoded + ".signature"


def stream(status=200, lines=None, **headers):
    response = Mock(status_code=status, headers={"Content-Type": "text/event-stream", **headers})
    response.iter_lines.return_value = iter(lines or ['data: {"text":"answer"}', '', 'data: [DONE]', ''])
    response.text = response.reason = response.url = FAKE_SECRET
    return response


class ProfileTests(unittest.TestCase):
    def fetch(self, response):
        with patch.object(shared.requests, "get", return_value=response) as get:
            try:
                return shared.fetch_user_profile(FAKE_SECRET)
            finally:
                self.assertFalse(get.call_args.kwargs["allow_redirects"])
                response.close.assert_called_once()

    def test_http_errors_never_expose_upstream_body_or_reason(self):
        for status in (302, 401, 403, 500):
            with self.subTest(status=status):
                error = AuthenticationError if status in (401, 403) else UserProfileError
                with self.assertRaises(error) as caught:
                    self.fetch(stream(status))
                self.assertIn(str(status), str(caught.exception))
                self.assertNotIn(FAKE_SECRET, str(caught.exception))

    def test_non_json_and_malformed_profiles_are_typed_failures(self):
        for payload in (None, [], {}, {"data": []}, {"data": {"documents": "bad"}},
                        {"data": {"documents": [1]}}, {"data": {"documents": [{"groups": [1]}]}}):
            with self.subTest(payload=payload), self.assertRaises(UserProfileError):
                response = stream()
                response.json.return_value = payload
                self.fetch(response)
        response = stream()
        response.json.side_effect = ValueError(FAKE_SECRET)
        with self.assertRaises(UserProfileError) as caught:
            self.fetch(response)
        self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))

    def test_missing_optional_group_name_is_supported(self):
        response = stream()
        response.json.return_value = {"data": {"documents": [{"authUsersId": 1, "groups": [{}]}]}}
        self.assertEqual(self.fetch(response)["id"], 1)
        response = Mock(status_code=200, json=Mock(return_value={"data": {"documents": [{}]}}))
        self.assertIsNone(self.fetch(response)["groupName"])

    def test_network_exception_message_is_suppressed(self):
        with patch.object(shared.requests, "get", side_effect=shared.requests.Timeout(FAKE_SECRET)):
            with self.assertRaises(UserProfileError) as caught:
                shared.fetch_user_profile(FAKE_SECRET)
        self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))


class TokenTests(unittest.TestCase):

    def test_invalid_jwt_shapes_and_expiry_are_rejected_without_echo(self):
        for payload in ([], "bad", {"exp": "bad"}, {"exp": True}, {"exp": float("nan")},
                        {"exp": float("inf")}):
            with self.subTest(payload=payload), self.assertRaises(RuntimeError) as caught:
                api_solver.ensure_token_is_fresh(jwt(payload), ignore_expiry=False)
            self.assertTrue(api_solver.should_auto_refresh_token(caught.exception))
        self.assertEqual(api_solver.ensure_token_is_fresh(jwt({"exp": 9999999999}),
                                                         ignore_expiry=False)["exp"], 9999999999)

    def test_refresh_network_and_json_errors_are_safe_authentication_failures(self):
        cache = {"access_token": "fake-access", "refresh_token": "fake-refresh"}  # antislop: ignore[hardcoded-secret] synthetic credential for mocked tests
        response = Mock(status_code=200)
        response.json.side_effect = ValueError(FAKE_SECRET)
        manager = Mock()
        manager.__enter__ = Mock(return_value=response)
        manager.__exit__ = Mock(return_value=False)
        for kwargs in ({"return_value": manager}, {"side_effect": shared.requests.Timeout(FAKE_SECRET)}):
            with patch.object(shared.requests, "post", **kwargs), self.assertRaises(AuthenticationError) as caught:
                shared.refresh_cached_tokens(cache)
            self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))

    def test_zero_and_unrepresentable_past_expiry_trigger_refresh(self):
        for exp in (0, -1e100):
            with self.subTest(exp=exp), self.assertRaises(TokenExpiredError):
                api_solver.ensure_token_is_fresh(jwt({"exp": exp}), ignore_expiry=False)

    def test_refresh_rejects_missing_or_null_expiry(self):
        from unittest.mock import MagicMock
        response = MagicMock(status_code=200)
        response.__enter__.return_value = response
        for claims in ({}, {"exp": None}):
            response.json.return_value = {"accessToken": jwt(claims), "refreshToken": "fake-refresh"}
            with self.subTest(claims=claims), patch.object(shared.requests, "post", return_value=response), \
                 self.assertRaises(AuthenticationError):
                shared.refresh_cached_tokens({"access_token": "fake-old", "refresh_token": "fake-refresh"})  # antislop: ignore[hardcoded-secret] synthetic credential for mocked tests

    def test_browser_fallback_preserves_session_state_after_http_timeout(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "cache.json"))
            cache = {"access_token": "fake-old", "refresh_token": "fake-refresh",  # antislop: ignore[hardcoded-secret] synthetic credential for mocked tests
                     "session_prompt_state": {"keep": {"chatThreadId": 4}}}
            shared.write_token_cache(path, cache)
            args = argparse.Namespace(no_auto_refresh_token=False, token_cache=path,
                token_config="missing.json", profile_dir=root, token_refresh_timeout=1)
            with patch.object(shared.requests, "post", side_effect=shared.requests.Timeout(FAKE_SECRET)), \
                 patch.object(token_capture, "refresh_token_cache", new_callable=AsyncMock,
                              return_value={"access_token": "fake-new", "refresh_token": "fake-rotated"}):  # antislop: ignore[hardcoded-secret] synthetic credential for mocked tests
                result = api_solver.refresh_token_cache(args)
            self.assertEqual(result["session_prompt_state"], cache["session_prompt_state"])
            self.assertEqual(shared.load_token_cache(path), result)


class SolverTests(unittest.TestCase):
    def invoke(self, **kwargs):
        return api_solver.chat_via_api(FAKE_SECRET, {"id": 1}, "test",
            argparse.Namespace(scenario_id="test", request_timeout=2), verbose=False, **kwargs)

    def test_transient_http_retries_backoff_close_and_emit_once(self):
        responses = [stream(503), stream(429, **{"Retry-After": "7"}), stream()]
        chunks = []
        with patch.object(api_solver.requests, "post", side_effect=responses) as post, \
             patch.object(api_solver.time, "sleep") as sleep:
            self.assertEqual(self.invoke(on_chunk=chunks.append)[0], "answer")
        self.assertEqual(chunks, ["answer"])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 7])
        self.assertEqual(post.call_count, 3)
        for response in responses:
            response.close.assert_called_once()
        self.assertEqual(post.call_args.kwargs["timeout"], (10, 2))
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_retry_budget_and_long_retry_after(self):
        for headers, attempts in (({}, 3), ({"Retry-After": "120"}, 1), ({"Retry-After": "inf"}, 1)):
            responses = [stream(503, **headers) for _ in range(attempts)]
            with patch.object(api_solver.requests, "post", side_effect=responses) as post, \
                 patch.object(api_solver.time, "sleep"), self.assertRaises(shared.requests.HTTPError) as caught:
                self.invoke()
            self.assertEqual(post.call_count, attempts)
            self.assertNotIn(FAKE_SECRET, str(caught.exception))
            for response in responses:
                response.close.assert_called_once()

    def test_gateway_can_disable_inner_retries(self):
        with patch.object(api_solver.requests, "post", return_value=stream(502)) as post, \
             patch.object(api_solver.time, "sleep") as sleep, self.assertRaises(shared.requests.HTTPError):
            self.invoke(max_attempts=1)
        post.assert_called_once()
        sleep.assert_not_called()

    def test_connect_timeouts_retry_but_read_timeouts_do_not(self):
        with patch.object(api_solver.requests, "post", side_effect=[shared.requests.ConnectTimeout(FAKE_SECRET), stream()]) as post, \
             patch.object(api_solver.time, "sleep"):
            self.assertEqual(self.invoke()[0], "answer")
        self.assertEqual(post.call_count, 2)
        with patch.object(api_solver.requests, "post", side_effect=shared.requests.ReadTimeout(FAKE_SECRET)) as post, \
             self.assertRaises(BackendError) as caught:
            self.invoke()
        post.assert_called_once()
        self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))

    def test_auth_failure_after_output_does_not_trigger_refresh_or_retry(self):
        response = stream(lines=['data: {"text":"partial"}', '', 'data: {"code":"00001"}', ''])
        with patch.object(api_solver.requests, "post", return_value=response) as post, \
             self.assertRaises(BackendError) as caught:
            self.invoke()
        self.assertFalse(api_solver.should_auto_refresh_token(caught.exception))
        post.assert_called_once()
        response.close.assert_called_once()

    def test_malformed_choices_are_backend_errors(self):
        for event in ({"choices": "bad"}, {"choices": [1]}, {"choices": [{"delta": "bad"}]},
                      {"choices": [{"message": "bad"}]}):
            with self.subTest(event=event), self.assertRaises(BackendError):
                api_solver.extract_stream_text(event)

    def test_heartbeats_do_not_extend_the_stream_deadline(self):
        response = stream(lines=[":heartbeat", "", ":heartbeat", ""])
        with patch.object(api_solver.requests, "post", return_value=response) as post, \
             patch.object(sse.time, "monotonic", side_effect=[0, 1, 3]), \
             self.assertRaises(UpstreamTimeoutError):
            self.invoke()
        post.assert_called_once()
        response.close.assert_called_once()

    def test_midstream_read_failure_discards_partial_and_closes(self):
        def lines():
            yield 'data: {"text":"partial"}'
            yield ''
            raise shared.requests.ConnectionError(FAKE_SECRET)

        response = stream()
        response.iter_lines.return_value = lines()
        with patch.object(api_solver.requests, "post", return_value=response) as post, \
             self.assertRaises(BackendError) as caught:
            self.invoke()
        post.assert_called_once()
        response.close.assert_called_once()
        self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))

    def test_delete_never_echoes_error_body_and_closes(self):
        response = stream(500)
        with patch.object(api_solver.requests, "delete", return_value=response), self.assertRaises(BackendError) as caught:
            api_solver.delete_chat_thread(FAKE_SECRET, 1)
        self.assertNotIn(FAKE_SECRET, str(caught.exception))
        response.close.assert_called_once()


class AsyncTransportTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, response, callback=None, timeout=2):
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response))
        with patch.object(async_transport.httpx, "AsyncClient", return_value=client):
            return await async_transport.chat_via_api(FAKE_SECRET, {"id": 1}, "test",
                argparse.Namespace(scenario_id="test", request_timeout=timeout), on_chunk=callback)

    async def test_http_errors_do_not_echo_reason_phrase(self):
        for status in (302, 500):
            response = httpx.Response(status, extensions={"reason_phrase": FAKE_SECRET.encode()})
            with self.subTest(status=status), self.assertRaises(httpx.HTTPStatusError) as caught:
                await self.invoke(response)
            self.assertNotIn(FAKE_SECRET, str(caught.exception))
            self.assertTrue(response.is_closed)

    async def test_non_sse_and_bad_json_are_closed_backend_failures(self):
        for response in (httpx.Response(200, text="<html>"), httpx.Response(200,
            headers={"Content-Type": "text/event-stream"}, text="data: invalid\n\n")):
            with self.assertRaises(BackendError):
                await self.invoke(response)
            self.assertTrue(response.is_closed)

    async def test_native_completion_delivers_text(self):
        response = httpx.Response(200, headers={"Content-Type": "text/event-stream"},
            text='data: {"data":{"documents":[{"replies":{"text":"answer"},"is_sse_finished":true}]}}\n\n')
        callback = AsyncMock()
        self.assertEqual(await self.invoke(response, callback), "answer")
        callback.assert_awaited_once_with("answer")
        self.assertTrue(response.is_closed)

    async def test_total_timeout_closes_stuck_stream(self):
        class StuckStream(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield b":heartbeat\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                self.closed = True

        source = StuckStream()
        response = httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=source)
        with self.assertRaises(UpstreamTimeoutError):
            await self.invoke(response, timeout=0.01)
        self.assertTrue(source.closed)


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.cache_file = str(Path(root.name, "cache.json"))
        self.profile_dir = str(Path(root.name, "profile"))

    def args(self, timeout=1):
        return argparse.Namespace(timeout=timeout, cache_file=self.cache_file,
                                  profile_dir=self.profile_dir)

    async def test_storage_wait_skips_stale_tokens_during_login(self):
        fresh = {'access_token': jwt({'exp': 10000})}
        values = [
            {'access_token': jwt({'exp': 999})},
            {'access_token': jwt({'exp': 1299})},
            {'access_token': 'malformed'},
            {'access_token': jwt({})},
            fresh,
        ]
        page = Mock(evaluate=AsyncMock(side_effect=values), frames=[])
        with patch.object(token_capture.time, 'time', return_value=1000), \
             patch.object(token_capture.asyncio, 'sleep', new_callable=AsyncMock):
            result = await token_capture.wait_for_tokens(Mock(pages=[page]), 1)
        self.assertEqual(result, fresh)
        self.assertEqual(page.evaluate.await_count, len(values))

    async def test_profile_authentication_failure_is_sanitized_and_identified(self):
        with patch.object(token_capture, '_refresh_token_cache',
                          side_effect=AuthenticationError(FAKE_SECRET)), \
             self.assertRaisesRegex(TokenCaptureError, 'authentication failed') as caught:
            await token_capture.refresh_token_cache(self.args())
        self.assertNotIn(FAKE_SECRET, ''.join(traceback.format_exception(caught.exception)))

    async def test_no_pages_fails_immediately(self):
        with self.assertRaisesRegex(TokenCaptureError, "no open pages"):
            await token_capture.wait_for_tokens(Mock(pages=[]), 60)

    async def test_closed_login_page_fails_immediately(self):
        with self.assertRaisesRegex(TokenCaptureError, "closed"):
            await token_capture.find_login_frame(Mock(is_closed=Mock(return_value=True)))

    async def test_deadline_cancels_stuck_browser_work(self):
        cancelled = asyncio.Event()

        async def stuck(args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        with patch.object(token_capture, "_refresh_token_cache", side_effect=stuck), \
             self.assertRaisesRegex(TokenCaptureError, "timeout"):
            await token_capture.refresh_token_cache(self.args(timeout=0.01))
        self.assertTrue(cancelled.is_set())

    async def test_browser_error_does_not_echo_credentials(self):
        with patch.object(token_capture, "_refresh_token_cache", side_effect=RuntimeError(FAKE_SECRET)), \
             self.assertRaises(TokenCaptureError) as caught:
            await token_capture.refresh_token_cache(self.args())
        self.assertNotIn(FAKE_SECRET, "".join(traceback.format_exception(caught.exception)))

    async def test_missing_credentials_fail_without_launching_browser(self):
        with patch.object(token_capture, "resolve_credentials", return_value=("", "")), \
             self.assertRaisesRegex(TokenCaptureError, "requires credentials"):
            await token_capture.refresh_token_cache(self.args())

    async def test_stuck_storage_evaluation_obeys_deadline(self):
        async def stuck(*args):
            await asyncio.Event().wait()

        page = Mock(evaluate=AsyncMock(side_effect=stuck))
        with self.assertRaises(asyncio.TimeoutError):
            await token_capture.wait_for_tokens(Mock(pages=[page]), 0.01)
