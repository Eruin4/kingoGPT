"""Synthetic credentials; real files, OS locks, processes and async cancellation."""
import argparse
import asyncio
import base64
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from kingogpt import api_solver, shared, token_capture
from kingogpt.auth_cache import cache_lock, profile_lock
from kingogpt.client import KingoGPTClient
from kingogpt.exceptions import TokenCaptureError
from kingogpt.exceptions import AuthenticationError, BackendError
from kingogpt.openai_server import KingoGPTProvider, ServerSettings


def jwt(tag, lifetime=3600):
    body = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + lifetime,
                                               "tag": tag}).encode()).decode().rstrip("=")
    return "fake." + body + ".signature"


def refresh_worker(path, rejected, new_token, ready, start, count, results):
    def refresh(cache):
        with count.get_lock():
            count.value += 1
        time.sleep(0.1)
        return {**cache, "access_token": new_token, "refresh_token": "synthetic-rotation"}
    ready.put(True)
    if not start.wait(5):
        return
    args = argparse.Namespace(no_auto_refresh_token=False, token_cache=path, token_refresh_timeout=2)
    with patch.object(api_solver, "refresh_cached_tokens", side_effect=refresh):
        result = api_solver.refresh_token_cache(args, rejected_token=rejected)
    results.put(result["access_token"] == new_token)


def hold_lock_worker(path, ready):
    with cache_lock(path):
        ready.set()
        time.sleep(60)


def session_worker(path, key):
    api_solver.persist_session_prompt_state(path, key, prompt_hash=key, chat_room_id=14, chat_thread_id=1)


class CoordinationTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = str(Path(root.name, "cache.json"))

    def args(self):
        return argparse.Namespace(no_auto_refresh_token=False, token_cache=self.path,
                                  token_refresh_timeout=1)

    def test_two_processes_refresh_one_rejected_token_once(self):
        old, new = jwt("old"), jwt("new")
        shared.write_token_cache(self.path, {"access_token": old, "refresh_token": "synthetic",
                                            "session_prompt_state": {"keep": {"chatThreadId": 7}}})
        ctx = multiprocessing.get_context("spawn")
        ready, results, start, count = ctx.Queue(), ctx.Queue(), ctx.Event(), ctx.Value("i", 0)
        processes = [ctx.Process(target=refresh_worker, args=(self.path, old, new, ready, start, count, results))
                     for _ in range(2)]
        try:
            for process in processes:
                process.start()
            for _ in processes:
                self.assertTrue(ready.get(timeout=10))
            start.set()
            self.assertEqual([results.get(timeout=10) for _ in processes], [True, True])
            for process in processes:
                process.join(10)
                self.assertEqual(process.exitcode, 0)
            self.assertEqual(count.value, 1)
            self.assertEqual(shared.load_token_cache(self.path)["session_prompt_state"]["keep"]["chatThreadId"], 7)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
            ready.close()
            results.close()

    def test_changed_fresh_cache_reused_even_before_function_entry(self):
        shared.write_token_cache(self.path, {"access_token": jwt("peer")})
        with patch.object(api_solver, "refresh_cached_tokens") as refresh, \
             patch.object(token_capture, "refresh_token_cache") as browser:
            result = api_solver.refresh_token_cache(self.args(), rejected_token="rejected")
        self.assertTrue(result["access_token"])
        refresh.assert_not_called()
        browser.assert_not_called()

    def test_fresh_but_rejected_token_and_changed_expiring_token_are_renewed(self):
        for old, rejected in [(jwt("rejected"), None), (jwt("near-expiry", 10), "previous")]:
            shared.write_token_cache(self.path, {"access_token": old, "refresh_token": "synthetic"})
            with patch.object(api_solver, "refresh_cached_tokens", return_value={"access_token": jwt("new")}) as refresh:
                api_solver.refresh_token_cache(self.args(), rejected_token=rejected or old)
            refresh.assert_called_once()

    def test_disabled_refresh_creates_no_files(self):
        args = self.args()
        args.no_auto_refresh_token = True
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            api_solver.refresh_token_cache(args)
        self.assertEqual(list(Path(self.path).parent.iterdir()), [])

    def test_sidecar_is_private_and_stable_between_acquisitions(self):
        with cache_lock(self.path) as first:
            inode = first.path.stat().st_ino
            self.assertEqual(first.path.stat().st_mode & 0o777, 0o600)
        with cache_lock(self.path) as second:
            self.assertEqual(second.path.stat().st_ino, inode)

    def test_lock_wait_is_bounded_and_an_alias_uses_same_lock(self):
        if not hasattr(__import__("os"), "symlink"):
            self.skipTest("Directory aliases unavailable")
        link = Path(self.path).parent / "alias"
        link.symlink_to(Path(self.path).parent, target_is_directory=True)
        alias = str(link / "cache.json")
        with cache_lock(self.path), self.assertRaisesRegex(TokenCaptureError, "Timed out"):
            with cache_lock(alias, timeout=0.02):
                self.fail("Acquired an already-owned cache")
        with cache_lock(alias, timeout=0.1):
            pass

    def test_non_finite_or_non_positive_lock_deadlines_fail_before_creating_files(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(TokenCaptureError, "positive"):
                with cache_lock(self.path, timeout):
                    pass
        self.assertEqual(list(Path(self.path).parent.iterdir()), [])

    def test_separate_process_session_patches_preserve_both_keys_and_credentials(self):
        shared.write_token_cache(self.path, {"access_token": "synthetic-current"})
        ctx = multiprocessing.get_context("spawn")
        processes = [ctx.Process(target=session_worker, args=(self.path, key)) for key in ("a", "b")]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(10)
                self.assertEqual(process.exitcode, 0)
            cache = shared.load_token_cache(self.path)
            self.assertEqual(cache["access_token"], "synthetic-current")
            self.assertEqual(set(cache["session_prompt_state"]), {"a", "b"})
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)

    def test_provider_rejection_reuses_token_already_renewed_by_another_provider(self):
        old, new = jwt("old"), jwt("peer")
        shared.write_token_cache(self.path, {"access_token": old, "refresh_token": "synthetic"})
        provider = KingoGPTProvider(ServerSettings(token_cache=self.path))
        calls = 0
        def inference(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                with cache_lock(self.path):
                    shared.write_token_cache(self.path, {"access_token": new})
                raise AuthenticationError("synthetic rejected token")
            self.assertEqual(args[0], new)
            return "answer", 14, 9
        with patch.object(api_solver, "load_or_refresh_token", return_value=({}, old, {}, {"id": 1})), \
             patch.object(api_solver, "chat_via_api", side_effect=inference), \
             patch.object(api_solver, "fetch_user_profile", return_value={"id": 1}), \
             patch.object(api_solver, "refresh_cached_tokens") as refresh:
            self.assertEqual(provider.complete("test"), "answer")
        refresh.assert_not_called()
        self.assertEqual(calls, 2)

    def test_process_exit_releases_lock_without_deleting_sidecar(self):
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Event()
        process = ctx.Process(target=hold_lock_worker, args=(self.path, ready))
        try:
            process.start()
            self.assertTrue(ready.wait(10))
            with self.assertRaises(TokenCaptureError):
                with cache_lock(self.path, timeout=0.02):
                    pass
            process.terminate()
            process.join(5)
            self.assertIsNotNone(process.exitcode)
            with cache_lock(self.path, timeout=0.2):
                pass
        finally:
            if process.is_alive():
                process.terminate()
            process.join(5)

    def test_auth_paths_match_across_entry_points_and_respect_overrides(self):
        cache, config, profile = (str(Path(self.path).parent / name) for name in ("token", "login", "browser"))
        env = {"KINGOGPT_TOKEN_CACHE": cache, "KINGOGPT_TOKEN_CONFIG": config, "KINGOGPT_PROFILE_DIR": profile}
        with patch.dict(os.environ, env), patch("sys.argv", ["kingogpt"]):
            solver = api_solver.parse_args()
            capture = token_capture.parse_args()
            client = KingoGPTClient()._args
            self.assertEqual((capture.cache_file, capture.config_file, capture.profile_dir), (cache, config, profile))
            for args in (solver, client):
                self.assertEqual((args.token_cache, args.token_config, args.profile_dir), (cache, config, profile))
            self.assertEqual(KingoGPTClient(token_cache="other")._args.token_cache, "other")
            with patch("sys.argv", ["kingogpt", "--token-cache", "other"]):
                self.assertEqual(api_solver.parse_args().token_cache, "other")
            with patch("sys.argv", ["kingogpt", "--cache-file", "other"]):
                self.assertEqual(token_capture.parse_args().cache_file, "other")

    def test_cli_uses_legacy_directory_as_a_group(self):
        package = Path(self.path).parent
        with patch.dict(os.environ, {}, clear=True), patch.object(shared, "__file__", str(package / "shared.py")):
            self.assertEqual(shared.auth_paths(legacy_cli=True), shared.auth_paths())
            (package / "kingogpt_config.json").touch()
            legacy = shared.auth_paths(legacy_cli=True)
            self.assertEqual([path.parent for path in legacy], [package] * 3)
            self.assertEqual([path.parent for path in shared.auth_paths()], [Path("state")] * 3)

    def test_room_and_thread_decide_whether_to_resend_session_instructions(self):
        rules = "Keep ticket identifiers verbatim."
        key = api_solver.build_state_key("mine", api_solver.create_prompt_hash(rules))
        for saved, expected in [
            ({"chatRoomId": 14}, None),
            ({"chatRoomId": 14, "chatThreadId": False}, None),
            ({"chatRoomId": 12, "chatThreadId": 99}, None),
            ({"chatRoomId": "14", "chatThreadId": "99"}, 99),
        ]:
            for entry in ("client", "cli"):
                cache = {"session_prompt_state": {key: saved}}
                with self.subTest(entry=entry, saved=saved), \
                     patch.object(api_solver, "load_or_refresh_token", return_value=(cache, "fake", {}, {"id": 1})), \
                     patch.object(api_solver, "chat_via_api", return_value=("ok", 14, 99)) as send, \
                     patch.object(api_solver, "persist_session_prompt_state"):
                    if entry == "client":
                        KingoGPTClient(session_key="mine", chat_room_id=14).chat("continue", system_prompt=rules)
                    else:
                        argv = ["kingogpt", "--session-key", "mine", "--chat-room-id", "14",
                                "--system-prompt", rules, "continue"]
                        with patch("sys.argv", argv), patch.object(api_solver, "configure_output"):
                            self.assertEqual(api_solver.main(), 0)
                    self.assertEqual(send.call_args.kwargs["chat_room_id"], 14)
                    self.assertEqual(send.call_args.kwargs["chat_thread_id"], expected)
                    self.assertEqual(rules in send.call_args.args[2], expected is None)

    def test_actual_client_session_completion_preserves_peer_auth_and_other_sessions(self):
        initial = {"access_token": "synthetic-old", "refresh_token": "old-refresh"}
        shared.write_token_cache(self.path, initial)
        def inference(*args, **kwargs):
            with cache_lock(self.path):
                shared.write_token_cache(self.path, {"access_token": "synthetic-new", "refresh_token": "new-refresh",
                    "session_prompt_state": {"peer": {"chatThreadId": 88}}, "peer_metadata": 42})
            return "answer", 14, 99
        client = KingoGPTClient(token_cache=self.path, session_key="mine")
        with patch.object(api_solver, "load_or_refresh_token", return_value=(initial, "synthetic-old", {}, {"id": 1})), \
             patch.object(api_solver, "chat_via_api", side_effect=inference):
            self.assertEqual(client.chat("test"), "answer")
        result = shared.load_token_cache(self.path)
        self.assertEqual(result["access_token"], "synthetic-new")
        self.assertEqual(result["refresh_token"], "new-refresh")
        self.assertEqual(result["peer_metadata"], 42)
        self.assertEqual(result["session_prompt_state"]["peer"]["chatThreadId"], 88)
        mine = api_solver.build_state_key("mine", api_solver.create_prompt_hash(""))
        self.assertEqual(result["session_prompt_state"][mine]["chatThreadId"], 99)

    def test_explicit_new_thread_replaces_saved_session_only_after_success(self):
        rules = "Preserve the project label."
        key = api_solver.build_state_key("mine", api_solver.create_prompt_hash(rules))
        for entry in ("cli", "client"):
            for outcome in ("completed", "missing ID", "failed"):
                cache = {"access_token": "fake", "session_prompt_state": {
                    key: {"chatRoomId": 14, "chatThreadId": 42},
                    "peer": {"chatThreadId": 23},
                }}
                shared.write_token_cache(self.path, cache)
                returned_id = 99 if outcome == "completed" else None
                error = BackendError("Turn failed.") if outcome == "failed" else None
                with self.subTest(entry=entry, outcome=outcome), \
                     patch.object(api_solver, "load_or_refresh_token", return_value=(cache, "fake", {}, {"id": 1})), \
                     patch.object(api_solver, "chat_via_api", return_value=("answer", 14, returned_id),
                                  side_effect=error) as send:
                    if entry == "client":
                        client = KingoGPTClient(token_cache=self.path, session_key="mine")
                        if outcome == "completed":
                            self.assertEqual(client.chat("start", system_prompt=rules, new_thread=True), "answer")
                        else:
                            with self.assertRaises(BackendError):
                                client.chat("start", system_prompt=rules, new_thread=True)
                    else:
                        argv = ["kingogpt", "--token-cache", self.path, "--session-key", "mine",
                                "--system-prompt", rules, "--new-thread", "start"]
                        with patch("sys.argv", argv), patch.object(api_solver, "configure_output"), patch("builtins.print"):
                            self.assertEqual(api_solver.main(), int(outcome != "completed"))
                    self.assertIsNone(send.call_args.kwargs["chat_thread_id"])
                    self.assertEqual(send.call_args.kwargs["chat_room_id"], 14)
                    self.assertEqual(send.call_args.args[2], f"SYSTEM:\n{rules}\n\nUSER:\nstart")
                    sessions = shared.load_token_cache(self.path)["session_prompt_state"]
                    self.assertEqual(sessions[key]["chatThreadId"], returned_id or 42)
                    self.assertEqual(sessions["peer"]["chatThreadId"], 23)


class AsyncCoordinationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def args(self, cache="cache.json", timeout=1):
        return argparse.Namespace(cache_file=str(self.root / cache), profile_dir=str(self.root / "profile"),
                                  timeout=timeout)

    async def test_same_cache_browser_refresh_is_shared(self):
        args = self.args()
        shared.write_token_cache(args.cache_file, {"access_token": jwt("old"), "session_prompt_state": {"keep": {}}})
        entered, release = asyncio.Event(), asyncio.Event()
        calls = 0
        async def capture(args):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return {"access_token": jwt("new")}
        with patch.object(token_capture, "_refresh_token_cache", side_effect=capture):
            first = asyncio.create_task(token_capture.refresh_token_cache(args))
            await entered.wait()
            second = asyncio.create_task(token_capture.refresh_token_cache(args))
            await asyncio.sleep(0.02)
            release.set()
            a, b = await asyncio.gather(first, second)
        self.assertEqual(calls, 1)
        self.assertEqual(a, b)
        self.assertIn("keep", b["session_prompt_state"])

    async def test_different_caches_share_browser_profile_ownership(self):
        active = peak = 0
        async def capture(args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.04)
                return {"access_token": jwt(args.cache_file)}
            finally:
                active -= 1
        with patch.object(token_capture, "_refresh_token_cache", side_effect=capture) as capture_mock:
            await asyncio.gather(*(token_capture.refresh_token_cache(self.args(cache)) for cache in ("one", "two")))
        self.assertEqual(capture_mock.await_count, 2)
        self.assertEqual(peak, 1)

    async def test_waiter_cancellation_keeps_event_loop_live_and_releases_descriptor(self):
        args = self.args()
        with cache_lock(args.cache_file):
            waiter = asyncio.create_task(token_capture.refresh_token_cache(args))
            await asyncio.sleep(0.02)
            self.assertFalse(waiter.done())
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter
        with cache_lock(args.cache_file, timeout=0.1):
            pass

    async def test_profile_wait_counts_toward_capture_deadline_and_releases_cache(self):
        args = self.args(timeout=0.02)
        with profile_lock(args.profile_dir, 1), \
             patch.object(token_capture, "_refresh_token_cache") as capture, \
             self.assertRaisesRegex(TokenCaptureError, "timeout|Timed out"):
            await token_capture.refresh_token_cache(args)
        capture.assert_not_called()
        with cache_lock(args.cache_file, timeout=0.1):
            pass

    async def test_guard_allows_solver_fallback_without_recursive_lock(self):
        args = argparse.Namespace(no_auto_refresh_token=False, token_cache=str(self.root / "cache"),
            token_config=str(self.root / "config"), profile_dir=str(self.root / "profile"), token_refresh_timeout=1)
        shared.write_token_cache(args.token_cache, {"session_prompt_state": {"keep": {}}})
        with patch.object(token_capture, "_refresh_token_cache", return_value={"access_token": jwt("new")}):
            result = await asyncio.wait_for(asyncio.to_thread(api_solver.refresh_token_cache, args), timeout=2)
        self.assertIn("keep", result["session_prompt_state"])
        self.assertEqual(shared.load_token_cache(args.token_cache), result)

    async def test_invalid_or_released_guard_is_rejected(self):
        args = self.args()
        for guard in (object(), cache_lock(args.cache_file)):
            args._refresh_guard = guard
            with self.assertRaisesRegex(TokenCaptureError, "Invalid.*guard"):
                await token_capture.refresh_token_cache(args)
