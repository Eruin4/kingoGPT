"""Cancellable upstream HTTP streaming for the gateway."""

import httpx

from kingogpt import api_solver
from kingogpt.exceptions import AuthenticationError, BackendError
from kingogpt.sse import aiter_events, decode_event, document


async def chat_via_api(token, user, prompt, args, *, instruction=None,
                       chat_room_id=None, on_chunk=None):
    payload = api_solver.build_payload(
        user, prompt, args, instruction=instruction,
        chat_room_id=chat_room_id, chat_thread_id=None,
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    }
    timeout = httpx.Timeout(args.request_timeout, connect=10)
    chunks, total_chars, completed = [], 0, False
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", api_solver.QUERY_URL, headers=headers, json=payload) as response:
            if response.status_code in (401, 403):
                raise AuthenticationError(f"API request failed: HTTP {response.status_code}")
            response.raise_for_status()
            if "text/event-stream" not in response.headers.get("Content-Type", "").lower():
                raise BackendError("Expected text/event-stream from KingoGPT.")
            response.encoding = "utf-8"
            async for event_type, raw in aiter_events(response.aiter_lines()):
                if raw.strip() == "[DONE]":
                    completed = True
                    break
                event = decode_event(event_type, raw)
                doc = document(event)
                if doc.get("event") == "check":
                    continue
                chunk = api_solver.extract_stream_text(event)
                if chunk:
                    total_chars += len(chunk)
                    if total_chars > 4_000_000:
                        raise BackendError("Upstream response exceeds the size limit.")
                    chunks.append(chunk)
                    if on_chunk is not None:
                        await on_chunk(chunk)
                if doc.get("is_sse_finished") is True:
                    if doc.get("finish_reason") in ("length", "content_filter"):
                        raise BackendError("Upstream stopped before a complete answer: " + doc["finish_reason"])
                    completed = True
                    break
    if not completed:
        raise BackendError("Upstream stream ended before its completion event; partial answer discarded.")
    if not chunks:
        raise BackendError("Upstream completed without a text answer.")
    return "".join(chunks)
