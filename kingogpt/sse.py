"""KingoGPT SSE framing and event validation (web build deznAsajYjJTwd-t8jhRP)."""
import json

from kingogpt.exceptions import AuthenticationError, BackendError


class EventDecoder:
    """Incremental framing shared by synchronous and asynchronous transports."""

    def __init__(self, max_event_chars=2_000_000):
        self.fields, self.size, self.event_type = [], 0, ""
        self.max_event_chars = max_event_chars

    def feed(self, line):
        if isinstance(line, bytes):
            line = line.decode("utf-8-sig")
        line = line.removesuffix("\r")
        if not line:
            event = (self.event_type, "\n".join(self.fields)) if self.fields else None
            self.fields, self.size, self.event_type = [], 0, ""
            return event
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            self.event_type = value
        elif field == "data":
            self.fields.append(value)
            self.size += len(value) + 1
            if self.size > self.max_event_chars:
                raise BackendError("Upstream SSE event exceeds the size limit.")


def iter_events(lines, *, max_event_chars=2_000_000):
    """Decode UTF-8 SSE data fields, including multiline data and heartbeats."""
    decoder = EventDecoder(max_event_chars)
    for line in lines:
        event = decoder.feed(line)
        if event is not None:
            yield event
    event = decoder.feed("")
    if event is not None:
        yield event


async def aiter_events(lines, *, max_event_chars=2_000_000):
    decoder = EventDecoder(max_event_chars)
    async for line in lines:
        event = decoder.feed(line)
        if event is not None:
            yield event
    event = decoder.feed("")
    if event is not None:
        yield event


def document(event):
    data = event.get("data")
    documents = data.get("documents") if isinstance(data, dict) else None
    return documents[0] if isinstance(documents, list) and documents and isinstance(documents[0], dict) else {}


def decode_event(event_type, raw):
    try:
        event = json.loads(raw)
    except ValueError as exc:
        raise BackendError("Upstream sent invalid JSON in an SSE event.") from exc
    if not isinstance(event, dict):
        raise BackendError("Upstream SSE event must be a JSON object.")
    code = event.get("code")
    if str(code) == "00001":
        raise AuthenticationError("Upstream SSE reported an expired session (00001).")
    if event_type == "error" or event.get("error") or (code is not None and str(code) != "200"):
        # Do not expose arbitrary upstream response bodies containing account data.
        raise BackendError("Upstream reported a failed SSE event.")
    return event
