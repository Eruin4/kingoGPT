"""One-use native Chat continuations for verified caller tool histories."""

import asyncio
from dataclasses import dataclass
import hashlib
import json
import logging
import re
import secrets
import time

from kingogpt.limits import QUERY_TEXT_LIMIT, utf16_length
from kingogpt.tool_protocol import decision_prompt, history_transcript, unique_json_object


_IDLE_SECONDS = 300
_MAX_THREADS = 16
# Each new native thread resends the full caller prompt (about 40K UTF-16 units for
# Hermes), so keep one thread for an ordinary agent task. The units check below still
# retires a thread before its accumulated text reaches the native query limit.
_MAX_TURNS = 16
# Each native query is limited to QUERY_TEXT_LIMIT, but one native thread holds far more.
# Measured 2026-12-04: a thread recalled exact codes from its first message after 705K
# UTF-16 units across ten 70K messages. Keep a margin below that observation.
_THREAD_TEXT_LIMIT = 600_000
_LOG = logging.getLogger('uvicorn.error.kingogpt.thread_reuse')


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).digest()


def _message_identity(message):
    # A null refusal is how OpenAI clients echo back an assistant message without one.
    identity = {key: message[key] for key in ('role', 'content', 'name', 'refusal', 'tool_call_id')
                if key in message and not (key == 'refusal' and message[key] is None)}
    if message.get('tool_calls'):
        if identity.get('content') in (None, ''):
            identity['content'] = None
        identity['tool_calls'] = []
        for call in message['tool_calls']:
            function = dict(call['function'])
            function['arguments'] = json.loads(function['arguments'], object_pairs_hook=unique_json_object)
            identity['tool_calls'].append({**call, 'function': function})
    return identity


def _shape(raw):
    # Structure only, for diagnosing format drift: letters and digits are masked.
    head = re.sub(r'\w', 'a', raw[:40])
    return head + ('...' if len(raw) > 40 else '')


def eligible(prepared):
    messages = prepared['answer_sources']
    return (bool(prepared['tools']) and all(tool['type'] == 'function' for tool in prepared['tools'])
            and not prepared['images'] and not prepared['output_format'] and not prepared['legacy_functions']
            and all(message.get('content') is None or isinstance(message.get('content'), str) for message in messages)
            and all(call['type'] == 'function' for message in messages for call in message.get('tool_calls') or ()))


def _delta(messages, boundary, tools):
    suffix = messages[boundary:]
    if not suffix:
        return None
    role = suffix[0]['role']
    if role not in ('tool', 'user') or any(message['role'] != role for message in suffix):
        return None
    if role == 'tool':
        # Send only the accepted call and its results. The native thread already holds the
        # earlier rounds: measured 2026-12-04, it recalled and aggregated a table from its
        # first message after ~420K more units. A model that lost context answers
        # {"context_missing":true}, which falls back to the full request.
        recent = messages[boundary - 1:]
    else:
        recent = suffix
    catalog = {f'op_{index}': tool['function']['name'] for index, tool in enumerate(tools, 1)}
    return (
        'Continue the same application conversation using the previous instructions and operation schemas. '
        'Use the current caller messages below. Accepted calls are included to link their actual results. '
        'Never repeat a completed call just because it appears here. Do not guess missing context. '
        'If essential earlier instructions or task facts are unavailable, return {"context_missing":true}.\n'
        'Current operation IDs: ' + json.dumps(catalog, ensure_ascii=False, separators=(',', ':')) + '\n'
        + history_transcript(recent)
        + '\nReturn one decision in the established JSON format, with the same thread_receipt from the first request.'
    )


@dataclass
class _Thread:
    wire: object
    contract: bytes
    receipt: str
    units: int = 0
    turns: int = 0
    expires: float = 0.0


class ThreadReuse:
    def __init__(self):
        self._entries = {}

    async def run_expiry(self):
        while True:
            await asyncio.sleep(30)
            now = time.monotonic()
            expired = [key for key, entry in self._entries.items() if entry.expires <= now]
            await self._close([self._entries.pop(key) for key in expired])

    async def close(self):
        entries = list(self._entries.values())
        self._entries.clear()
        await self._close(entries)

    @staticmethod
    async def _close(entries):
        if entries:
            closing = asyncio.gather(*(entry.wire.close() for entry in entries), return_exceptions=True)
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                await closing
                raise

    def _remember(self, key, entry):
        entry.expires = time.monotonic() + _IDLE_SECONDS
        displaced = self._entries.pop(key, None)
        self._entries[key] = entry
        if len(self._entries) > _MAX_THREADS:
            return self._entries.pop(next(iter(self._entries)))
        return displaced

    async def complete(self, provider, semaphore, prepared, validate, owner, affinity):
        messages = prepared['answer_sources']
        tools = prepared['tools']
        entry = None
        keep = False
        reused = False
        try:
            contract = _digest([prepared['model'], tools, prepared['tool_choice'],
                                prepared['parallel_tool_calls'], prepared['reasoning_effort']])
            prefix = [_message_identity(message) for message in messages]
            boundary = next((i + 1 for i in range(len(messages) - 1, -1, -1)
                             if messages[i]['role'] == 'assistant'), 0)
            if boundary:
                entry = self._entries.pop((owner, affinity, _digest(prefix[:boundary])), None)
            if entry is not None:
                prompt = _delta(messages, boundary, tools) if entry.contract == contract else None
                if (prompt is None or entry.expires <= time.monotonic()
                        or utf16_length(prompt) > QUERY_TEXT_LIMIT
                        or entry.units + utf16_length(prompt) > _THREAD_TEXT_LIMIT):
                    await self._close([entry])
                    entry = None
                else:
                    reused = True

            if entry is None:
                receipt = secrets.token_hex(8)
                prompt = decision_prompt(messages, tools, prepared['tool_choice'], prepared['parallel_tool_calls'],
                                         answer_sources=prepared['reference_sources'])
                prompt += ('\nFor every decision on this application thread include the extra JSON field '
                           f'"thread_receipt":"{receipt}". Preserve this receipt for later continuations.')
                if utf16_length(prompt) > QUERY_TEXT_LIMIT:
                    return None
                wire = await provider.open_retained_chat(prepared['reasoning_effort'])
                entry = _Thread(wire, contract, receipt)

            async with semaphore:
                raw = await entry.wire.send(prompt)
            try:
                message = validate(raw, prepared, entry.receipt)
            except Exception as exc:
                _LOG.info('Native thread reply rejected: %s %s; shape=%r', type(exc).__name__,
                          str(exc)[:80], _shape(raw))
                raise
            if message is None:
                _LOG.info('Native thread context receipt was missing or incorrect; using full request.')
                return None
            entry.units += utf16_length(prompt) + utf16_length(raw)
            entry.turns += 1
            # Without an affinity key, a generated tool-call ID establishes
            # lineage before we retain a reply for another request.
            if ((affinity or reused or message.get('tool_calls')) and entry.turns < _MAX_TURNS
                    and entry.units < _THREAD_TEXT_LIMIT):
                key = (owner, affinity, _digest([*prefix, _message_identity(message)]))
                displaced = self._remember(key, entry)
                keep = True
                if displaced is not None:
                    await self._close([displaced])
            _LOG.info('Native thread %s sent_utf16=%s', 'continued' if reused else 'started', utf16_length(prompt))
            return raw, message
        except Exception as exc:
            _LOG.info('Native thread request fell back to full history: %s', type(exc).__name__)
            return None
        finally:
            if entry is not None and not keep:
                await self._close([entry])
