"""Gateway-owned encrypted checkpoints; no caller tool or command execution."""
from copy import deepcopy
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import uuid

from cryptography.fernet import Fernet, InvalidToken

from kingogpt.media import ATTACHMENT_TYPES, response_attachment_parts


MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024
MAX_SUMMARY_CHARACTERS = 12000
CONTROL_ROLES = frozenset({'system', 'developer', 'user'})
CALL_KINDS = frozenset({'function_call', 'custom_tool_call', 'tool_search_call'})
RESULT_KINDS = frozenset({'function_call_output', 'custom_tool_call_output', 'tool_search_output'})
TEXT_RESULT_KINDS = frozenset({'function_call_output', 'custom_tool_call_output'})
TOKEN_PREFIX = 'kgc1.'
COMPACTED_RESULT_TEXT = '[Caller result received. See the conversation checkpoint for the compacted text of this result.]'


class CompactionError(ValueError):
    def __init__(self, message='Invalid compaction checkpoint.', *, param='input', status=400, code='invalid_compaction'):
        super().__init__(message)
        self.param, self.status, self.code = param, status, code


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _digest(value):
    try:
        return hashlib.sha256(_json(value)).hexdigest()
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise CompactionError('Compaction input must contain valid JSON and Unicode.') from None


def _same(left, right):
    try:
        return hmac.compare_digest(left.encode('utf-8'), right.encode('utf-8'))
    except (AttributeError, UnicodeError):
        return False


def _public_projection(items):
    """Ignore only known nullable SDK metadata, never recursively strip data."""
    projected = deepcopy(items)
    for item in projected:
        if item.get('type') != 'message':
            continue
        if 'phase' in item and item['phase'] is None:
            item.pop('phase')
        content = item.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get('type')
            nullable = ('annotations', 'logprobs')
            if kind in {'input_image', 'image_url', 'input_file', 'file'}:
                nullable += ('text',)
            elif kind not in {'text', 'input_text', 'output_text'}:
                continue
            for key in nullable:
                if key in part and part[key] is None:
                    part.pop(key)
    return projected


class CompactionCodec:
    """Lazy stable key publication; payloads live only in the returned token."""
    def __init__(self, key_path=None):
        self.key_path = Path(key_path) if key_path is not None else None
        self._cipher = None
        self._lock = threading.Lock()

    def _fernet(self, *, create):
        with self._lock:
            if self._cipher is not None:
                return self._cipher
            if self.key_path is None:
                if not create:
                    raise CompactionError()
                self._cipher = Fernet(Fernet.generate_key())
                return self._cipher
            try:
                if not self.key_path.exists():
                    if not create:
                        raise CompactionError()
                    self.key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    fd, name = tempfile.mkstemp(prefix='.compaction-key-', dir=self.key_path.parent)
                    try:
                        with os.fdopen(fd, 'wb') as out:
                            out.write(Fernet.generate_key())
                            out.flush()
                            os.fsync(out.fileno())
                        try:
                            # Publish a fully written key once, across workers.
                            os.link(name, self.key_path)
                            if os.name == 'posix':
                                directory = os.open(self.key_path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
                                try:
                                    os.fsync(directory)
                                finally:
                                    os.close(directory)
                        except FileExistsError:
                            pass
                    finally:
                        os.unlink(name)
                descriptor = os.open(self.key_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                with os.fdopen(descriptor, 'rb') as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                        raise ValueError('Key permissions')
                    key = source.read(129)
                self._cipher = Fernet(key)
            except CompactionError:
                raise
            except (OSError, ValueError):
                raise CompactionError('Compaction key storage is unavailable.', param=None,
                                      status=503, code='compaction_unavailable') from None
            return self._cipher

    def encode(self, payload):
        try:
            encoded = _json(payload)
        except (ValueError, TypeError, UnicodeError):
            raise CompactionError('Compaction state is not valid JSON.', status=502, code='invalid_compaction_state') from None
        if len(encoded) > MAX_CHECKPOINT_BYTES:
            raise CompactionError('Compaction state exceeds its size limit.', status=413, code='compaction_too_large')
        token = TOKEN_PREFIX + self._fernet(create=True).encrypt(encoded).decode('ascii')
        if len(token) > MAX_CHECKPOINT_BYTES:
            raise CompactionError('Compaction state exceeds its size limit.', status=413, code='compaction_too_large')
        return token

    def decode(self, token, *, owner, model):
        if not isinstance(token, str) or not token.startswith(TOKEN_PREFIX) or len(token) > MAX_CHECKPOINT_BYTES:
            raise CompactionError()
        try:
            raw = self._fernet(create=False).decrypt(token[len(TOKEN_PREFIX):].encode('ascii'))
            payload = json.loads(raw)
        except CompactionError:
            raise
        except (InvalidToken, ValueError, UnicodeError, RecursionError):
            raise CompactionError() from None
        if (not isinstance(payload, dict) or payload.get('version') != 1
                or not isinstance(payload.get('owner'), str)
                or not _same(payload['owner'], owner)
                or payload.get('model') != model):
            raise CompactionError()
        return payload


class CompactionContext:
    """One request's owner/model binding and decoded checkpoint cache."""
    def __init__(self, codec, owner, model, *, conversation_id=None):
        self.codec, self.owner, self.model = codec, owner, model
        self.conversation_id = conversation_id
        self._decoded = {}
        self._conversation_media = {}

    def set_conversation_items(self, items):
        """Index media from the authorized, immutable Conversation item snapshots."""
        self._conversation_media = {item['id']: parts for item in items
                                    if (parts := response_attachment_parts(item))}

    def separate_conversation_media(self, entries):
        if self.conversation_id is None or not self._conversation_media:
            return entries, {}
        entries = list(entries)
        references = {}
        for index, entry in enumerate(entries):
            originals = self._conversation_media.get(entry.get('id'))
            if not originals or originals != response_attachment_parts(entry):
                continue
            field = 'output' if entry['type'] in TEXT_RESULT_KINDS else 'content'
            parts = list(entry[field])
            positions = []
            for part_index, part in enumerate(parts):
                if part['type'] in ATTACHMENT_TYPES:
                    positions.append(part_index)
                    parts[part_index] = None
            entries[index] = {**entry, field: parts}
            references[str(index)] = positions
        return entries, references

    def _restore_conversation_media(self, entry, positions):
        originals = self._conversation_media.get(entry.get('id'))
        field = 'output' if entry.get('type') in TEXT_RESULT_KINDS else 'content'
        parts = entry.get(field)
        if (not originals or not isinstance(parts, list) or not isinstance(positions, list)
                or len(originals) != len(positions)):
            raise CompactionError('Conversation attachment snapshots are unavailable.')
        for index, original in zip(positions, originals, strict=True):
            if type(index) is not int or not 0 <= index < len(parts) or parts[index] is not None:
                raise CompactionError()
            parts[index] = deepcopy(original)

    def state(self, item):
        if (set(item) - {'type', 'id', 'encrypted_content', 'created_by'}
                or item.get('created_by') is not None or item.get('type') != 'compaction'):
            raise CompactionError()
        token = item.get('encrypted_content')
        if not isinstance(token, str):
            raise CompactionError()
        if token not in self._decoded:
            payload = self.codec.decode(token, owner=self.owner, model=self.model)
            if (not isinstance(payload.get('id'), str) or not payload['id'].startswith('cmp_')
                    or payload.get('conversation_id') != self.conversation_id
                    or ('conversation_media' in payload and (self.conversation_id is None
                        or not isinstance(payload['conversation_media'], dict)))
                    or not isinstance(payload.get('public_digest'), str)
                    or ('public_projection_digest' in payload and (
                        not isinstance(payload['public_projection_digest'], str)
                        or len(payload['public_projection_digest']) != 64
                        or any(c not in '0123456789abcdef' for c in payload['public_projection_digest'])))
                    or not isinstance(payload.get('context'), list)
                    or any(not isinstance(entry, dict) for entry in payload['context'])
                    or not isinstance(payload.get('seen'), dict)
                    or not isinstance(payload.get('pending'), dict)
                    or any(not isinstance(k, str) or v not in CALL_KINDS for k,v in payload['seen'].items())
                    or any(payload['seen'].get(k) != v for k,v in payload['pending'].items())):
                raise CompactionError()
            self._decoded[token] = payload
        state = self._decoded[token]
        if item.get('id') not in (None, state['id']):
            raise CompactionError()
        return state

    def normalize(self, item):
        state = self.state(item)
        return {'type': 'compaction', 'id': state['id'], 'encrypted_content': item['encrypted_content']}

    def rebind_stored_window(self, items, source_model):
        """Reissue checkpoints from an authorized stored response for this alias."""
        source = CompactionContext(self.codec, self.owner, source_model)
        return [
            {**item, 'encrypted_content': self.codec.encode({**source.state(item), 'model': self.model})}
            if item['type'] == 'compaction' else item
            for item in items
        ]

    def expand(self, items):
        positions = [i for i,item in enumerate(items) if item.get('type') == 'compaction']
        if not positions:
            return items
        if len(positions) != 1:
            raise CompactionError('Use one canonical compacted window per request.')
        position = positions[0]
        state = self.state(items[position])
        prefix = items[:position]
        if not _same(_digest(prefix), state['public_digest']):
            try:
                projected = _public_projection(prefix)
            except RecursionError:
                raise CompactionError('Compaction input exceeds the supported nesting depth.') from None
            expected = state.get('public_projection_digest', state['public_digest'])
            if not _same(_digest(projected), expected):
                raise CompactionError('Use the complete compacted window as returned, then append new input.')
            prefix = projected
        expanded = []
        media = state.get('conversation_media', {})
        for index, entry in enumerate(state['context']):
            if 'public_index' in entry:
                try:
                    number = entry['public_index']
                    if set(entry) != {'public_index'} or type(number) is not int or number < 0:
                        raise ValueError()
                    expanded.append(deepcopy(prefix[number]))
                except (KeyError, IndexError, TypeError, ValueError):
                    raise CompactionError() from None
            else:
                copied = deepcopy(entry)
                if str(index) in media:
                    self._restore_conversation_media(copied, media[str(index)])
                if state.get('replaces_prefix') and not state.get('tracks_result_provenance') and _legacy_result_marker(copied):
                    copied['_compacted_result'] = True
                expanded.append(copied)
        return [*expanded, *items[position+1:]]


def protocol_state(items, context):
    """Remember consumed identities as well as actual pending operation kinds."""
    seen, pending = {}, {}
    for item in items:
        kind = item.get('type')
        if kind == 'compaction':
            state = context.state(item)
            if seen:
                raise CompactionError('Use one canonical compacted window per request.')
            seen.update(state['seen'])
            pending.update(state['pending'])
        elif kind in CALL_KINDS and item.get('call_id') is not None:
            identity = item['call_id']
            if identity in seen:
                raise CompactionError('Function call IDs must be unique in the conversation.', param='input')
            seen[identity] = pending[identity] = kind
        elif kind in RESULT_KINDS and item.get('call_id') is not None:
            identity = item['call_id']
            expected = 'tool_search_call' if kind == 'tool_search_output' else kind.removesuffix('_output')
            if pending.get(identity) != expected:
                raise CompactionError('Function output must reference an earlier unresolved function call.', param='input')
            pending.pop(identity)
    return seen, pending


def _retain_item(item, call_ids, *, inline, automatic, keep_compacted):
    kind = item['type']
    return (kind == 'message' and item.get('role') in CONTROL_ROLES
            or kind in CALL_KINDS and item.get('call_id') in call_ids
            or kind == 'message' and item.get('role') == 'assistant'
               and any(p.get('type') == 'refusal' for p in item.get('content', []) if isinstance(p, dict))
            or kind in ('tool_search_call', 'tool_search_output')
            or kind == 'additional_tools' and (automatic or not inline)
            or kind == 'configuration_update' and automatic
            or automatic and kind in RESULT_KINDS and _retain_result(item, keep_compacted))


def _stored_result_reference(item):
    origin = item.get('_result_source_response')
    if item['type'] in TEXT_RESULT_KINDS and item.get('_compacted_result') and origin:
        return origin, item['id'], item['call_id'], item['type']
    return None


def stored_result_references(items):
    return [reference for item in items if (reference := _stored_result_reference(item)) is not None]


def _retain_result(item, keep_compacted):
    return bool(response_attachment_parts(item) or _stored_result_reference(item)
                or keep_compacted and item.get('_compacted_result'))


def _retained_call_ids(pending, prefix, tail, keep_compacted):
    recent_results = {item['call_id'] for item in tail if item['type'] in RESULT_KINDS and item.get('call_id')}
    kept_results = {item['call_id'] for item in prefix if item['type'] in RESULT_KINDS and _retain_result(item, keep_compacted)}
    return pending.keys() | recent_results | kept_results


def _legacy_result_marker(item):
    if item.get('type') not in TEXT_RESULT_KINDS:
        return False
    output = item.get('output')
    return output == COMPACTED_RESULT_TEXT or (isinstance(output, list) and
        {'type': 'input_text', 'text': COMPACTED_RESULT_TEXT} in output)


def _compact_result_text(item):
    if item['type'] not in TEXT_RESULT_KINDS or item.get('_compacted_result'):
        return item
    content = item.get('output', '')
    if isinstance(content, str):
        if len(content) <= len(COMPACTED_RESULT_TEXT):
            return item
        return {**item, 'output': COMPACTED_RESULT_TEXT, '_compacted_result': True}
    text_types = ('text', 'input_text', 'output_text')
    text_size = sum(len(part['text']) for part in content if part['type'] in text_types)
    if text_size <= len(COMPACTED_RESULT_TEXT):
        return item
    parts = []
    marker = {'type': 'input_text', 'text': COMPACTED_RESULT_TEXT}
    for part in content:
        if part['type'] not in text_types:
            parts.append(part)
        elif marker is not None:
            parts.append(marker)
            marker = None
    return {**item, 'output': parts, '_compacted_result': True}


def automatic_compaction_preview(effective_items, public_items, context, *, summarize_recent=False,
                                 summarize_user_history=False):
    """Return the layout without the new summary, before any provider call."""
    boundary = next((index for index in range(len(effective_items) - 1, -1, -1)
                     if effective_items[index].get('role') == 'user'), 0)
    _, pending = protocol_state(public_items, context)
    _, retained = _compaction_layout(effective_items, '', pending, inline=True, retain_after=boundary,
                                     summarize_recent=summarize_recent, keep_compacted=context.conversation_id is not None,
                                     summarize_user_history=summarize_user_history)
    return boundary, retained


def _compaction_layout(effective_items, summary, pending, *, inline, retain_after, summarize_recent, keep_compacted,
                       summarize_user_history):
    automatic = retain_after is not None
    prefix = effective_items[:retain_after]
    tail = effective_items[retain_after:] if automatic else []
    call_ids = _retained_call_ids(pending, prefix, tail, keep_compacted) if automatic else pending
    public, retained = [], []
    for item in prefix:
        if summarize_user_history and item['type'] == 'message' and item.get('role') == 'user':
            attachments = response_attachment_parts(item)
            if attachments:
                retained.append(deepcopy({**item, 'content': attachments}))
            continue
        if not _retain_item(item, call_ids, inline=inline, automatic=automatic, keep_compacted=keep_compacted):
            continue
        if not inline and item['type'] == 'message' and item.get('role') in CONTROL_ROLES:
            retained.append({'public_index': len(public)})
            public.append(deepcopy(item))
        else:
            if automatic and item['type'] in TEXT_RESULT_KINDS and response_attachment_parts(item):
                item = _compact_result_text(item)
            retained.append(deepcopy(item))
    if summarize_recent:
        retained.extend(_compact_result_text(item) for item in tail)
    if summary:
        retained.append({'type': 'message', 'role': 'assistant', 'status': 'completed',
                         'id': 'msg_'+uuid.uuid4().hex,
                         'content': [{'type': 'output_text', 'text':
                             '[Compacted conversation checkpoint: background reference]\n' + summary}]})
    if not summarize_recent:
        retained.extend(tail)
    return public, retained


def compact_window(effective_items, public_items, summary, context, *, inline=False, retain_after=None,
                   summarize_recent=False, source_response_id=None, summarize_user_history=False):
    if not isinstance(summary, str) or not summary.strip() or len(summary) > MAX_SUMMARY_CHARACTERS:
        raise CompactionError('The native compaction summary is invalid.', param=None, status=502,
                              code='invalid_compaction_state')
    seen, pending = protocol_state(public_items, context)
    public, retained = _compaction_layout(effective_items, summary, pending, inline=inline, retain_after=retain_after,
                                          summarize_recent=summarize_recent, keep_compacted=context.conversation_id is not None,
                                          summarize_user_history=summarize_user_history)
    if source_response_id is not None:
        originals = {(item['type'], item['call_id'], item['id']) for item in public_items
                     if item['type'] in TEXT_RESULT_KINDS and not item.get('_compacted_result')}
        retained = [
            {**item, '_result_source_response': source_response_id}
            if item.get('type') in TEXT_RESULT_KINDS and '_result_source_response' not in item
            and (item['type'], item['call_id'], item['id']) in originals else item
            for item in retained
        ]
    retained, media = context.separate_conversation_media(retained)
    identity = 'cmp_' + uuid.uuid4().hex
    payload = {'version': 1, 'id': identity, 'owner': context.owner, 'model': context.model,
               'public_digest': _digest(public), 'public_projection_digest': _digest(_public_projection(public)),
               'context': retained, 'seen': seen, 'pending': pending}
    if retain_after is not None:
        payload['replaces_prefix'] = True
        payload['tracks_result_provenance'] = True
    if summarize_user_history:
        payload['summarizes_user_history'] = True
    if context.conversation_id is not None:
        payload['conversation_id'] = context.conversation_id
        if media:
            payload['conversation_media'] = media
    token = context.codec.encode(payload)
    return [*public, {'type': 'compaction', 'id': identity, 'encrypted_content': token}]
