"""Background HTTP inference lifecycle; never executes application functions."""
from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
import json
import logging
import time
import uuid

from kingogpt.response_store import ResponseNotFound, ResponseStoreError
from kingogpt.conversations import ConversationError, ConversationStore
from kingogpt.stream_obfuscation import response_event_json

ACTIVE = ('queued', 'in_progress')
TEMPORARY_SECONDS = 600
LEASE_SECONDS = 60


class BackgroundQueueFull(RuntimeError):
    pass


class BackgroundBufferFull(RuntimeError):
    pass


class NotBackground(ValueError):
    pass


class NotStreamed(ValueError):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _snapshot(db, payload):
    """Build partial output from bounded events without rewriting it per token."""
    if payload['status'] == 'completed':
        return payload
    output, buffers = [], {}
    for (raw,) in db.execute('SELECT event FROM response_events WHERE response_id=? ORDER BY sequence', (payload['id'],)):
        event = json.loads(raw)
        kind, index = event['type'], event.get('output_index')
        if not isinstance(index, int) or not 0 <= index <= len(output):
            continue
        if kind == 'response.output_item.added' and index == len(output):
            output.append(event['item'])
            continue
        if index >= len(output):
            continue
        item = output[index]
        part_index = event.get('content_index')
        if kind == 'response.output_item.done':
            output[index] = event['item']
            buffers = {key: value for key, value in buffers.items() if key[0] != index}
        elif kind == 'response.function_call_arguments.delta':
            buffers.setdefault((index, 'arguments'), []).append(event['delta'])
        elif kind == 'response.function_call_arguments.done':
            item['arguments'] = event['arguments']
            buffers.pop((index, 'arguments'), None)
        elif kind == 'response.custom_tool_call_input.delta':
            buffers.setdefault((index, 'input'), []).append(event['delta'])
        elif kind == 'response.custom_tool_call_input.done':
            item['input'] = event['input']
            buffers.pop((index, 'input'), None)
        elif isinstance(part_index, int) and 0 <= part_index <= len(item.get('content', [])):
            if kind == 'response.content_part.added' and part_index == len(item['content']):
                item['content'].append(event['part'])
            elif part_index < len(item.get('content', [])):
                if kind == 'response.output_text.delta':
                    buffers.setdefault((index, part_index), []).append(event['delta'])
                elif kind == 'response.content_part.done':
                    item['content'][part_index] = event['part']
                    buffers.pop((index, part_index), None)
    for (index, field), chunks in buffers.items():
        if field in ('arguments','input'):
            output[index][field] = ''.join(chunks)
        else:
            output[index]['content'][field]['text'] = ''.join(chunks)
    if payload['status'] not in ACTIVE:
        for item in output:
            if item.get('status') == 'in_progress':
                item['status'] = 'incomplete'
    return {**payload, 'output': output}


class BackgroundStore:
    def __init__(self, store, *, max_jobs=32, max_event_bytes=8_000_000):
        self.store = store
        self.max_jobs = max_jobs
        self.max_event_bytes = max_event_bytes

    def _read(self, db, owner, response_id, *, include_inputs=False):
        fields = 'payload,input_items' if include_inputs else "payload,'[]'"
        row = db.execute('SELECT '+fields+' FROM responses WHERE id=? AND owner=?', (response_id, owner)).fetchone()
        if row is None:
            raise ResponseNotFound()
        payload = json.loads(row[0])
        if payload.get('background') is not True:
            raise NotBackground()
        return payload, json.loads(row[1])

    def _event(self, db, response_id, event, *, terminal=False):
        row = db.execute('SELECT next_sequence,event_bytes FROM response_background WHERE response_id=?', (response_id,)).fetchone()
        if row is None:
            raise ResponseNotFound()
        encoded = response_event_json({**event, 'sequence_number': row[0]})
        size = len(encoded.encode('utf-8'))
        if not terminal and row[1] + size > self.max_event_bytes:
            raise BackgroundBufferFull()
        db.execute('INSERT INTO response_events VALUES(?,?,?)', (response_id, row[0], encoded))
        db.execute('UPDATE response_background SET next_sequence=next_sequence+1,event_bytes=event_bytes+? WHERE response_id=?', (size, response_id))

    def create(self, owner, payload, input_items, instance, *, streamed, conversation_context=None):
        def create(db):
            count = db.execute("SELECT COUNT(*) FROM responses r JOIN response_background b ON b.response_id=r.id WHERE json_extract(r.payload,'$.status') IN ('queued','in_progress')").fetchone()[0]
            if count >= self.max_jobs:
                raise BackgroundQueueFull()
            ttl = self.store.ttl_seconds if payload['store'] else TEMPORARY_SECONDS
            db.execute('INSERT INTO responses VALUES(?,?,?,?,?)',
                       (payload['id'], owner, time.time() + ttl, _json(payload), _json(input_items)))
            db.execute('INSERT INTO response_background(response_id,instance,lease_until,streamed) VALUES(?,?,?,?)',
                       (payload['id'], instance, time.time() + LEASE_SECONDS, int(streamed)))
            ConversationStore.bind_background(db,owner,payload['id'],conversation_context)
            self._event(db, payload['id'], {'type': 'response.created', 'response': payload})
        self.store._run(create)

    def get(self, owner, response_id, *, include_inputs=True):
        def read(db):
            payload, inputs = self._read(db, owner, response_id, include_inputs=include_inputs)
            return {'response': _snapshot(db, payload), 'input_items': inputs}
        return self.store._run(read)

    def set_inputs(self, owner, response_id, items):
        def update(db):
            payload, _ = self._read(db, owner, response_id)
            if payload['status'] not in ACTIVE:
                return False
            db.execute('UPDATE responses SET input_items=? WHERE id=? AND owner=?', (_json(items), response_id, owner))
            return True
        return self.store._run(update)

    def progress(self, owner, response_id):
        def update(db):
            payload, _ = self._read(db, owner, response_id)
            if payload['status'] != 'queued':
                return False
            payload['status'] = 'in_progress'
            self._event(db, response_id, {'type': 'response.in_progress', 'response': payload})
            db.execute('UPDATE responses SET payload=? WHERE id=?', (_json(payload), response_id))
            return True
        return self.store._run(update)

    def append(self, owner, response_id, event):
        def append(db):
            row = db.execute("SELECT json_extract(payload,'$.status'),json_extract(payload,'$.background') FROM responses WHERE id=? AND owner=?",
                             (response_id, owner)).fetchone()
            if row is None:
                raise ResponseNotFound()
            if row[1] != 1:
                raise NotBackground()
            if row[0] not in ACTIVE:
                return False
            self._event(db, response_id, event)
            return True
        return self.store._run(append)

    def _finish(self, db, owner, response_id, status, *, completed=None, message=None):
        payload, _ = self._read(db, owner, response_id)
        if payload['status'] not in ACTIVE:
            return payload
        payload = completed if completed is not None else _snapshot(db, {**payload, 'status': status})
        if status in ('completed','incomplete'):
            try:
                ConversationStore.complete_background(db,owner,response_id,payload)
            except ConversationError as exc:
                status, message = 'failed', str(exc)
        ConversationStore.finish_background(db,response_id)
        payload['status'] = status
        if status == 'failed':
            payload['error'] = {'code': 'server_error', 'message': message or 'Background generation failed.'}
        if status in ('completed', 'incomplete', 'failed'):
            self._event(db, response_id, {'type': 'response.' + status, 'response': payload}, terminal=True)
        ttl = self.store.ttl_seconds if payload['store'] else TEMPORARY_SECONDS
        db.execute('UPDATE responses SET payload=?,expires_at=? WHERE id=? AND owner=?',
                   (_json(payload), time.time() + ttl, response_id, owner))
        return payload

    def finish(self, owner, response_id, status, **kwargs):
        return self.store._run(lambda db: self._finish(db, owner, response_id, status, **kwargs))

    def events(self, owner, response_id, after):
        def read(db):
            payload, _ = self._read(db, owner, response_id)
            streamed = db.execute('SELECT streamed FROM response_background WHERE response_id=?', (response_id,)).fetchone()
            if not streamed or not streamed[0]:
                raise NotStreamed()
            events = [json.loads(row[0]) for row in db.execute('SELECT event FROM response_events WHERE response_id=? AND sequence>? ORDER BY sequence LIMIT 64', (response_id, after))]
            return events, payload['status']
        return self.store._run(read)

    def maintain(self, instance, live_ids):
        if not self.store.has_state():
            return {}
        def maintain(db):
            now = time.time()
            states = {}
            for response_id in live_ids:
                row = db.execute("SELECT json_extract(payload,'$.status') FROM responses WHERE id=?", (response_id,)).fetchone()
                status = row[0] if row else 'deleted'
                states[response_id] = status
                if status in ACTIVE:
                    db.execute('UPDATE response_background SET lease_until=? WHERE response_id=? AND instance=?', (now + LEASE_SECONDS, response_id, instance))
                    db.execute('UPDATE responses SET expires_at=MAX(expires_at,?) WHERE id=?', (now + TEMPORARY_SECONDS, response_id))
            expired = db.execute("SELECT r.id,r.owner FROM responses r JOIN response_background b ON b.response_id=r.id WHERE b.lease_until<=? AND json_extract(r.payload,'$.status') IN ('queued','in_progress')", (now,)).fetchall()
            for response_id, owner in expired:
                self._finish(db, owner, response_id, 'failed', message='Background worker lease expired; no request was automatically resubmitted.')
            return states
        return self.store._run(maintain)


class NoSemaphore:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        pass


class BackgroundManager:
    def __init__(self, store, semaphore, *, max_jobs=32, max_event_bytes=8_000_000):
        self.store = BackgroundStore(store, max_jobs=max_jobs, max_event_bytes=max_event_bytes)
        self.semaphore = semaphore
        self.instance = uuid.uuid4().hex
        self.jobs = {}
        self.cancel_requested = set()
        self.draining = set()
        self.supervisor = None
        self._start_lock = asyncio.Lock()
        self._wake = None

    async def start(self):
        async with self._start_lock:
            if self.supervisor is None:
                self._wake = asyncio.Event()
                try:
                    await asyncio.to_thread(self.store.maintain, self.instance, ())
                except ResponseStoreError:
                    logging.getLogger(__name__).warning('Background control storage is unavailable.')
                self.supervisor = asyncio.create_task(self._supervise())

    async def _supervise(self):
        while True:
            self._wake.clear()
            try:
                states = await asyncio.to_thread(self.store.maintain, self.instance, tuple(self.jobs))
                for response_id, status in states.items():
                    if status in ('cancelled', 'failed', 'deleted'):
                        self.cancel_job(response_id)
            except ResponseStoreError:
                logging.getLogger(__name__).warning('Background control storage is unavailable.')
                await asyncio.sleep(1)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=.25 if self.jobs else 5)
            except asyncio.TimeoutError:
                pass

    async def submit(self, owner, payload, items, generate, *, streamed=False, conversation_context=None):
        await self.start()
        await asyncio.to_thread(self.store.create, owner, payload, items, self.instance, streamed=streamed, conversation_context=conversation_context)
        task = asyncio.create_task(self._run(owner, payload['id'], generate))
        self.jobs[payload['id']] = (owner, task)
        self._wake.set()
        def done(_task):
            self.jobs.pop(payload['id'], None)
            self.cancel_requested.discard(payload['id'])
            self.draining.discard(payload['id'])
        task.add_done_callback(done)
        return payload

    def cancel_job(self, response_id):
        job = self.jobs.get(response_id)
        if job and response_id not in self.cancel_requested and response_id not in self.draining:
            self.cancel_requested.add(response_id)
            job[1].cancel()

    async def _run(self, owner, response_id, generate):
        try:
            async with self.semaphore:
                if not await asyncio.to_thread(self.store.progress, owner, response_id):
                    return
                async with aclosing(generate()) as events:
                    try:
                        async for encoded in events:
                            event = json.loads(encoded.split('\ndata: ', 1)[1])
                            kind = event['type']
                            if kind == 'response.created':
                                continue
                            if kind in ('response.completed', 'response.incomplete', 'error'):
                                self.draining.add(response_id)
                                if kind in ('response.completed','response.incomplete'):
                                    await asyncio.to_thread(self.store.finish, owner, response_id, event['response']['status'], completed=event['response'])
                                else:
                                    await asyncio.to_thread(self.store.finish, owner, response_id, 'failed', message=event.get('message', 'Background generation failed.'))
                                return
                            if not await asyncio.to_thread(self.store.append, owner, response_id, event):
                                return
                    finally:
                        # Closing an iterator may still be closing native HTTP.
                        # A second task.cancel() would interrupt that cleanup.
                        self.draining.add(response_id)
                await asyncio.to_thread(self.store.finish, owner, response_id, 'failed', message='Background stream ended without completion.')
        except asyncio.CancelledError:
            with suppress(ResponseNotFound, ResponseStoreError):
                await asyncio.to_thread(self.store.finish, owner, response_id, 'failed', message='Background execution was interrupted; no request was automatically resubmitted.')
            raise
        except Exception as exc:
            message = ('Background event storage exceeded its size limit.' if isinstance(exc, BackgroundBufferFull)
                       else 'Background generation failed.')
            with suppress(ResponseNotFound, ResponseStoreError):
                await asyncio.to_thread(self.store.finish, owner, response_id, 'failed', message=message)

    async def cancel(self, owner, response_id):
        payload = await asyncio.to_thread(self.store.finish, owner, response_id, 'cancelled')
        if payload['status'] == 'cancelled':
            self.cancel_job(response_id)
        return payload

    async def stream(self, owner, response_id, *, after=-1, include_obfuscation=True):
        while True:
            try:
                events, status = await asyncio.to_thread(self.store.events, owner, response_id, after)
            except ResponseNotFound:
                return
            for event in events:
                after = event['sequence_number']
                yield 'event: ' + event['type'] + '\ndata: ' + response_event_json(event,obfuscate=include_obfuscation) + '\n\n'
            if not events and status not in ACTIVE:
                return
            if not events:
                await asyncio.sleep(.1)

    async def close(self):
        if self.supervisor is not None:
            self.supervisor.cancel()
            with suppress(asyncio.CancelledError):
                await self.supervisor
            self.supervisor = None
        jobs = list(self.jobs.items())
        for response_id, (owner, task) in jobs:
            should_cancel = True
            with suppress(ResponseNotFound, ResponseStoreError):
                payload = await asyncio.to_thread(self.store.finish, owner, response_id, 'failed', message='Background execution was interrupted by server shutdown.')
                should_cancel = payload['status'] != 'completed'
            if should_cancel:
                self.cancel_job(response_id)
        if jobs:
            await asyncio.gather(*(job[1][1] for job in jobs), return_exceptions=True)
