"""Background inference survives client disconnects, not unknown worker restarts."""
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from kingogpt.openai_server import ServerSettings, create_app, _response_owner, _response_payload


async def until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError('Condition did not become true')
        await asyncio.sleep(.005)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


class ControlledProvider:
    def __init__(self):
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.calls = []
        self.answer = 'partial answer'

    async def complete_async(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt, instruction, images))
        self.started.set()
        try:
            if on_chunk:
                await on_chunk('partial')
            await self.release.wait()
            if on_chunk:
                await on_chunk(' answer')
            if callable(self.answer):
                return self.answer(prompt, instruction)
            return self.answer
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class SlowClosingProvider(ControlledProvider):
    """A native connection can take time to close after cancellation."""
    def __init__(self, *, oversized=False):
        super().__init__()
        self.oversized = oversized
        self.cleanup_started = asyncio.Event()
        self.cleanup_release = asyncio.Event()
        self.cleanup_finished = asyncio.Event()
        self.cleanup_interrupted = False

    async def complete_async(self, prompt, instruction=None, on_chunk=None, *, images=None):
        self.calls.append((prompt, instruction, images))
        self.started.set()
        try:
            if on_chunk:
                await on_chunk('x' * 10000 if self.oversized else 'partial')
            await self.release.wait()
            return 'partial answer'
        except asyncio.CancelledError:
            self.cleanup_started.set()
            try:
                await self.cleanup_release.wait()
            except asyncio.CancelledError:
                self.cleanup_interrupted = True
                raise
            self.cleanup_finished.set()
            raise


class BackgroundTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = ServerSettings(response_store_path=self.root / 'responses.sqlite3', tool_attempts=1)
        self.provider = ControlledProvider()
        self.app, self.client = await self.make_app(self.settings, self.provider)

    async def make_app(self, settings, provider):
        app = create_app(settings=settings, provider=provider)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test'))
        return app, client

    async def post(self, **kwargs):
        return await self.client.post('/v1/responses', json={'model':'kingogpt', 'input':'hello', 'background':True, **kwargs})

    async def get(self, response_id):
        response = await self.client.get('/v1/responses/' + response_id)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def terminal(self, response_id):
        for _ in range(200):
            payload = await self.get(response_id)
            if payload['status'] not in ('queued', 'in_progress'):
                return payload
            await asyncio.sleep(.01)
        self.fail('Background response did not finish')

    async def test_returns_queued_then_polling_preserves_response_and_item_ids(self):
        response = await self.post(metadata={'tag':'background'})
        self.assertEqual(response.status_code, 200, response.text)
        first = response.json()
        self.assertEqual(first['status'], 'queued')
        self.assertTrue(first['background'])
        self.assertIsNone(first['usage'])
        self.assertIsNone(first['completed_at'])
        await self.provider.started.wait()
        running = await self.get(first['id'])
        self.assertEqual(running['status'], 'in_progress')
        self.assertEqual(len(self.provider.calls), 1)
        self.provider.release.set()
        completed = await self.terminal(first['id'])
        self.assertEqual(completed['status'], 'completed')
        self.assertEqual(completed['output'][0]['content'][0]['text'], 'partial answer')
        self.assertEqual(completed['created_at'], first['created_at'])
        self.assertEqual(completed['metadata'], {'tag':'background'})
        self.assertEqual((await self.get(first['id']))['output'], completed['output'])
        self.assertEqual(len(self.provider.calls), 1)

    async def test_store_false_temporarily_retains_polling_and_expires_after_terminal(self):
        first = (await self.post(store=False)).json()
        self.assertFalse(first['store'])
        self.assertTrue(self.settings.response_store_path.exists())
        self.provider.release.set()
        self.assertEqual((await self.terminal(first['id']))['status'], 'completed')
        def expire(db):
            db.execute('UPDATE responses SET expires_at=? WHERE id=?', (time.time()-1, first['id']))
        self.app.state.response_store._run(expire)
        missing = await self.client.get('/v1/responses/' + first['id'])
        self.assertEqual(missing.status_code, 404)
        counts = self.app.state.response_store._run(lambda db: (
            db.execute('SELECT COUNT(*) FROM response_background').fetchone()[0],
            db.execute('SELECT COUNT(*) FROM response_events').fetchone()[0]))
        self.assertEqual(counts, (0, 0))

    async def test_cancel_running_is_idempotent_and_keeps_partial_output_incomplete(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        await until(lambda: self.app.state.response_store._run(lambda db: db.execute('SELECT COUNT(*) FROM response_events').fetchone()[0]) >= 4)
        result = await self.client.post('/v1/responses/' + first['id'] + '/cancel')
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertEqual(payload['status'], 'cancelled')
        self.assertEqual(payload['output'][0]['status'], 'incomplete')
        await self.provider.cancelled.wait()
        again = await self.client.post('/v1/responses/' + first['id'] + '/cancel')
        self.assertEqual(again.json(), payload)
        self.assertEqual((await self.get(first['id']))['status'], 'cancelled')
        self.assertEqual(len(self.provider.calls), 1)

    async def test_queued_cancellation_never_starts_the_second_generation(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        second = (await self.post()).json()
        self.assertEqual((await self.get(second['id']))['status'], 'queued')
        result = await self.client.post('/v1/responses/' + second['id'] + '/cancel')
        self.assertEqual(result.json()['status'], 'cancelled')
        self.provider.release.set()
        await self.terminal(first['id'])
        self.assertEqual(len(self.provider.calls), 1)

    async def test_disconnect_does_not_cancel_generation_and_events_resume_after_cursor(self):
        request = asyncio.create_task(self.post(stream=True))
        await self.provider.started.wait()
        response_id = next(iter(self.app.state.background_manager.jobs))
        request.cancel()
        with suppress(asyncio.CancelledError):
            await request
        self.assertFalse(self.provider.cancelled.is_set())
        self.assertEqual((await self.get(response_id))['status'], 'in_progress')
        self.provider.release.set()
        completed = await self.terminal(response_id)
        replay = await self.client.get('/v1/responses/' + response_id, params={'stream':'true'})
        values = events(replay)
        self.assertEqual([e['sequence_number'] for e in values], list(range(len(values))))
        self.assertEqual([e['type'] for e in values[:2]], ['response.created','response.in_progress'])
        self.assertEqual(values[-1]['type'], 'response.completed')
        self.assertEqual(values[-1]['response'], completed)
        resumed = await self.client.get('/v1/responses/' + response_id, params={'stream':'true','starting_after':'2'})
        self.assertEqual(events(resumed), values[3:])
        self.assertEqual(len(self.provider.calls), 1)

    async def test_nonstreamed_background_cannot_become_a_stream_after_creation(self):
        first = (await self.post()).json()
        replay = await self.client.get('/v1/responses/' + first['id'], params={'stream':'true'})
        self.assertEqual(replay.status_code, 400)
        self.provider.release.set()
        await self.terminal(first['id'])
        for options in ({'stream':'true','starting_after':'-1'}, {'starting_after':'0'}, {'stream':'invalid'}):
            response = await self.client.get('/v1/responses/' + first['id'], params=options)
            self.assertEqual(response.status_code, 400)

    async def test_foreign_namespace_cannot_retrieve_cancel_delete_or_replay(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        for method, suffix in [('GET',''),('POST','/cancel'),('DELETE',''),('GET','?stream=true')]:
            response = await self.client.request(method, '/v1/responses/' + first['id'] + suffix,
                                                  headers={'Authorization':'Bearer another-owner'})
            self.assertEqual(response.status_code, 404, response.text)
        self.assertFalse(self.provider.cancelled.is_set())
        self.provider.release.set()
        await self.terminal(first['id'])

    async def test_delete_running_cancels_execution_and_cannot_resurrect_record(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        response = await self.client.delete('/v1/responses/' + first['id'])
        self.assertTrue(response.json()['deleted'])
        await self.provider.cancelled.wait()
        self.provider.release.set()
        self.assertEqual((await self.client.get('/v1/responses/' + first['id'])).status_code, 404)

    async def test_cross_app_cancel_reaches_original_worker_without_cancelling_other_jobs(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        other_provider = ControlledProvider()
        _, other = await self.make_app(self.settings, other_provider)
        result = await other.post('/v1/responses/' + first['id'] + '/cancel')
        self.assertEqual(result.json()['status'], 'cancelled')
        await asyncio.wait_for(self.provider.cancelled.wait(), 2)
        self.assertEqual(other_provider.calls, [])

    async def test_failed_decision_is_stored_as_failed_without_publishing_any_call(self):
        self.provider.answer = '{"operation":"op_1","parameters":{"key":42}}'
        tool = {'type':'function','name':'lookup','parameters':{'type':'object','properties':{'key':{'type':'string'}},'required':['key']}}
        first = (await self.post(tools=[tool])).json()
        self.provider.release.set()
        failed = await self.terminal(first['id'])
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['output'], [])
        self.assertEqual(failed['error']['code'], 'server_error')
        raw = self.app.state.response_store._run(lambda db: [json.loads(row[0]) for row in db.execute('SELECT event FROM response_events ORDER BY sequence')])
        self.assertEqual([event['type'] for event in raw], ['response.created','response.in_progress','response.failed'])

    async def test_unfinished_response_cannot_be_used_as_a_parent_and_completed_can(self):
        first = (await self.post()).json()
        bad = await self.post(previous_response_id=first['id'], input='next')
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()['error']['code'], 'previous_response_not_completed')
        self.provider.release.set()
        await self.terminal(first['id'])
        child = await self.post(previous_response_id=first['id'], input='next')
        self.assertEqual(child.status_code, 200, child.text)
        self.assertEqual((await self.terminal(child.json()['id']))['status'], 'completed')

    async def test_shutdown_leaves_a_failed_durable_record_not_an_unknown_active_job(self):
        first = (await self.post()).json()
        await self.provider.started.wait()
        await self.app.state.background_manager.close()
        failed = await self.get(first['id'])
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('shutdown', failed['error']['message'])
        self.assertTrue(self.provider.cancelled.is_set())

    async def test_stale_worker_is_failed_without_resubmitting_any_generation(self):
        payload = _response_payload(model='kingogpt', message={'content':''}, prompt='', raw='', request_body={'background':True})
        payload.update(status='queued', output=[], usage=None, completed_at=None)
        store = self.app.state.background_manager.store
        store.create(_response_owner(None), payload, [], 'lost-worker', streamed=True)
        self.app.state.response_store._run(lambda db: db.execute('UPDATE response_background SET lease_until=0'))
        recovered = await self.get(payload['id'])
        self.assertEqual(recovered['status'], 'failed')
        self.assertIn('no request was automatically resubmitted', recovered['error']['message'])
        self.assertEqual(self.provider.calls, [])

    async def test_capacity_limit_returns_429_before_remote_download_or_second_inference(self):
        self.app.state.background_manager.store.max_jobs = 1
        first = (await self.post()).json()
        await self.provider.started.wait()
        remote = [{'role':'user','content':[{'type':'input_file','file_url':'https://example.com/report.pdf'}]}]
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            full = await self.post(input=remote)
            self.assertEqual(full.status_code, 429, full.text)
            download.assert_not_awaited()
        self.provider.release.set()
        await self.terminal(first['id'])
        self.assertEqual(len(self.provider.calls), 1)

    async def test_foreground_cancel_and_chat_background_are_rejected(self):
        self.provider.release.set()
        first = (await self.post(background=False)).json()
        response = await self.client.post('/v1/responses/' + first['id'] + '/cancel')
        self.assertEqual(response.status_code, 400)
        response = await self.client.post('/v1/chat/completions', json={'model':'kingogpt','messages':[{'role':'user','content':'hi'}],'background':True})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(self.provider.calls), 1)

    async def test_invalid_background_types_never_create_state_or_call_provider(self):
        for value in ('true', 1, [], {}):
            response = await self.post(background=value)
            self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(response.json()['error']['param'], 'background')
        self.assertFalse(self.settings.response_store_path.exists())
        self.assertEqual(self.provider.calls, [])
        self.provider.release.set()
        null = await self.post(background=None, store=False)
        self.assertEqual(null.status_code, 200, null.text)
        self.assertFalse(null.json()['background'])

    async def test_stream_event_limit_fails_instead_of_publishing_fake_completion(self):
        self.app.state.background_manager.store.max_event_bytes = 1400
        response = await self.post()
        self.assertEqual(response.status_code, 200, response.text)
        self.provider.release.set()
        failed = await self.terminal(response.json()['id'])
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('size limit', failed['error']['message'])
        data = self.app.state.response_store._run(lambda db: [json.loads(row[0]) for row in db.execute('SELECT event FROM response_events')])
        self.assertFalse(any(item['type']=='response.completed' for item in data))
        self.assertEqual(data[-1]['type'], 'response.failed')

    async def test_oversized_initial_event_rolls_back_creation(self):
        self.app.state.background_manager.store.max_event_bytes = 1
        response = await self.post()
        self.assertEqual(response.status_code, 413, response.text)
        self.assertEqual(self.provider.calls, [])
        count = self.app.state.response_store._run(lambda db: db.execute('SELECT COUNT(*) FROM responses').fetchone()[0])
        self.assertEqual(count, 0)
        self.assertEqual(self.app.state.background_manager.jobs, {})

    async def test_cross_app_capacity_check_is_atomic(self):
        self.app.state.background_manager.store.max_jobs = 1
        other_provider = ControlledProvider()
        other_app, other = await self.make_app(self.settings, other_provider)
        other_app.state.background_manager.store.max_jobs = 1
        left, right = await asyncio.gather(self.post(), other.post('/v1/responses', json={'model':'kingogpt','input':'hello','background':True}))
        self.assertEqual(sorted([left.status_code,right.status_code]), [200,429])
        self.provider.release.set()
        other_provider.release.set()

    async def test_remote_bytes_are_snapshotted_once_before_native_generation_and_continuation(self):
        from test_file_inputs import PDF_BYTES
        self.provider.answer = lambda prompt, instruction: (lambda key: '<'+key+'>partial answer</'+key+'>')(
            re.findall(r'<(final_[0-9a-f]{32})>', prompt + (instruction or ''))[-1])
        part = {'type':'input_file','file_url':'https://example.com/report.pdf'}
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock, return_value=PDF_BYTES) as download:
            first = (await self.post(input=[{'role':'user','content':[part]}])).json()
            await self.provider.started.wait()
            download.assert_awaited_once()
            items = (await self.client.get('/v1/responses/'+first['id']+'/input_items')).json()['data']
            self.assertIn('file_data', items[0]['content'][0])
            self.assertNotIn('file_url', items[0]['content'][0])
        self.provider.release.set()
        self.assertEqual((await self.terminal(first['id']))['status'], 'completed')
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock) as download:
            child = await self.post(previous_response_id=first['id'], input='Read that document again.')
            self.assertEqual((await self.terminal(child.json()['id']))['status'], 'completed')
            download.assert_not_awaited()
        self.assertEqual([call[2][0]['data'] for call in self.provider.calls], [PDF_BYTES,PDF_BYTES])

    async def test_unavailable_background_storage_does_not_break_stateless_foreground(self):
        path = self.root/'not-a-database'
        path.mkdir()
        provider = ControlledProvider()
        provider.release.set()
        _, client = await self.make_app(ServerSettings(response_store_path=path), provider)
        response = await client.post('/v1/responses', json={'model':'kingogpt','input':'hello','store':False})
        self.assertEqual(response.status_code, 200, response.text)
        failed = await client.post('/v1/responses', json={'model':'kingogpt','input':'hello','background':True})
        self.assertEqual(failed.status_code, 503, failed.text)
        self.assertEqual(len(provider.calls), 1)

    async def test_actual_sdk_parses_queued_polling_cancel_and_temporary_response(self):
        try:
            from openai import AsyncOpenAI
        except ImportError:
            self.skipTest('OpenAI SDK is a client-side test dependency')
        sdk = AsyncOpenAI(base_url='http://test/v1', api_key='fixture', http_client=self.client, max_retries=0)
        self.addAsyncCleanup(sdk.close)
        queued = await sdk.responses.create(model='kingogpt', input='hello', background=True, store=False)
        self.assertEqual(queued.status, 'queued')
        self.assertTrue(queued.background)
        self.assertFalse(queued.store)
        await self.provider.started.wait()
        running = await sdk.responses.retrieve(queued.id)
        self.assertEqual(running.status, 'in_progress')
        cancelled = await sdk.responses.cancel(queued.id)
        self.assertEqual(cancelled.status, 'cancelled')
        await self.provider.cancelled.wait()
        await sdk.responses.delete(queued.id)
        self.assertEqual(len(self.provider.calls), 1)

    async def test_remote_failure_is_reported_without_starting_inference(self):
        from kingogpt.exceptions import ImageInputError
        part = {'type':'input_file','file_url':'https://example.com/report.pdf'}
        with patch('kingogpt.file_inputs.download_image', new_callable=AsyncMock,
                   side_effect=ImageInputError('Remote download failed.')):
            first = (await self.post(input=[{'role':'user','content':[part]}])).json()
            failed = await self.terminal(first['id'])
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('Remote download failed.', failed['error']['message'])
        self.assertEqual(self.provider.calls, [])

    async def test_actual_sdk_assembles_background_stream_and_final_response(self):
        try:
            from openai import AsyncOpenAI
        except ImportError:
            self.skipTest('OpenAI SDK is a client-side test dependency')
        sdk = AsyncOpenAI(base_url='http://test/v1', api_key='fixture', http_client=self.client, max_retries=0)
        self.addAsyncCleanup(sdk.close)
        self.provider.release.set()
        stream = await sdk.responses.create(model='kingogpt', input='hello', background=True, stream=True)
        text, final, ids = '', None, set()
        async for event in stream:
            if event.type in ('response.created','response.in_progress','response.completed'):
                ids.add(event.response.id)
            if event.type == 'response.output_text.delta':
                text += event.delta
            if event.type == 'response.completed':
                final = event.response
        self.assertEqual(text, 'partial answer')
        self.assertIsNotNone(final)
        self.assertEqual(final.status, 'completed')
        self.assertTrue(final.background)
        self.assertEqual(ids, {final.id})
        self.assertEqual((await sdk.responses.retrieve(final.id)).output, final.output)

    async def _check_cleanup_holds_generation_slot(self, *, oversized):
        provider = SlowClosingProvider(oversized=oversized)
        settings = ServerSettings(response_store_path=self.root/'slow.sqlite3',
                                  background_event_bytes=5000 if oversized else 8_000_000,
                                  tool_attempts=1)
        app, client = await self.make_app(settings, provider)
        async def create():
            response = await client.post('/v1/responses', json={
                'model':'kingogpt', 'input':'hello', 'background':True})
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()
        try:
            first = await create()
            await asyncio.wait_for(provider.started.wait(), 3)
            if not oversized:
                await client.post('/v1/responses/'+first['id']+'/cancel')
            await asyncio.wait_for(provider.cleanup_started.wait(), 3)
            # Repeated cancellation and the cross-worker supervisor must not
            # interrupt an already-closing native connection.
            await client.post('/v1/responses/'+first['id']+'/cancel')
            second = await create()
            await asyncio.sleep(.35)
            self.assertFalse(provider.cleanup_interrupted)
            self.assertFalse(provider.cleanup_finished.is_set())
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual((await client.get('/v1/responses/'+second['id'])).json()['status'], 'queued')
            provider.cleanup_release.set()
            await until(lambda: len(provider.calls) == 2)
            self.assertTrue(provider.cleanup_finished.is_set())
            self.assertFalse(provider.cleanup_interrupted)
        finally:
            provider.cleanup_release.set()
            provider.release.set()

    async def test_repeated_cancel_waits_for_native_cleanup_before_next_generation(self):
        await self._check_cleanup_holds_generation_slot(oversized=False)

    async def test_event_limit_drain_cannot_be_interrupted_by_cancel(self):
        await self._check_cleanup_holds_generation_slot(oversized=True)

    async def test_deletion_racing_cancel_or_replay_returns_not_found(self):
        for operation in ('cancel', 'replay'):
            with self.subTest(operation=operation):
                # A response can disappear between namespace validation and
                # the next control operation, e.g. deleted by another worker.
                first = (await self.post()).json()
                store = self.app.state.background_manager.store
                method = 'finish' if operation == 'cancel' else 'events'
                original = getattr(store, method)
                def deleted(owner, response_id, *args, **kwargs):
                    self.app.state.response_store.delete(owner, response_id)
                    return original(owner, response_id, *args, **kwargs)
                with patch.object(store, method, side_effect=deleted):
                    if operation == 'cancel':
                        response = await self.client.post('/v1/responses/'+first['id']+'/cancel')
                    else:
                        response = await self.client.get('/v1/responses/'+first['id']+'?stream=true')
                self.assertEqual(response.status_code, 404, response.text)
                self.assertEqual(response.json()['error']['param'], 'response_id')
