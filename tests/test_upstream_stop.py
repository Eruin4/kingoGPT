import argparse
import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from kingogpt.async_transport import chat_via_api


class PendingGeneration(httpx.AsyncByteStream):
    def __init__(self, thread):
        self.thread = thread
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        doc = {'replies':{'text':'partial'}}
        if self.thread is not None:
            doc['chat_threads_id'] = self.thread
        yield ('data: ' + json.dumps({'data':{'documents':[doc]}}) + '\n\n').encode()
        self.waiting.set()
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class UpstreamStopTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_stops_only_the_thread_observed_in_this_stream(self):
        for thread in (None,123):
            with self.subTest(thread=thread):
                source = PendingGeneration(thread)
                stopped = []

                def route(request):
                    if request.url.path.endswith('/stop'):
                        stopped.append(json.loads(request.content))
                        return httpx.Response(200,json={'code':200})
                    return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=source)

                client = httpx.AsyncClient(transport=httpx.MockTransport(route))
                with patch('kingogpt.async_transport.httpx.AsyncClient',return_value=client):
                    task = asyncio.create_task(chat_via_api('synthetic-token',{'id':7},'hello',
                        argparse.Namespace(scenario_id='scenario',request_timeout=10)))
                    await asyncio.wait_for(source.waiting.wait(),1)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task,3)
                self.assertTrue(source.closed)
                self.assertEqual(len(stopped),0 if thread is None else 1)
                if stopped:
                    self.assertEqual(stopped[0]['chat_threads_id'],123)
                    self.assertEqual(stopped[0]['users_id'],7)
