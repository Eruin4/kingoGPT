"""Optional usage metadata survives strict SDK parsing, storage and stream replay."""
import unittest

import httpx
from openai import AsyncOpenAI

from kingogpt.openai_server import ServerSettings, create_app
from tests.test_openai_sdk_compat import FakeProvider


class UsageProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app=create_app(settings=ServerSettings(antislop_mode='off'),provider=FakeProvider('답🙂 42'))
        lifetime=self.app.router.lifespan_context(self.app)
        await lifetime.__aenter__()
        self.addAsyncCleanup(lifetime.__aexit__,None,None,None)
        self.client=AsyncOpenAI(base_url='http://test/v1',api_key='fixture',max_retries=0,
            _strict_response_validation=True,http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app)))
        self.addAsyncCleanup(self.client.close)

    def check_usage(self,usage):
        value=usage.model_dump()
        self.assertEqual(value['token_count_source'],'estimated')
        self.assertEqual(value['token_count_method'],'unicode_characters_div_4')
        self.assertEqual(value['token_count_scope'],'gateway_text_excluding_media_and_hidden_tokens')
        self.assertEqual(set(value['unreported_token_details']),{'cached_tokens','cache_write_tokens','reasoning_tokens','media_tokens'})
        self.assertGreater(value['total_tokens'],0)

    async def test_chat_and_retrieval_retain_optional_metadata(self):
        response=await self.client.chat.completions.create(model='kingogpt',store=True,
            messages=[{'role':'user','content':'한국어🙂'}])
        self.check_usage(response.usage)
        retrieved=await self.client.chat.completions.retrieve(response.id)
        self.assertEqual(response.usage,retrieved.usage)
        await self.client.chat.completions.delete(response.id)

    async def test_chat_usage_chunk_retains_metadata_and_is_optional(self):
        for include in (False,True):
            stream=await self.client.chat.completions.create(model='kingogpt',stream=True,
                messages=[{'role':'user','content':'한국어🙂'}],stream_options={'include_usage':include})
            usage=[chunk.usage async for chunk in stream if chunk.usage is not None]
            self.assertEqual(len(usage),int(include))
            if include:self.check_usage(usage[0])

    async def test_response_usage_survives_stream_and_storage(self):
        stream=await self.client.responses.create(model='kingogpt',input='한국어🙂',stream=True)
        terminal=[event.response async for event in stream if event.type=='response.completed']
        self.assertEqual(len(terminal),1)
        self.check_usage(terminal[0].usage)
        retrieved=await self.client.responses.retrieve(terminal[0].id)
        self.assertEqual(retrieved.usage,terminal[0].usage)
        await self.client.responses.delete(retrieved.id)

    async def test_background_replay_preserves_same_usage(self):
        stream=await self.client.responses.create(model='kingogpt',input='한국어🙂',stream=True,background=True)
        terminal=[event.response async for event in stream if event.type=='response.completed']
        self.assertEqual(len(terminal),1)
        self.check_usage(terminal[0].usage)
        replay=await self.client.responses.retrieve(terminal[0].id,stream=True)
        replayed=[event.response async for event in replay if event.type=='response.completed']
        self.assertEqual(replayed[0].usage,terminal[0].usage)
        await self.client.responses.delete(terminal[0].id)
