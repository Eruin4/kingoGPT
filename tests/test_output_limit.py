"""max_completion_tokens / max_output_tokens are enforced by the gateway.

The native service has no output limit. The gateway stops generation once the
estimated output (characters / CHARACTERS_PER_TOKEN, the same estimate as usage) exceeds the budget
and reports the answer as length-limited, as OpenAI does.
"""
import json
import unittest

from fastapi.testclient import TestClient

from kingogpt.limits import CHARACTERS_PER_TOKEN

from kingogpt.openai_server import ServerSettings, create_app


class ChunkProvider:
    def __init__(self, chunks, *, stream=True):
        self.chunks = chunks
        self.stream = stream
        self.emitted = 0
        self.calls = 0

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls += 1
        if self.stream and on_chunk is not None:
            for chunk in self.chunks:
                self.emitted += 1
                on_chunk(chunk)
        return ''.join(self.chunks)


TOOLS = [{'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}]


class OutputLimitTests(unittest.TestCase):
    def client(self, provider):
        settings = ServerSettings(model_id='kingogpt', antislop_mode='off', response_store_path=':memory:')
        return self.enterContext(TestClient(create_app(settings=settings, provider=provider)))

    def chat(self, client, **extra):
        return client.post('/v1/chat/completions', json={
            'model': 'kingogpt', 'messages': [{'role': 'user', 'content': 'write'}], **extra})

    def test_chat_answer_over_budget_is_cut_with_length_finish(self):
        provider = ChunkProvider(['a' * 10] * 10)
        body = self.chat(self.client(provider), max_completion_tokens=5).json()
        choice = body['choices'][0]
        self.assertEqual(choice['finish_reason'], 'length')
        self.assertEqual(choice['message']['content'], 'a' * 5 * CHARACTERS_PER_TOKEN)
        self.assertEqual(body['usage']['completion_tokens'], 5)
        # Generation stopped at the budget instead of running to the end.
        self.assertLess(provider.emitted, len(provider.chunks))

    def test_chat_answer_within_budget_is_unchanged(self):
        body = self.chat(self.client(ChunkProvider(['short answer'])), max_completion_tokens=100).json()
        self.assertEqual(body['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(body['choices'][0]['message']['content'], 'short answer')

    def test_provider_without_chunks_is_cut_after_completion(self):
        body = self.chat(self.client(ChunkProvider(['b' * 100], stream=False)), max_completion_tokens=3).json()
        self.assertEqual(body['choices'][0]['finish_reason'], 'length')
        self.assertEqual(body['choices'][0]['message']['content'], 'b' * 3 * CHARACTERS_PER_TOKEN)

    def test_chat_stream_stops_at_budget(self):
        provider = ChunkProvider(['c' * 10] * 10)
        response = self.chat(self.client(provider), max_completion_tokens=5, stream=True)
        chunks = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith('data: ') and line != 'data: [DONE]']
        text = ''.join(chunk['choices'][0]['delta'].get('content') or '' for chunk in chunks if chunk['choices'])
        self.assertEqual(text, 'c' * 5 * CHARACTERS_PER_TOKEN)
        self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'length')
        self.assertLess(provider.emitted, len(provider.chunks))

    def test_tool_decision_over_budget_never_becomes_a_call(self):
        decision = json.dumps({'tools': [], 'operation': 'op_1', 'parameters': {'key': 'x' * 200}})
        body = self.chat(self.client(ChunkProvider([decision])), tools=TOOLS, max_completion_tokens=10).json()
        choice = body['choices'][0]
        self.assertEqual(choice['finish_reason'], 'length')
        self.assertNotIn('tool_calls', choice['message'])
        self.assertIsNone(choice['message']['content'])

    def test_responses_over_budget_is_incomplete(self):
        client = self.client(ChunkProvider(['d' * 50] * 10))
        body = client.post('/v1/responses', json={'model': 'kingogpt', 'input': 'write',
                                                  'max_output_tokens': 16}).json()
        self.assertEqual(body['status'], 'incomplete')
        self.assertEqual(body['incomplete_details'], {'reason': 'max_output_tokens'})
        self.assertEqual(body['max_output_tokens'], 16)
        self.assertEqual(body['output'][0]['content'][0]['text'], 'd' * 16 * CHARACTERS_PER_TOKEN)
        self.assertEqual(body['usage']['output_tokens'], 16)

    def test_responses_stream_ends_with_incomplete_event(self):
        client = self.client(ChunkProvider(['e' * 50] * 10))
        response = client.post('/v1/responses', json={'model': 'kingogpt', 'input': 'write',
                                                      'max_output_tokens': 16, 'stream': True})
        events = [line[7:] for line in response.text.splitlines() if line.startswith('event: ')]
        self.assertEqual(events[-1], 'response.incomplete')
        self.assertNotIn('response.completed', events)

    def test_limits_are_validated_like_openai(self):
        client = self.client(ChunkProvider(['unused']))
        cases = [
            ('/v1/chat/completions', {'max_completion_tokens': 0}, 'max_completion_tokens', 'integer_below_min_value'),
            ('/v1/chat/completions', {'max_completion_tokens': '10'}, 'max_completion_tokens', 'invalid_type'),
            ('/v1/chat/completions', {'max_completion_tokens': True}, 'max_completion_tokens', 'invalid_type'),
            ('/v1/chat/completions', {'max_output_tokens': 10}, 'max_output_tokens', 'unsupported_parameter'),
            ('/v1/responses', {'max_output_tokens': 15}, 'max_output_tokens', 'integer_below_min_value'),
            ('/v1/responses', {'max_completion_tokens': 10}, 'max_completion_tokens', 'unsupported_parameter'),
        ]
        for path, extra, param, code in cases:
            with self.subTest(path=path, extra=extra):
                payload = {'messages': [{'role': 'user', 'content': 'x'}]} if 'chat' in path else {'input': 'x'}
                response = client.post(path, json={'model': 'kingogpt', **payload, **extra})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()['error']['param'], param)
                self.assertEqual(response.json()['error']['code'], code)


if __name__ == '__main__':
    unittest.main()
