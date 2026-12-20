import json
import re
import unittest

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.limits import QUERY_TEXT_LIMIT
from kingogpt.thread_reuse import _MAX_TURNS


TOOLS = [{'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}]
MESSAGES = [{'role': 'system', 'content': 'Synthetic route instruction.'},
            {'role': 'user', 'content': 'Synthetic task anchor.'}]


class Wire:
    def __init__(self, provider):
        self.provider = provider
        self.prompts = []
        self.closed = False
        self.receipt = None

    async def send(self, prompt):
        self.prompts.append(prompt)
        if self.receipt is None:
            self.receipt = re.search(r'"thread_receipt":"([a-f0-9]+)"', prompt)[1]
            decision = {'operation': 'op_1', 'parameters': {'key': 'test'}}
        else:
            decision = {'operation': self.provider.continued_operation, 'answer': 'continued answer'}
            if self.provider.continued_operation == 'op_1':
                decision = {'operation': 'op_1', 'parameters': {'key': 'second'}}
        receipt = self.receipt if not self.provider.forget_receipt else 'missing'
        return json.dumps({'tools': [], 'thread_receipt': receipt, **decision}) + '\n<!-- tools: [] -->'

    async def close(self):
        self.closed = True


class Provider:
    def __init__(self):
        self.chats = []
        self.stateless = []
        self.forget_receipt = False
        self.continued_operation = 'finish'

    async def open_retained_chat(self, _effort):
        chat = Wire(self)
        self.chats.append(chat)
        return chat

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.stateless.append(prompt)
        return '{"tools":[],"operation":"finish","answer":"full history fallback"}'


class ThreadReuseTests(unittest.TestCase):
    def setUp(self):
        self.provider = Provider()
        self.client = self.enterContext(TestClient(create_app(
            settings=ServerSettings(api_key='test-key', antislop_mode='off', upstream_mode='playground_vision'),
            provider=self.provider,
        ), headers={'Authorization': 'Bearer test-key'}))

    def request(self, messages, *, tools=TOOLS, stream=False, affinity=None):
        headers = {'X-KingoGPT-Thread-Key': affinity} if affinity else {}
        res = self.client.post('/v1/chat/completions', headers=headers, json={
            'model': 'kingogpt', 'messages': messages, 'tools': tools,
            **({} if affinity else {'kingogpt_reuse_thread': True}), 'stream': stream,
        })
        self.assertEqual(res.status_code, 200, res.text)
        if stream:
            return [json.loads(line[6:]) for line in res.text.splitlines()
                    if line.startswith('data: ') and line != 'data: [DONE]']
        return res.json()['choices'][0]['message']

    def tool_round(self, *, affinity=None):
        first = self.request(MESSAGES, affinity=affinity)
        call = first['tool_calls'][0]
        return [*MESSAGES, {**first, 'content': ''},
                {'role': 'tool', 'tool_call_id': call['id'], 'content': 'Exact serialized tool result 📚'}]

    def test_reuse_preserves_actual_call_id_result_and_current_user(self):
        body = self.tool_round()
        chunks = self.request(body, stream=True)
        self.assertIn('continued answer', ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks))
        [chat] = self.provider.chats
        seed, delta = chat.prompts
        self.assertLess(len(delta), len(seed))
        self.assertIn(body[-1]['tool_call_id'], delta)
        self.assertIn(body[-1]['content'], delta)
        self.assertNotIn(chat.receipt, delta)
        self.assertEqual(self.provider.stateless, [])

    def test_missing_receipt_and_invalid_decision_go_through_full_history(self):
        body = self.tool_round()
        self.provider.forget_receipt = True
        self.assertEqual(self.request(body)['content'], 'full history fallback')
        self.assertTrue(self.provider.chats[0].closed)
        self.assertIn(body[-1]['content'], self.provider.stateless[0])

        self.provider.forget_receipt = False
        body = self.tool_round()
        self.provider.continued_operation = 'unknown_operation'
        self.assertEqual(self.request(body)['content'], 'full history fallback')
        self.assertTrue(self.provider.chats[1].closed)

    def test_later_tool_calls_send_only_the_new_round(self):
        body = self.tool_round()
        self.provider.continued_operation = 'op_1'
        second = self.request(body)
        second_result = {'role': 'tool', 'tool_call_id': second['tool_calls'][0]['id'], 'content': 'Second result'}
        self.provider.continued_operation = 'finish'
        result = self.request([*body, second, second_result])
        self.assertEqual(result['content'], 'continued answer')
        [chat] = self.provider.chats
        delta = chat.prompts[-1]
        # The thread already holds the first round; only the new call and result are sent.
        self.assertIn(second_result['content'], delta)
        self.assertIn(second_result['tool_call_id'], delta)
        self.assertNotIn(body[-1]['content'], delta)
        self.assertNotIn(MESSAGES[-1]['content'], delta)

    def test_changed_catalog_or_history_seeds_another_thread(self):
        body = self.tool_round()
        new_tools = [{'type': 'function', 'function': {**TOOLS[0]['function'], 'description': 'Changed.'}}]
        self.request(body, tools=new_tools)
        self.assertTrue(self.provider.chats[0].closed)
        self.assertIn('Changed.', self.provider.chats[1].prompts[0])

        body = self.tool_round()
        rewritten = [body[0], {**body[1], 'content': 'Modified history.'}, *body[2:]]
        self.request(rewritten)
        self.assertEqual(len(self.provider.chats[2].prompts), 1)
        self.assertIn('Modified history.', self.provider.chats[3].prompts[0])

    def test_affinity_header_opts_in_and_keeps_sessions_separate(self):
        body = self.tool_round(affinity='source-session')
        self.request(body, affinity='other-session')
        self.assertEqual(len(self.provider.chats[0].prompts), 1)
        self.assertEqual(self.request(body, affinity='source-session')['content'], 'continued answer')
        self.assertEqual(len(self.provider.chats[0].prompts), 2)

    def test_long_tool_loop_stays_on_one_thread_until_the_turn_limit(self):
        body = self.tool_round()
        self.provider.continued_operation = 'op_1'
        for index in range(_MAX_TURNS + 1):
            message = self.request(body)
            body = [*body, message, {'role': 'tool', 'tool_call_id': message['tool_calls'][0]['id'],
                                     'content': f'Result {index}'}]
        self.assertGreaterEqual(_MAX_TURNS, 12)
        self.assertEqual(len(self.provider.chats[0].prompts), _MAX_TURNS)
        self.assertTrue(self.provider.chats[0].closed)
        self.assertEqual(len(self.provider.chats), 2)
        self.assertEqual(self.provider.stateless, [])

    def test_thread_continues_past_one_query_of_accumulated_text(self):
        # One native query is capped, but a native thread retains much more (measured 705K units).
        # With the affinity header, older results are trimmed only in the full fallback request.
        body = self.tool_round(affinity='long-task')
        self.provider.continued_operation = 'op_1'
        for index in range(9):
            message = self.request(body, affinity='long-task')
            body = [*body, message, {'role': 'tool', 'tool_call_id': message['tool_calls'][0]['id'],
                                     'content': f'Result {index} ' + 'x' * 18_000}]
        [chat] = self.provider.chats
        self.assertGreater(sum(len(prompt) for prompt in chat.prompts), QUERY_TEXT_LIMIT)
        self.assertTrue(all(len(prompt) < 25_000 for prompt in chat.prompts[1:]))
        self.assertEqual(self.provider.stateless, [])
