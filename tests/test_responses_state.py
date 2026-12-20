"""Responses state through the HTTP interface, including restarts and forks."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from kingogpt.openai_server import ServerSettings, create_app, _response_owner
from kingogpt.response_store import ResponseNotFound, ResponseStore


class Provider:
    def __init__(self, *answers):
        self.answers = iter(answers or ("recorded",))
        self.prompts = []
        self.instructions = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.prompts.append(prompt)
        self.instructions.append(instruction)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        if on_chunk:
            on_chunk(answer)
        return answer


def post(client, **body):
    result = client.post("/v1/responses", json={"model": "kingogpt", **body})
    assert result.status_code == 200, result.text
    return result.json()


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


class ResponsesStateTests(unittest.TestCase):
    def test_durable_retrieval_input_items_and_deletion(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "responses.sqlite3"
            settings = ServerSettings(response_store_path=path)
            with TestClient(create_app(settings=settings, provider=Provider())) as client:
                first = post(client, input="Remember a blue heron.", metadata={"purpose": "test"})
                self.assertTrue(first["store"])
                items = client.get(f'/v1/responses/{first["id"]}/input_items').json()
                self.assertEqual(items["data"][0]["content"][0]["text"], "Remember a blue heron.")
            with TestClient(create_app(settings=settings, provider=Provider())) as client:
                self.assertEqual(client.get(f'/v1/responses/{first["id"]}').json(), first)
                self.assertEqual(client.get(f'/v1/responses/{first["id"]}/input_items').json(), items)
                deleted = client.delete(f'/v1/responses/{first["id"]}')
                self.assertEqual(deleted.json(), {"id": first["id"], "object": "response.deleted", "deleted": True})
                self.assertEqual(client.get(f'/v1/responses/{first["id"]}').status_code, 404)
                self.assertEqual(client.delete(f'/v1/responses/{first["id"]}').status_code, 404)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_continuation_preserves_input_instructions_but_replaces_top_level_instructions(self):
        provider = Provider("heron noted", "second answer", "third answer")
        developer_json = json.dumps({'rule': 'Always distinguish observed counts from estimates.'}, indent=2)
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            first = post(client, instructions="OLD TOP INSTRUCTION", input=[
                {"role": "developer", "content": developer_json},
                {"role": "user", "content": "blue heron fact"},
            ])
            second = post(client, previous_response_id=first["id"], instructions="NEW TOP INSTRUCTION", input="recall the bird")
            self.assertIn("blue heron fact", provider.prompts[1])
            self.assertIn("heron noted", provider.prompts[1])
            self.assertIn("NEW TOP INSTRUCTION", provider.instructions[1])
            self.assertNotIn("OLD TOP INSTRUCTION", provider.instructions[1])
            post(client, previous_response_id=second["id"], input="again")
            self.assertNotIn("NEW TOP INSTRUCTION", provider.instructions[2])
            for instruction in provider.instructions:
                encoded = instruction.split('Application DEVELOPER instructions (ordered): ', 1)[1]
                self.assertEqual(json.JSONDecoder().raw_decode(encoded)[0], [developer_json])
            self.assertEqual(client.get(f'/v1/responses/{first["id"]}').json(), first)

    def test_forks_are_isolated_and_survive_ancestor_deletion(self):
        provider = Provider("parent answer", "branch A answer", "branch B answer", "child answer")
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            parent = post(client, input="parent input")
            a = post(client, previous_response_id=parent["id"], input="branch A question")
            post(client, previous_response_id=parent["id"], input="branch B question")
            self.assertNotIn("branch A question", provider.prompts[2])
            client.delete(f'/v1/responses/{parent["id"]}')
            post(client, previous_response_id=a["id"], input="continue branch A")
            self.assertIn("parent input", provider.prompts[3])
            self.assertIn("branch A answer", provider.prompts[3])
            self.assertNotIn("branch B question", provider.prompts[3])

    def test_store_false_does_not_open_a_database_or_become_a_continuation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "must-not-exist.sqlite3"
            with TestClient(create_app(settings=ServerSettings(response_store_path=path), provider=Provider())) as client:
                result = post(client, input="stateless input", store=False)
                self.assertFalse(result["store"])
                self.assertFalse(path.exists())
                response = client.post('/v1/responses', json={"model": "kingogpt", "previous_response_id": result["id"], "input": "continue"})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "previous_response_not_found")

    def test_unstored_child_can_use_a_stored_parent_without_mutating_it(self):
        provider = Provider("noted", "child answer")
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            parent = post(client, input="parent input")
            child = post(client, input="child input", previous_response_id=parent["id"], store=False)
            self.assertIn("parent input", provider.prompts[1])
            self.assertEqual(client.get(f'/v1/responses/{child["id"]}').status_code, 404)
            self.assertEqual(client.get(f'/v1/responses/{parent["id"]}').json(), parent)

    def test_bearer_namespaces_and_authentication_apply_to_all_state_routes(self):
        provider = Provider()
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            client.headers["authorization"] = "Bearer caller-a"
            first = post(client, input="private caller A fact")
            client.headers["authorization"] = "Bearer caller-b"
            self.assertEqual(client.get(f'/v1/responses/{first["id"]}').status_code, 404)
            self.assertEqual(client.get(f'/v1/responses/{first["id"]}/input_items').status_code, 404)
            self.assertEqual(client.delete(f'/v1/responses/{first["id"]}').status_code, 404)
            response = client.post('/v1/responses', json={"model":"kingogpt", "previous_response_id":first["id"], "input":"recall"})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(len(provider.prompts), 1)
            client.headers["authorization"] = "Bearer caller-a"
            self.assertEqual(client.get(f'/v1/responses/{first["id"]}').json(), first)
        with TestClient(create_app(settings=ServerSettings(api_key="configured-test-key"), provider=Provider())) as client:
            for method, path in [("get", "/v1/responses/resp_missing"), ("delete", "/v1/responses/resp_missing"), ("get", "/v1/responses/resp_missing/input_items")]:
                self.assertEqual(getattr(client, method)(path).status_code, 401)

    def test_expired_responses_cannot_be_retrieved_or_continued(self):
        settings = ServerSettings(response_retention_seconds=60)
        with TestClient(create_app(settings=settings, provider=Provider())) as client:
            with patch('kingogpt.response_store.time.time', return_value=1000):
                first = post(client, input="temporary fact")
            with patch('kingogpt.response_store.time.time', return_value=1060):
                self.assertEqual(client.get(f'/v1/responses/{first["id"]}').status_code, 404)
                response = client.post('/v1/responses', json={"model":"kingogpt", "previous_response_id":first["id"], "input":"recall"})
                self.assertEqual(response.status_code, 400)

    def test_input_pagination_covers_linked_history_and_preserves_item_ids(self):
        provider = Provider("first answer", "second answer")
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            first = post(client, input=[{"role":"user","content":"one"},{"role":"user","content":"two"}])
            child = post(client, previous_response_id=first["id"], input="three")
            path = f'/v1/responses/{child["id"]}/input_items'
            page = client.get(path, params={"order":"asc", "limit":2}).json()
            self.assertTrue(page["has_more"])
            rest = client.get(path, params={"order":"asc","limit":2,"after":page["last_id"]}).json()
            self.assertFalse(rest["has_more"])
            self.assertEqual(rest["data"][0]["id"], first["output"][0]["id"])
            descending = client.get(path).json()["data"]
            self.assertEqual(descending, list(reversed(page["data"] + rest["data"])))
            for params in ({"limit":0},{"limit":101},{"limit":"x"},{"order":"other"},{"after":"absent"}):
                self.assertEqual(client.get(path, params=params).status_code, 400)

    def test_linked_function_call_output_is_delivered_with_its_original_call(self):
        provider = Provider('{"operation":"op_1","parameters":{"name":"blue heron"}}', "lookup completed")
        tool = {"type":"function","name":"lookup","parameters":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            first = post(client, input="look up the bird", tools=[tool])
            call = first["output"][0]
            child = post(client, previous_response_id=first["id"], input=[{"type":"function_call_output","call_id":call["call_id"],"output":"bird record: 17"}])
            self.assertIn(call["call_id"], provider.prompts[1])
            self.assertIn("blue heron", provider.prompts[1])
            self.assertIn("bird record: 17", provider.prompts[1])
            self.assertEqual(child["previous_response_id"], first["id"])

    def test_successful_text_and_tool_streams_are_stored_with_exact_event_ids(self):
        for tools in ([], [{"type":"function","name":"lookup","parameters":{"type":"object"}}]):
            answer = '{"operation":"op_1","parameters":{}}' if tools else 'streamed text'
            with self.subTest(tools=bool(tools)), TestClient(create_app(settings=ServerSettings(), provider=Provider(answer))) as client:
                result = client.post('/v1/responses', json={"model":"kingogpt","input":"hello","stream":True,"tools":tools})
                emitted = events(result)
                completed = emitted[-1]["response"]
                self.assertEqual(emitted[-1]["type"], "response.completed")
                self.assertEqual(client.get(f'/v1/responses/{completed["id"]}').json(), completed)
                item = next(e["item"] for e in emitted if e["type"] == "response.output_item.done")
                self.assertEqual(item, completed["output"][0])

    def test_failed_stream_is_not_stored_as_a_success(self):
        with TestClient(create_app(settings=ServerSettings(), provider=Provider(ValueError("private-provider-value")))) as client:
            result = client.post('/v1/responses', json={"model":"kingogpt","input":"hello","stream":True})
            emitted = events(result)
            response_id = emitted[0]["response"]["id"]
            self.assertEqual(emitted[-1]["type"], "error")
            self.assertNotIn("private-provider-value", result.text)
            self.assertEqual(client.get(f'/v1/responses/{response_id}').status_code, 404)

    def test_storage_failure_is_safe_and_does_not_claim_success(self):
        with tempfile.TemporaryDirectory() as root:
            invalid_path = Path(root)/"not-a-directory"
            invalid_path.write_text('occupied')
            for stream in (False, True):
                with self.subTest(stream=stream), TestClient(create_app(settings=ServerSettings(response_store_path=invalid_path/'private.sqlite3'), provider=Provider())) as client:
                    response = client.post('/v1/responses', json={"model":"kingogpt","input":"hello","stream":stream})
                    self.assertIn('response_storage_unavailable', response.text)
                    self.assertNotIn('private.sqlite3', response.text)
                    if stream:
                        self.assertNotIn('response.completed', response.text)
                    else:
                        self.assertEqual(response.status_code, 503)

    def test_bad_state_options_are_rejected_before_inference(self):
        provider = Provider()
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            for extra in ({"store":0},{"store":"false"},{"previous_response_id":[]},{"previous_response_id":""},{"conversation":{}},{"metadata":{"key":1}},{"metadata":{"key":"x"*513}},{"metadata":{"k"*65:"v"}}):
                response = client.post('/v1/responses', json={"model":"kingogpt","input":"hello",**extra})
                self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(provider.prompts, [])

    def test_null_message_type_is_normalized_and_function_items_require_call_ids(self):
        provider = Provider()
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            result = post(client, input=[{"type":None,"role":"user","content":"hello"}])
            items = client.get(f'/v1/responses/{result["id"]}/input_items').json()['data']
            self.assertTrue(items[0]['id'].startswith('msg_'))
            for kind in ('function_call','function_call_output'):
                response = client.post('/v1/responses', json={'model':'kingogpt','input':[{'type':kind,'name':'lookup','output':'result','arguments':'{}'}]})
                self.assertEqual(response.status_code,400)
                self.assertEqual(response.json()['error']['param'],'input.0.call_id')
            self.assertEqual(len(provider.prompts),1)

    def test_concurrent_server_instances_share_durable_records_without_losing_writes(self):
        class EchoProvider:
            def complete(self, prompt, instruction=None, on_chunk=None):
                return prompt
        with tempfile.TemporaryDirectory() as root:
            settings=ServerSettings(response_store_path=Path(root)/'shared.sqlite3',antislop_mode='off')
            with TestClient(create_app(settings=settings,provider=EchoProvider())) as a, TestClient(create_app(settings=settings,provider=EchoProvider())) as b:
                def create(index):
                    client = a if index % 2 else b
                    return index,post(client,input=f'Nature observation {index}')
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results=list(pool.map(create,range(16)))
                self.assertEqual(len({result['id'] for _,result in results}),16)
                for index,result in results:
                    other = b if index % 2 else a
                    retrieved=other.get(f'/v1/responses/{result["id"]}').json()
                    self.assertEqual(retrieved,result)
                    self.assertIn(f'Nature observation {index}',retrieved['output'][0]['content'][0]['text'])

    def test_expiry_cleanup_clears_payload_from_database_pages(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'expiry.sqlite3'
            store=ResponseStore(path,ttl_seconds=60)
            self.addCleanup(store.close)
            marker='expired-nature-notes-are-private'
            with patch('kingogpt.response_store.time.time',return_value=1000):
                store.put('owner',{'id':'resp_fixture','text':marker},[])
            self.assertIn(marker.encode(),path.read_bytes())
            with patch('kingogpt.response_store.time.time',return_value=1060):
                store.prune()
            self.assertNotIn(marker.encode(),path.read_bytes())

    def test_stream_creation_time_is_stable_while_completion_time_advances(self):
        class TimedProvider:
            def complete(self, prompt, instruction=None, on_chunk=None):
                clock.return_value = 1010
                on_chunk('answer')
                return 'answer'
        with TestClient(create_app(settings=ServerSettings(), provider=TimedProvider())) as client:
            with patch('kingogpt.openai_server.time.time', return_value=1000) as clock:
                response = client.post('/v1/responses',json={'model':'kingogpt','input':'hello','stream':True})
            emitted=events(response)
            self.assertEqual(emitted[0]['response']['created_at'],1000)
            self.assertEqual(emitted[-1]['response']['created_at'],1000)
            self.assertEqual(emitted[-1]['response']['completed_at'],1010)


class CancelledStateTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_before_completion_leaves_no_successful_stored_response(self):
        stopped = asyncio.Event()

        class PendingProvider:
            async def complete_async(self, prompt, instruction=None, on_chunk=None):
                try:
                    await on_chunk("partial response long enough to flush the text cleaner")
                    await asyncio.Event().wait()
                finally:
                    stopped.set()

        store = ResponseStore()
        self.addCleanup(store.close)
        app = create_app(settings=ServerSettings(), provider=PendingProvider(), response_store=store)
        body = json.dumps({"model":"kingogpt","input":"hello","stream":True}).encode()
        received = []

        async def receive():
            return {"type":"http.request","body":body,"more_body":False}

        async def send(message):
            received.append(message.get("body", b""))
            if b"partial response" in message.get("body", b""):
                raise OSError("disconnected")

        scope = {"type":"http","asgi":{"version":"3.0","spec_version":"2.4"},
                 "method":"POST","path":"/v1/responses","raw_path":b"/v1/responses",
                 "root_path":"","query_string":b"","scheme":"http","http_version":"1.1",
                 "headers":[(b"content-type",b"application/json")],"server":("test",80),"client":("test",1)}
        with self.assertRaises(ClientDisconnect):
            await asyncio.wait_for(app(scope, receive, send), 2)
        await asyncio.wait_for(stopped.wait(), 1)
        emitted = [json.loads(line[6:]) for chunk in received for line in chunk.decode().splitlines() if line.startswith('data: ')]
        with self.assertRaises(ResponseNotFound):
            store.get(_response_owner(None), emitted[0]['response']['id'])
