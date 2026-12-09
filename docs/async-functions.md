# Async caller functions

The Responses API accepts boolean `async` on function definitions. Returned
`function_call` items for async functions carry `async: true`. A response may
contain these calls followed by an assistant message that answers independent
parts of the request. The application executes the calls and returns actual
`function_call_output` items using their original `call_id`.

```python
from concurrent.futures import ThreadPoolExecutor

tool = {
    "type": "function", "name": "lookup", "async": True,
    "parameters": {
        "type": "object", "properties": {"key": {"type": "string"}},
        "required": ["key"], "additionalProperties": False,
    },
}
with ThreadPoolExecutor() as pool:
    first = client.responses.create(
        model="kingogpt", tools=[tool],
        input="Look up sample and independently calculate 6*7.",
    )
    call = next(item for item in first.output if item.type == "function_call")
    # lookup_json runs in this application and returns a serialized result.
    job = pool.submit(lookup_json, call.arguments)
    independent = client.responses.create(
        model="kingogpt", tools=[tool], previous_response_id=first.id,
        input="While that lookup is pending, calculate 9*9 without calling again.",
    )
    final = client.responses.create(
        model="kingogpt", tools=[tool], previous_response_id=independent.id,
        input=[{"type": "function_call_output", "call_id": call.call_id,
                "output": job.result()}],
    )
```

Keep the latest response ID when adding results. Pending async calls and their
flags survive server restarts through the normal Responses store. Missing,
duplicate and sibling-branch call IDs fail before inference. Forks may each
resolve an inherited call. Synchronous calls must have actual results before
another inference; a mixed batch can leave only its async calls unresolved.
Async flags on result items are invalid: the flag belongs to the call.

This gateway emulates async function semantics with one validated decision per
model request. The whole decision, including all arguments and any independent
answer, is validated before any call is published. SSE then emits each call and
message with its own item ID and output index. Requested answer schemas also
apply to independent answer strings. Invalid arguments, synchronous calls mixed
with an independent answer, or a forbidden parallel batch publish no calls.

For caller functions there is no server-owned job registry, polling loop or execution, and
no early dispatch while the upstream model is still generating its decision.
This is not the native GPT-6 async generation mechanism or its latency behavior.
Model metadata reports `async_function_calling: emulated_buffered_decision`.
Normal tools can still be mixed with async tools, but the single decision cannot
compute arguments from results it has not received. Use another caller turn for
dependent work.

Chat Completions rejects these async extensions. [Custom tools](custom-tools.md)
follow the same pending-result rules in Responses, including eager
[namespace members](tool-namespaces.md).
Deferred functions and custom tools can be loaded through [tool search](tool-search.md);
loaded async definitions retain their async flag. Programmatic callers remain
unsupported and are rejected explicitly. An application can define an ordinary synchronous
`wait_for_tasks` function if it wants one; this API does not implement it as a
built-in tool. The original Hermes loop continues to execute its tools as before;
its Responses adapter preserves async metadata without adding a background task
scheduler.

In original Hermes Responses mode, ordered user items and delayed results survive
session resume. Pre-call pair repair and the compressor's pair-repair step leave
unresolved async calls pending, rather than inserting a fabricated result. Chat
role-alternation repair does not rewrite the stored Responses transcript. Actual
results retain their original call IDs through SQLite and session JSON replay.

Hermes's original context compressor also retains outstanding async call records,
their originating user-message group, and actual results belonging to a retained
call batch. A delayed result kept in recent history retains its earlier call even
when independent turns separate them. This selection preserves original protocol
records while allowing unrelated turns to be summarized; completed old operations
can leave the context on a later compression. It applies to Hermes's textual
session checkpoints, rather than the OpenAI API's opaque compaction mechanism.

The API's standalone [`responses.compact`](compaction.md) endpoint has its own
gateway-encrypted checkpoint contract and preserves pending and consumed IDs.
Hermes's textual context compressor remains caller-owned.

## Execution time and result arrival

A call ID identifies which operation produced a result. Message order records
when the application supplied it; neither attests when its physical read ran.
An older read can arrive after a later user request, while a previously launched
job can execute its read after that request. Keep these distinctions in the
application's job registry. Tool outputs may include actual observation timestamps
or source versions when the model needs that context. These are caller-supplied
data, not timestamps invented by the gateway.

The native model can still reuse an old observation for a current-value question,
even with those timestamps. Enforce execution and freshness requirements in the
application when they are mandatory. Preserving a delayed result through the API
and Hermes does not prove that the model selected the appropriate observation.

See the official [async tool calling guide](https://developers.openai.com/api/docs/guides/async-tool-calling).
