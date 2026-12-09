# Responses storage and continuation

`POST /v1/responses` stores completed responses by default. Send
`previous_response_id` on the next request to continue from a stored response:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1")  # OPENAI_API_KEY supplies authentication
first = client.responses.create(
    model="kingogpt", input="The field survey observed 19 blue herons."
)
second = client.responses.create(
    model="kingogpt", previous_response_id=first.id,
    input="How many birds were observed?"
)
saved = client.responses.retrieve(second.id)
items = client.responses.input_items.list(second.id, order="asc", limit=20)
client.responses.delete(second.id)
```

The gateway reconstructs the parent context and starts a fresh native query.
It never executes client functions. A function-call response can be continued by
sending a `function_call_output` with the original `call_id`; the caller remains
responsible for executing that function. Tools and other generation settings
come from the new request.

Request-level `instructions` apply only to that response. They are not inherited
through `previous_response_id`. System and developer messages explicitly included
in `input` remain part of the history. Branches from the same parent are isolated;
deleting the parent does not remove existing descendants' context snapshots.

For foreground requests, `store: false` skips local response persistence. It can
be combined with a stored parent, but the new response ID cannot subsequently be
retrieved or continued. Background requests temporarily retain polling state
even with `store: false`, as described in the background policy below.
Complete input/output items can still be supplied explicitly for stateless use.
These operations cover local gateway records; native service retention is separate.

Remote image inputs are captured as data URLs containing the bytes actually
analyzed. Input-item listing returns those snapshots. Later turns therefore use
the original image even if its source URL expires or changes, and do not repeat
the remote download. The original image detail hint is retained.

## Endpoints

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/responses` | Create, optionally linking `previous_response_id`; `store` defaults to true |
| `GET /v1/responses/{id}` | Retrieve the response state, with the same output item IDs |
| `POST /v1/responses/{id}/cancel` | Cancel a background response; returns its terminal state |
| `DELETE /v1/responses/{id}` | Delete the local record; returns `response.deleted` |
| `GET /v1/responses/{id}/input_items` | List effective input history, excluding request-level instructions |

Input-item listing defaults to descending order and 20 items. `order=asc`,
`limit=1..100` and `after=<item-id>` support pagination. Prior response output
items retain their IDs when they become input to a descendant.

Missing, deleted, expired or inaccessible IDs return 404 for retrieval/deletion
and 400 with `previous_response_not_found` for continuation. Stored responses use
the same API authentication as generation. Requests using the same API key share
access to their records. The database stores a SHA-256 namespace rather than the
raw credential. Anonymous requests share an anonymous namespace.

Streaming responses are persisted before `response.completed` is emitted, and
retrieval returns that exact completed response. A failed or interrupted model
generation is not saved as a successful response. Storage failures return 503
with `response_storage_unavailable`, or an error event after streaming starts.

## Local storage

`KINGOGPT_RESPONSE_STORE` defaults to `state/responses.sqlite3`. New database
files have mode 0600. SQLite transactions protect concurrent reads and writes;
response state survives process restarts. `:memory:` selects process-local,
non-durable storage, also used by isolated test fixtures.

`KINGOGPT_RESPONSE_RETENTION_SECONDS` defaults to 2592000 (30 days), following the
documented [Responses retention model](https://developers.openai.com/api/docs/guides/conversation-state).
Expired records become unavailable at expiry. They are reclaimed on database
access and by a server cleanup task at least once per hour while running; a
stopped server reclaims them when it next starts. SQLite secure deletion clears
payloads from freed database pages. Each descendant has its own lifetime and
retains the context it used even if an ancestor expires earlier.

The [background policy](background-responses.md) adds queued/in-progress/terminal
state and retained event replay for background requests originally created with
`stream=true`. `store=false` background responses use temporary polling storage,
unlike stateless foreground requests. Only completed responses may be used as a
parent. The [Conversations API](conversations.md) provides independent mutable item
state. Foreground stored-stream replay remains unsupported. Full linked context still counts toward the native query limit;
it is never silently truncated.

The implementation follows the official [continuation semantics](https://developers.openai.com/api/reference/python/resources/responses/methods/retrieve),
[input-item pagination](https://developers.openai.com/api/reference/python/resources/responses/subresources/input_items/methods/list)
and [deletion shape](https://developers.openai.com/api/reference/resources/responses/methods/delete).
