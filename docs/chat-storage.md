# Stored Chat Completions

Chat requests with `store: true` persist after successful generation. Omitted,
null and false values do not open storage. This corrects an earlier behavior
where `store: true` was accepted but the returned completion could not be retrieved.
Storage lives in the API server, without a Hermes dependency or agent loop.

```python
completion = client.chat.completions.create(
    model="kingogpt",
    messages=[{"role": "user", "content": "Describe a blue heron."}],
    store=True,
    metadata={"project": "field-survey"},
)
saved = client.chat.completions.retrieve(completion.id)
client.chat.completions.update(completion.id, metadata={"project": "reviewed"})
messages = list(client.chat.completions.messages.list(completion.id, limit=1))
client.chat.completions.delete(completion.id)
```

The [official Chat lifecycle](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/retrieve)
is exposed through GET/POST/DELETE `/v1/chat/completions/{id}`, GET
`/v1/chat/completions`, and GET `/v1/chat/completions/{id}/messages`.
Only metadata may be updated. A null update clears it. Metadata allows up to
16 string pairs, 64-character keys and 512-character values.

Lists use `after`, `limit` (1–100, default20) and `order` (asc/desc, defaultasc).
Completion lists also support `model` and `metadata[key]=value` filters. SDK
automatic pagination works. Insertion order resolves equal-second timestamps;
metadata changes do not reorder records or extend retention. Cursor lookup is
scoped to the caller. The [messages endpoint](https://developers.openai.com/api/reference/resources/chat/subresources/completions/subresources/messages/methods/list)
returns original input messages with stable IDs, not the generated answer, which
is already in the completion's choices. Multipart input appears in content_parts.

Streams persist under the same ID and creation timestamp used by their chunks.
The write completes before a successful finish reason is emitted. Model failure,
cancelled generation and failed validation do not create stored completions.
Storage errors produce a failure rather than claiming persistence. A disconnect
during an already-completed database commit is not a transactional delete request.

Chat records use the existing SQLite store and retention configuration
(`KINGOGPT_RESPONSE_STORE`, `KINGOGPT_RESPONSE_RETENTION_SECONDS`, default30days),
with a distinct caller-hash namespace from Responses. Neither endpoint can read
the other's objects. New files are private; expiry/deletion use the same secure
deletion and cleanup policy as Responses. Captured image bytes replace remote
URLs in saved input messages, so later retrieval cannot depend on an expiring or
changed source. Requests using `store=false` need no writable database.

This is local retention, not upstream OpenAI storage or model-training consent.
Chat storage does not implement previous_response_id; use Responses for linked
server-side continuation. Unsupported output audio, prediction, web-search
options and service-tier selection are rejected explicitly rather than ignored.
