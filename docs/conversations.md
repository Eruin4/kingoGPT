# Conversations and item state

The API exposes caller-scoped durable conversations:

- `POST /v1/conversations`: optional metadata and up to20 initial items.
- `GET`, `POST`, `DELETE /v1/conversations/{id}`: retrieve, update metadata, delete.
- `POST`, `GET /v1/conversations/{id}/items`: append up to20 items or page them.
- `GET`, `DELETE /v1/conversations/{id}/items/{item_id}`: retrieve or remove an item.

Official Python SDK calls use these routes directly. Item deletion returns the
conversation object; conversation deletion returns `conversation.deleted`.
Items may be supported messages, function/custom calls and their typed results,
including namespace and async metadata. Built-in execution, reasoning/compaction
and other unsupported item kinds fail explicitly. This store runs neither
inference nor caller operations for CRUD.

## Responses integration

Pass `conversation="conv_..."` or `conversation={"id":"conv_..."}` to
`responses.create`. The conversation's current items precede the new input. A
completed response atomically appends only its new input and output items, with
stable IDs. The payload and stream creation/completion objects return the
conversation ID. `previous_response_id` cannot be combined with a conversation.
Request-level `instructions` do not become conversation items or carry to the
next request; explicit system/developer items do persist.

Conversation state is independent of response retrieval storage. `store=false`
still adds completed input/output to the requested conversation, while the
foreground Response itself remains non-retrievable. Deleting or expiring a stored
Response does not remove its already committed conversation items. Background
store=false uses the existing temporary Response polling retention separately.

Failed, cancelled or abandoned generations do not append their new input/output.
A foreground disconnect before generation finishes does not append either. A
completed transaction remains committed if delivery of its completion response
is lost; a disconnect is not proof that a completed write was rolled back. A background reader disconnect leaves its generation running as
before; successful completion commits once. Replayed events never append again.
The conversation update and background terminal event share a SQLite transaction.

Mutations use a context revision. If items change while another append/generation
is being prepared, its commit fails rather than overwriting a newer history.
Foreground requests return409 `conversation_conflict` (a stream emits an error
instead of completion); background generation becomes failed with a conflict
message. There is no automatic resubmission. Metadata-only updates do not change
context revision. A caller using streams should await successful completion when
it needs assurance that the associated conversation transaction committed.

The entire mutable call/result history is validated before inference, including
edits that removed an earlier call. Normal functions need actual results; async
calls follow the existing pending-result policy. Namespaced/custom calls retain
their kind, scope and exact raw input. No caller result is inferred or executed.

## Automatic compaction

Include `context_management=[{"type":"compaction"}]` on Responses calls
that use `conversation`. KingoGPT saves the encrypted checkpoint alongside
the original items and uses it on later opted-in calls, including after a
gateway restart. The checkpoint and the new Conversation items commit together.
This works with foreground, streaming and background Responses and with
`store=false`. [Compaction options](compaction.md#automatic-compaction-during-a-follow-up)

The Response contains the checkpoint when the gateway creates one. Conversation
item reads return the original input and output items. The checkpoint is scoped
to the Conversation, and the gateway invalidates it when an item is deleted.
Later turns can still use facts independently recorded in other items. Exact
references to compacted tool results use the corresponding original Conversation
items while they are available. Checkpoints reuse the attachment snapshots
already saved with the Conversation items, so the checkpoint size limit applies
to the encrypted summary and references. The usual attachment size limits still
apply. Calls omitting `context_management` use the full item history.

## Retention, references and media

Conversations and their items have no automatic30-day response expiry here.
Deleting a conversation leaves its items retained, matching the documented
Conversations deletion contract. Owner-scoped `item_reference` inputs can reuse
those items in a new conversation or Responses input. The reference type may be
omitted/null when only the ID is supplied, as allowed by the SDK. Completed stored
Response output IDs can also be referenced. Unknown/foreign IDs return404.
References to arbitrary legacy Response input items are not established.

Removing an item from a conversation removes that membership. Its conversation
item payload is removed when no other conversation includes it; independently
stored Response snapshots remain independent. To remove all local conversation
item payloads, delete its items before deleting the conversation. Orphan items
left by an earlier conversation deletion can be referenced into a new conversation
and individually removed. This concerns gateway-local state, not native service
retention.

Media are accepted using the existing supported inline/URL/upload-ID forms.
Accepted CRUD media are validated/materialized and stored as byte snapshots;
this lets later inference retain original bytes after upload deletion or URL
changes. Existing pinned public-address/TLS/proxy, MIME and size protections apply.
Image URLs are included on item reads only when
`include=["message.input_image.image_url"]` is requested. The private inference
context always uses the stored full snapshot. Other include values are explicitly
unsupported. File/document processing limits remain in [file inputs](file-inputs.md).

Limits: up to10,000 items and64MB of serialized items per conversation,32MB per
item; item batch writes are atomic. Model prompt/media limits still apply to
inference and do not silently truncate stored history. Metadata supports16string
pairs (64-character keys,512-character values). This gateway's metadata updates
merge supplied keys, remove empty-string values and clear on null; this explicit
policy does not establish every undocumented provider update edge case.

Authorization and bearer-hash owner isolation apply to every conversation/item
route and reference lookup. State uses the same private SQLite file and secure
delete policy as Responses, with independent conversation/item retention.

The native website does not supply these API conversation IDs. Native calls
receive the validated effective transcript through the existing instruction and
media transport; no native room ID, cache, sampling or token accounting control
is inferred. Hermes retains its original explicit transcript and execution loop;
this API does not switch it to implicit server-side sessions.

Contract sources: installed official SDK Conversations/Items/Response types and
[conversation state](https://developers.openai.com/api/docs/guides/conversation-state),
[conversation deletion](https://developers.openai.com/api/reference/python/resources/conversations/methods/delete)
and [item deletion](https://developers.openai.com/api/reference/python/resources/conversations/subresources/items/methods/delete).
