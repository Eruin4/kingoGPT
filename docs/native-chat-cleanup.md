# Native website chat cleanup

The gateway's synchronous and asynchronous providers request automatic cleanup
of each new native chat thread. After closing the upstream stream, they call
`DELETE /v2/datahub/chats/threads/{id}`, the same operation used by the website.
Successful, failed, incomplete and cancelled generations all attempt cleanup.
Unfinished generation is stopped first through the native stop endpoint.

Only a chat-route thread ID observed in the current stream is eligible. No
cached ID or existing conversation is swept. Playground and Playground vision
return placeholder IDs, so they never cause chat deletion. If the connection
fails before a real ID arrives, the gateway cannot identify a thread to delete.

Cleanup requests have two-second timeouts (the synchronous HTTP client applies
its connect/read timeout semantics); async cleanup is shielded from request
cancellation and bounded separately from generation. Failures emit a warning
containing only the exception class. They do not retry inference or replace a
successful answer or the original generation error. Failed deletes can leave
threads visible and require manual cleanup; there is no persistent retry queue.

The server enables `delete_after_use=True` on both transports. The synchronous
transport rejects that option with a supplied persistent `chat_thread_id`.
The standalone solver/client keeps its existing persistent-session behavior.
Local Responses, Conversations, Chat storage and reusable uploads are independent.

The [observed native lifecycle](native-file-lifecycle.md) establishes website
soft deletion, not physical erasure. Attachments may remain downloadable after
their chat thread is deleted.

## Opt-in thread reuse

Set `kingogpt_reuse_thread: true` on authenticated or loopback Chat Completions
requests to reuse short web conversations for text function-tool workflows.
Hermes can instead set `session_affinity_header: X-KingoGPT-Thread-Key` on
its KingoGPT provider route. A valid header opts into thread reuse and tool
result trimming unless explicitly disabled in the body. The local caller
still sends its authoritative full history. The opt-in path uses native Chat
for compatible text model selectors and keeps media on its existing route.
A link requires the exact prior
accepted history, the same calling owner, affinity key if present, and the
same model, tool schemas and options. Without an affinity key, a gateway-issued
tool-call ID establishes initial linkage.
Each link is consumed once. Rewinds, tool changes, compaction and concurrent
forks therefore cannot append to a different history's live thread.

The gateway includes the current user task and all its tool results with their
original call IDs. The native reply must echo the thread, match any room ID it reports,
echo a receipt from the first message and pass the ordinary decision validator.
Missing receipts, rejected or interrupted generations and changed contracts
retire the link. Recovery uses the ordinary full-history path. The gateway
rolls over at six generations or the cumulative text budget and deletes idle
threads after five minutes (with a periodic cleanup), on eviction or at graceful
shutdown. Native account and model configuration remain local to the gateway.

Usage counters continue to estimate the full logical context for caller-side
compression. Native inference and billing counters are unreported.
