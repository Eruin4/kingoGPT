# Multiple Chat Completion choices

Chat Completions accepts `n` from 1 to 128 (a gateway admission limit). Omission
and null select one. Integral JSON numbers retain their numeric meaning;
booleans, fractions, strings, zero and values above the limit fail before media,
inference or storage. Responses still rejects `n>1`.

Each choice makes an independent native request with the same input and normal
semaphore. Requests run sequentially; answers may coincide naturally. No choice
is produced by copying another. Tool decisions and repair state belong to their
own choice, and caller operations remain caller-owned. When choices use the same
attachment batch under the same native credential, they share one upload.
[Native attachment reuse](native-upload-reuse.md)

All choices share a completion ID and creation time. Streams retain distinct
choice indices, per-choice deltas and finish reasons, one final optional usage
chunk with `choices: []`, and one `[DONE]`. Both stream and nonstream store a
single complete record containing every choice and the original input. A failed
or disconnected request never stores a partial multi-choice record. Completed
stream deltas may already have been delivered before a later choice fails.

For `n>1`, all choices share `KINGOGPT_REQUEST_TIMEOUT`, including admission wait.
Disconnects cancel the active native HTTP request and prevent subsequent choices;
they do not release synchronous custom-provider slots before their worker exits.
The existing single-choice upstream deadlines remain unchanged.
Closing the HTTP request does not attest that the remote service stopped its
internal computation or billing.

Usage is still a Unicode-character estimate, not native metering or billing.
Prompt tokens estimate the shared input once; completion tokens sum the separate
estimate for each generated choice (after existing stop handling). Independent
native requests repeat input physically; the API does not assert native cache
reuse, tokenizer equivalence, hidden-token counts or provider charges. Existing
single-choice repair/regeneration accounting limitations also remain.

Official contract checked on 2026-10-23:
[Chat creation and streaming usage](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create).
The fetched Markdown reference is retained in the external task evidence.
