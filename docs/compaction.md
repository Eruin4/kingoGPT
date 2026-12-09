# Standalone Responses compaction

`POST /v1/responses/compact` accepts the supported Responses input window and
returns `object: "response.compaction"`, a compacted `output` window and `usage`.
The ordinary OpenAI Python SDK calls this endpoint directly:

```python
compacted = client.responses.compact(model="kingogpt", input=history)
response = client.responses.create(
    model="kingogpt",
    input=[*compacted.output, {"role": "user", "content": "Continue the task."}],
    store=False,
)
```

Keep the returned window's data and order intact and append new items. It contains the original
system, developer and user input records followed by one opaque `compaction`
item. The encrypted checkpoint binds those records in order to the caller's
bearer identity, public model alias and issuing server key. Editing, dropping,
reordering or combining returned windows fails before inference. The compaction
object ID is not a stored Response ID; use its output as the new input window.
To compact an existing stored Response, supply its `previous_response_id` to
`responses.compact` and optionally append new input there.

Continuing an authorized stored response by ID can use a different gateway model
alias. The gateway validates inherited checkpoints and reissues them for the
requested alias while preserving their summaries and retained context. The
original stored response keeps its own checkpoint. Replay via an explicit
`input` window still requires the alias that issued that window.

## Explicit trigger in Responses

Append `{"type":"compaction_trigger"}` as the last input item in
`POST /v1/responses`. The gateway returns a Response whose output is one
encrypted `compaction` item. Replay that item as the first input of a new
request, or use the stored Response ID as `previous_response_id`.

The summary uses the current reasoning effort and the gateway's internal
summary schema. To carry forward a setting from a `configuration_update`,
repeat it after the checkpoint and before the next user message. Redeclare
any tools introduced through earlier `additional_tools` items. The checkpoint
retains the call ledger, pending operation identities and retained messages.

The trigger works in foreground, streaming and background Responses. Use
explicit input or `previous_response_id` when triggering compaction. Mutable
Conversations keep their own item history. The summary request counts against
the native context limit using its own prompt and schema. The checkpoint has a
separate size limit that includes any retained attachment bytes.
[OpenAI explicit compaction guide](https://developers.openai.com/api/docs/guides/compaction)

## Automatic compaction during a follow-up

Enable compaction in a normal Responses request to summarize older text history
and answer the latest turn in one call.

```python
response = client.responses.create(
    model="kingogpt",
    previous_response_id=last_response.id,
    input="Continue using the decisions we already made.",
    context_management=[{"type": "compaction", "compact_threshold": 25000}],
)
```

The threshold uses the gateway's rendered text estimate of four characters per
token. It defaults to 25,000 and accepts integers of at least 1,000. The
gateway also tries to compact eligible history if the normal prompt exceeds the
native UTF-16 limit. It keeps the latest user message and its following items
verbatim, along with earlier user and application instructions, configuration
updates, and tool declarations needed after the checkpoint. When the full
prompt exceeds the limit and earlier-history compaction leaves too little room
for a checkpoint, the gateway can also summarize text from completed caller
tool results in the latest turn. The answer receives a marked summary, the
original call IDs and the attachment bytes. Stored input-item retrieval still
returns the original tool output. The retained turn, instructions, and summary
must fit in the native context together.

When caller tools are active, an exact-copy reference can select the original
result by call ID, text part index and JSON path. The request that compacts the
result uses the original input already supplied. A stored response lets later
turns resolve the same reference through an encrypted link to its input item.
The link survives repeated automatic compaction and works until the source
response is deleted or expires. The model receives the compacted display and
the available reference identifiers. [Exact tool result text](native-tool-result-text.md)

Automatic compaction also works with file and image inputs. The summary pass
receives earlier transcript text and attachment labels, including the text from
older tool results that also contain attachments. The answer receives that
summary and the actual attachment bytes. Exact-copy references can still select
the original tool text by its original part index.
Checkpoints for stateless and stored Response chains embed the snapshots, which
count toward the checkpoint's 2 MiB limit. Named Conversation checkpoints
reference the existing item snapshots. Both forms preserve attachment bytes
after an upload is deleted or a URL expires.

When compaction reduces the prompt, the first output item is an encrypted
checkpoint followed by the usual answer or tool calls. For stored continuation,
pass the new response ID as `previous_response_id`. For stateless continuation,
append the entire output to your history, or start the next input array with
the checkpoint and the rest of that response's output. Usage includes the
summary and answer passes. Streaming Responses emit the completed checkpoint
first. Plain-text replies stream as they arrive when prose regeneration is
disabled. Tool decisions and structured answers are validated before emission.
Automatic compaction summarizes older assistant or tool history and uses the
gateway's own summary state.
[OpenAI Responses context management](https://developers.openai.com/api/docs/guides/compaction#server-side-compaction)

Add `context_management` to a request with `conversation` to use the same
automatic compaction. The gateway stores a Conversation-scoped checkpoint
alongside the complete item history and reuses it on later opted-in turns.
Conversation item reads still return the original transcript. Deleting an item
invalidates the checkpoint. [Conversation compaction](conversations.md#automatic-compaction)

### Summarize earlier user text

For sessions dominated by pasted text, enable the KingoGPT extension
`summarize_user_history: true` in the compaction entry.

```python
response = client.responses.create(
    model="kingogpt",
    previous_response_id=last_response.id,
    input="Use the earlier evidence to check the current result.",
    context_management=[{"type": "compaction", "summarize_user_history": True}],
)
```

When compaction runs, older user text is represented by the summary. The
latest user message, system and developer instructions, and attachment byte
snapshots carry into the answer. Large older messages can be summarized in
batches. Earlier wording may be omitted from the summary.

Linked Responses continue from the compacted checkpoint. The original text
remains available in the stored input items of the response that produced it
while that record is retained. Named Conversations keep their full items and
use those items again when requested with the ordinary compaction policy.

The CLI enables this mode with `--compact-user-history`. It also accepts that
flag with `--brief` to summarize a longer session for a fresh chat.

## SDK JSON persistence

The SDK's default `model_dump_json()` output can be saved and replayed directly:

```python
import json

saved = json.loads(compacted.model_dump_json())
response = client.responses.create(
    model="kingogpt",
    input=[*saved["output"], {"role": "user", "content": "Continue the task."}],
    store=False,
)
```

No caller-side removal of SDK fields is required. Checkpoint validation treats
null message `phase`, null content `annotations`/`logprobs`, and null `text` on
image/file parts as equivalent to omission. This rule applies only to those
known metadata locations. Text, roles, IDs, status, attachments, non-null metadata
and nulls inside actual data remain bound to the checkpoint. Stored continuation,
streaming and repeated compaction accept the same serialized window.

New checkpoints bind both the exact window and this metadata-equivalent form.
Older checkpoints remain valid with their exact original window. Default SDK
serialization also works for an older checkpoint when removing only those added
null fields reproduces its original exact window. An older checkpoint that
already contained some explicit null fields can be ambiguous after additional
SDK defaults are inserted; use its original canonical window to compact once
before saving a default SDK dump. The server does not guess which fields existed
in an older signed window.

Some SDK output type declarations model retained user/input-text items as
assistant/output-text items. Serialization may warn, and strict SDK model
revalidation can reject that shape. Raw JSON replay and ordinary SDK requests
preserve the actual roles and content; do not rewrite them to satisfy those
declarations.

## Context and operations

The gateway asks the native model for a validated factual text summary. It
retains actual pending function/custom calls, their original IDs, scope and raw
arguments/input, historical refusal records, and loaded tool declarations/search
state separately from that summary. It remembers consumed IDs even when completed
call/result bodies have been summarized. A duplicate result or a reused call ID
therefore remains invalid after compaction. Normal synchronous pending calls
still need their actual results before a later `responses.create`; async calls
can remain pending while independent work continues. No client function or job
is executed by the compaction endpoint.

For history that exceeds one summary request, the gateway can process complete
messages in chronological text batches. Each later batch receives the previous
summary as quoted data. Oversized tool results and assistant replies that can
be summarized are sent as numbered literal fragments. When an explicit
compaction request includes attachments, a final pass inspects them and merges
the observations with the text checkpoint. Usage estimates include all passes.
Retained user and application text and historical refusal records still need
room in the model context.

Python SDK call objects that serialize the reserved-word field as `async_`
are normalized to the wire field `async` on input. Both spellings require actual
booleans; conflicting values are rejected. Public stored calls use `async`.

Explicit system/developer input messages retain their role and content. The
request-level `instructions` field guides only the current compaction pass and
does not become a persistent application instruction. The source roles and
attachments are quoted conversation data during summarization. The summary is
background assistant context on subsequent inference.

Supported images, documents, public URLs and uploaded file IDs use the existing
media validation and native inspection path. Accepted retained media are byte
snapshots, so a later request can use the canonical window after its original
upload is deleted. Media require a configured media-capable native mode and keep
the existing request byte/count/type limits.

The returned explicit window can be used by foreground, streaming,
stored-continuation and background Responses. Mutable Conversations use their
own checkpoints through automatic compaction. Hermes owns its context
compressor, sessions, memory and tools.

## Checkpoint storage and keys

Checkpoint state is encrypted and authenticated using Fernet from `cryptography`.
The returned token carries its summary and operation ledger; compaction does not
create a conversation or stored Response. Ordinary later `store` behavior is
unchanged, and public input-item retrieval retains the opaque item rather than
revealing its private summary or ledger.

For a persistent Response store, the key is created lazily as
`<response-store-path>.compaction.key`, privately with mode0600. Atomic publication
lets multiple workers use one complete key. `KINGOGPT_COMPACTION_KEY_FILE` can
select a separate stable private path. An in-memory Response store without that
override uses a process-local key. Keep the issuing key available across restarts
and include it in private deployment backups. Workers cache their loaded key;
restart all workers when rotating or removing it. After that restart, tokens
issued under the previous key are invalid. The token has no additional expiration while its key and bearer
identity remain available. Key storage failures return503; missing, foreign,
altered or invalid checkpoints return400 without token/key details.

This is gateway-owned encrypted text-summary state, not native OpenAI hidden
reasoning or an interchangeable OpenAI ciphertext. Model metadata reports
`responses_compaction.implementation: gateway_encrypted_text_summary` and the
available compaction modes. Native service retention remains
independent of this local checkpoint mechanism.

## Limits and accounting

The full source window and its summarization framing must fit the configured
native request limit. There is no silent input truncation. A checkpoint token is
limited to2MiB and its generated summary to12,000 Unicode characters. Retaining
all caller controls, media and pending work can limit the possible reduction;
small inputs need not become smaller. Summarization can lose or misinterpret
facts; the encrypted protocol ledger does not make the model's prose infallible.

Usage is the existing marked estimate for the actual native compaction pass.
It counts the private summary completion, rather than encrypted token length.
Hidden/cache/reasoning/media accounting and actual native cost remain unreported.
Sampling, reasoning, service-tier and unsupported cache controls retain their
existing explicit validation. `prompt_cache_key` remains a compatibility hint.

The [official standalone guide](https://developers.openai.com/api/docs/guides/compaction)
describes the canonical-window workflow. The [async tool guide](https://developers.openai.com/api/docs/guides/async-tool-calling)
describes application-owned jobs and original-call-ID result delivery.
