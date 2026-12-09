# KingoGPT and Hermes responsibilities

Architecture established 2026-10-20; verification status updated 2026-10-28.
This supersedes the historical integration handoff.

```mermaid
flowchart LR
    User --> Hermes[Hermes: conversation, memory, skills and scheduling]
    Hermes --> Native[Hermes native file, terminal and other tools]
    Native --> Hermes
    Hermes -->|OpenAI HTTP request| API[KingoGPT API server]
    API -->|Authenticated HTTP and SSE| Web[KingoGPT web service]
    Web --> API
    API -->|Text or validated function calls| Hermes
```

KingoGPT owns authentication, upstream transport, API validation, function-call
translation and output-format validation. It never executes client functions,
caller-supplied host commands, file edits or scheduled tasks. Fixed FFmpeg audio
conversion is media processing within the inference API. The packaged standalone agent loop
and timetable module have been removed. The optional session CLI is a gateway
client that submits prompts and collects Responses.

Hermes owns its original agent loop, native tools, approvals, context compression,
sessions, memory, messaging and cron. It consumes KingoGPT through the existing
custom OpenAI provider. No KingoGPT Python installation is required in Hermes.
The optional legacy workspace plugin retains its tool names and journal paths
for existing sessions, but its operation code now lives in Hermes under
`plugins/workspace_runtime/`. It contains no second inference loop.

## API compatibility

| Surface | Behavior |
| --- | --- |
| Chat Completions and Responses | Text and inline image inputs; explicit history or stored Responses continuation |
| Function calls | Validated names and argument schemas; caller executes operations |
| Custom tools | Exact string inputs; bounded Lark/Rust regex validation after generation; caller executes operations |
| Tool selection | Typed allowed subsets and auto/required modes; forced named choices require exactly one validated call |
| Function history | Matched call/result IDs; complete Chat result batches; Responses pending calls across stored turns |
| Additional tool definitions | Ordered developer input items load validated caller definitions; immutable schemas and durable history; caller executes operations |
| Hosted tool search | Loads a selected subset of declared deferred schemas, emits null-ID server search pairs, and returns actual caller operations; no caller executor |
| Responses function results | Text/image content arrays; image bytes stay associated with their caller result and persist with stored input history |
| File inputs | Inline user PDFs in Chat; inline/public-URL PDF, DOCX, XLSX, PPTX and UTF-8 text/code/CSV in Responses user/tool content; native hosted inspection and byte snapshots |
| Files API | Caller-scoped user_data uploads, metadata/content, paging, optional expiry/deletion and reusable document/image IDs |
| Multiple function calls | Independent operation decisions; rejected when parallel calls are disabled |
| JSON and JSON Schema | Prompted generation, bounded repair and validation before successful delivery |
| Streaming | Immediate text deltas; JSON/tool decisions and native-analysis image answers buffered until validated |
| Application instructions | Native text field; native image instructions in playground_vision mode; legacy image route remains selectable |
| Context overflow | HTTP 400, `context_length_exceeded`, before starting a stream |
| Errors | Credential-safe errors, request IDs, rate-limit and timeout codes |
| Cancellation | Close upstream HTTP; stop only real observed threads on normal chat, never Playground's synthetic IDs |
| Stop sequences | Gateway matching for Chat text; cancels active streams; excludes matched text; incompatible with functions/schema output |
| Usage | Explicitly identified estimates; observed native streams contained no token accounting |
| Refusal history | Responses assistant refusal parts and Chat assistant refusal fields or single refusal content parts retained as prior-message data; no prose-based native refusal classification |
| Images | Inline base64 or public HTTP(S) URLs, uploaded through the observed native files route; 16 images / 20 MB per request |
| Remote image downloads | Validated public DNS/IPs, manual redirects, verified origin/proxy TLS, request-wide byte/time bounds and stored byte snapshots |
| Audio endpoints | Native speech generation and transcription; binary speech formats and JSON/text transcripts; [contract](audio.md) |
| Inline Chat audio, sampling, reasoning and token controls | Currently rejected explicitly |
| Stored Responses and `previous_response_id` | Local durable snapshots, continuation, retrieval, deletion and paginated input items |
| Standalone Responses compaction | Gateway-encrypted native text summary and pending/consumed call ledger; canonical foreground/stored/stream/background replay; [contract](compaction.md) |
| Stored Chat Completions | Opt-in local persistence, retrieval/listing, metadata updates/deletion, paginated input messages |
| Background Responses | Queued/running polling, cancellation and temporary store=false state; caller functions still run in the application |
| Stored-stream replay | Background responses created with stream=true retain sequence cursors across reconnects/restarts |
| Conversations API | Durable caller-scoped items, CRUD, references and atomic completed-response integration; [contract](conversations.md) |

Image inputs follow the official [image input shapes](https://developers.openai.com/api/docs/guides/images-vision). Image detail hints are accepted; the native upstream controls preprocessing.
The [image input guide](image-inputs.md) describes URL policy and limits.

The gateway does not claim native constrained decoding or complete OpenAI
platform parity. Its reported `kingogpt` model metadata distinguishes emulated
features and the 150,000 UTF-16-unit query limit.
Stored response context is assembled by the API server and sent as a new native
query. It does not add an agent loop or reuse a native chat thread. See
[Responses storage](responses-storage.md) for instruction scope and retention.

Contracts were checked against official [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
and [structured output](https://developers.openai.com/api/docs/guides/structured-outputs) documentation.

## Hermes configuration and verification

Use `provider: custom`, `model: kingogpt`, and the server's `/v1` base URL.
Keep Hermes's native platform toolsets (`hermes-cli`, `hermes-discord`,
`hermes-cron`) enabled. The former workspace-only tool selection is unnecessary.
Gateway framing and tool catalogs consume part of the upstream character budget,
so production retains Hermes's existing 64K model setting and starts compression
at 20%, with eight recent messages protected. A standard context-overflow error
also activates Hermes's existing recovery path.

`scripts/kingogpt_native_probe.py` in Hermes runs a real read/edit/command/readback
workflow in a disposable workspace and independently checks the resulting file.
It supports any compatible endpoint and imports no KingoGPT implementation.
SDK tests in this repository exercise an external client agent; that test caller
is not part of the server package.

The iCampus integration remains owned by Hermes. Its daily script, state and
08:00 Asia/Seoul cron schedule are independent of the server package.

## Deployment

Install the server in its own Python environment. Configure credentials privately
and run `kingogpt-openai-server` or its existing systemd service. Hermes runs from
its own repository and environment. Pin each messaging service's `HERMES_HOME`
to its intended profile, rather than inheriting an unrelated shell/test profile.

Current site findings and the changes they justify are recorded in
[upstream analysis](upstream-analysis-20261020.md).

## Verification status

The server's unit and SDK suite covers native transport, caller tools and state
lifecycle. A wheel matching the current server sources also passes API checks in a separate environment without
Hermes or the OpenAI SDK installed. Its entry points contain no standalone agent.
Literal HTML comments inside validated function arguments and final-answer JSON
strings are preserved; native metadata is removed only outside the document.
Live official-SDK checks also cover persisted Responses continuation, streaming,
function-result delivery, input-item pagination and deletion. Stored responses
remain usable after restarting the validation server, and the same create/
continue/retrieve/delete flow passes against the deployed service. Inline
image/schema requests still pass with the corrected structured-output framing.
Public-URL Chat/streamed Responses image analysis and stored image continuation
also pass. The isolated wheel performs image
downloads and restores image context without Hermes or the OpenAI SDK installed.
The original Hermes vision tool still passes through its existing pipeline.

The native Playground route now passes eight real SDK text/role/streaming
checks, the original Hermes edit/command workflow, context compaction with fact
retention, and a real official Agents SDK function loop. System/developer text
is sent through the separate native instruction field. Ordinary responses keep
model-produced whitespace and literal comments. The selected `playground_vision`
mode also delivers native image instructions and hosted inspection, buffering
its validated final reply. Seven actual SDK image cases pass on an independent
wheel and production, including strict JSON, literal strings in both APIs and
streams, and stored image continuation through a caller-executed function. The
legacy chat/file route remains available; its instruction limitations are recorded
in [text and instruction delivery](text-fidelity.md). The original Hermes vision
tool also passes through the new mode, without a KingoGPT Python dependency.

Hermes's focused native-tool, workspace, compression, auxiliary-control and
gateway checks pass. Live checks exercise native file edits and commands,
context compaction, the original vision tool, SDK image inputs and the iCampus
checklist. The October 28 default Hermes regression run through
`scripts/run_tests.sh` on the current source passed 22,119 tests and 40 subtests,
with 87 skipped. Optional test dependencies were installed in the
isolated test environment, not in the production environment. The KingoGPT
0.53.0 source and independently installed wheel each passed 950 tests. These
results do not establish complete OpenAI feature parity; the unsupported
surfaces above remain explicit limitations.

The [original-goal audit](goal-audit-20261028.md) maps each requested outcome to
its evidence and records the remaining compatibility requirements.

Responses eager tool namespaces preserve separate group/name identity through
validation, typed history, streaming and durable replay. See
[namespace contract](tool-namespaces.md) for selector and executor boundaries.

[Conversations](conversations.md) persist mutable caller-owned item state alongside
immutable Response snapshots. Successful generation commits new input/output once;
optimistic context revisions prevent overwriting concurrent history mutations.

Authentication renewal is a runtime dependency, separate from inference payload
validation. Each environment needs the Chromium revision matching its installed
Playwright. Independent validation uses its own browser profile; it must not
upgrade the production profile. Typed server credential-renewal failures return
sanitized503 `upstream_authentication_error` rather than caller-auth401 or generic502.
