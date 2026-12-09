# KingoGPT upstream analysis, 2026-10-20

## Revalidation, 2026-10-28

Fresh HTTPS reads returned the same build ID and the same app, build-manifest
and query-client hashes as October 26. The authenticated native Playground
request schema still equals the October 23 capture. Its properties remain
`app_type`, `description`, `device_type`, `files`, `instruction`, `llms`, `name`,
`on_abort`, `queries`, `sse_status_enabled`, `tools` and `users_id`.
This check found no new mapping for sampling, reasoning effort or output-token
controls in that observed contract. It started no inference and preserved the
production token cache. Unobserved private backend capabilities remain unknown.

A separate authenticated read of the documented log-history route used only an
earlier synthetic generation's known thread and log IDs. Both its default query
and an explicit `o200k_base` encoder returned the same single matching record,
with no metering fields. The deprecated debug-log GET returned no data before a
25-second read timeout. Native accounting remains unverified, and unobserved
backend capabilities remain unknown. See [usage provenance](usage.md).

## Fresh controls and metering check, 2026-10-26

Fresh HTTPS reads returned the same build ID, app, build-manifest and query-client
hashes. An additional 30 declared JavaScript dependencies across the chat, AI-tool
and API-key views were inspected as data, without executing downloaded code.
The only `top_p` substring outside the query builder belonged to the unrelated
syntax-highlighter token `top_padding`. The observed Playground request still
supplies only provider/model/deployment selectors, instructions, text/files and
its existing built-in-tool switches. No verified sampling, reasoning-effort,
output-token or cache-control mapping was found in this scoped inspection.

The authenticated native Swagger Playground request schema is exactly equal to
the October 23 capture. The unfiltered model catalog still returns 9 records, while
the UI's `usageScope:AI_TOOL` query returns none. Its GPT-5.2 model-level reasoning
flag is false and its resource-level flag true; these are catalog metadata, not
evidence that a caller can select reasoning effort or attest engine behavior.

The current account role-usage response has `enabled=false` and null used/max
credit, usage-rate and reset fields. It establishes neither measured per-response
tokens/cost nor free, zero or unlimited usage. These reads started no inference,
changed no account settings and created no API keys. Existing unsupported-control
errors and estimated/unreported metering remain appropriate; HTTP acceptance of
an unknown parameter must not be represented as enforcement. This does not prove
that every private backend capability is absent.

The request-schema and asset observations are deployment/account-specific.
Raw account payloads and provenance manifests remain private research artifacts.

The 2026-10-24 [native file lifecycle investigation](native-file-lifecycle.md)
revalidated the same live build and three asset hashes. It distinguishes native
upload UUIDs, archive association IDs, signed-URL validity and soft thread
deletion. Native attachment expiry and physical deletion remain unverified;
local Files API deletion must not be treated as proof of upstream erasure.

The live [KingoGPT website](https://kingogpt.skku.edu/) and its public Next.js
assets were fetched and examined. Build ID: `deznAsajYjJTwd-t8jhRP`.
The investigation retained an asset manifest with hashes and authenticated probe
summaries locally; credentials and account response bodies were not published.

## Observed contracts

- The browser posts JSON to `/v2/athena/chats/m1/queries` and consumes SSE.
  Inputs include user/room/thread identifiers, scenario, text, model selection,
  optional files and filters. Model selection uses provider, model and deployment
  fields; the observed UI does not expose OpenAI sampling or reasoning controls.
- SSE documents carry reply deltas, status events, thread/log identifiers,
  completion state and finish reason. Status messages are not assistant text.
- The UI aborts the streaming request and posts the specific thread to
  `/v2/athena/chats/m1/queries/stop` when stopping generation.
- Runtime configuration sets `API_KEY_USAGE` to `false`. The authenticated
  `/v2/datahub/user-api-keys` query returned no keys, and the accessible API-agent
  catalog returned no agents. No public/native OpenAI endpoint was established
  for this account. No API key was created or permission changed.
- The model-catalog query used by the UI for `AI_TOOL` scope returned no entries
  for this account. This does not establish that all other model scopes are empty.
- The upstream text validator was previously reproduced rejecting queries over
  150,000 JavaScript UTF-16 units. The gateway now checks the fully rendered query,
  including instructions, tool catalogs and conversation framing.
- The site also exposes file-upload and agent/project routes. Their presence
  alone does not prove vision, audio, arbitrary model selection, or native external
  function calling. Those capabilities have not been advertised as supported.

The key query implementation is in
[`7585-a2c25c9bab783233.js`](https://kingogpt.skku.edu/_next/static/chunks/7585-a2c25c9bab783233.js).
The [public build manifest](https://kingogpt.skku.edu/_next/static/deznAsajYjJTwd-t8jhRP/_buildManifest.js)
identifies the UI routes and their dependencies. Assets are observations of this
deployment, not a stable upstream API specification.

## Improvements implemented from the evidence

The gateway uses direct authenticated HTTP/SSE for inference. Browser automation
is retained only as an authentication fallback. It does not scrape rendered chat
text or launch a browser for ordinary requests.

Cancellation now sends the native stop request after observing the current
request's thread ID. The cleanup has a two-second bound and preserves the original
cancellation if cleanup fails. It never stops a cached thread. A live generation
was cancelled after its first text, and the native stop request succeeded.

Queries receive a standard context-length error before HTTP streaming starts.
Large user text is rendered once in function-call prompts, and JSON schemas and
history use compact serialization without dropping source fields. This reduces
overhead while preserving the original conversation and schema.

JSON Schema output is implemented as validated generation and repair because
native constrained decoding was not established. Function calls remain validated
decisions for the caller, not server-side operation execution. Both distinctions
are reported in API model metadata and documentation.

## Revalidation

After a site deployment changes, compare the build ID and public query/stop
implementation, then repeat isolated text, SSE, function-call, JSON-schema and
cancellation probes. Do not infer support solely from an accepted unknown field:
the upstream may ignore it. Validate returned behavior before enabling a feature.

## Image behavior verified later in the investigation

A harmless PNG fixture containing the text MAGPIE 3826, two red circles and a blue
triangle was uploaded through the observed files route. The query returned the
correct text, count and shape. The upload returned `files` entries with `id` and
`name`; those entries are sent in the native query's `files` field.

An OpenAI SDK Chat Completions request with an inline image data URL and a
Pydantic JSON Schema then passed through the new gateway attachment translation
and produced all three correct fields. This establishes an image-input path,
not merely a UI affordance. Ordinary image bytes are not embedded in the rendered
text prompt and the server does not execute image contents.

Normal and explicit custom `reply_style_prompt` values both produced additional
headings/emoji on a plain-text exact-output probe. No production style override
was enabled. Validated structured output is the reliable machine-readable path.

## Structured-output transport failure and correction

A live official-SDK Responses request using a strict three-field survey schema
failed on all three attempts. Captured native replies were the JSON string
`failed to execute '@list_sort' argument is not array`, rather than a model answer.
A direct comparison with the same question and a non-strict schema succeeded;
the rendered prompt differed only by `additionalProperties: false`. This shows
a native workflow interaction with strict output, not a local validation or
Responses storage failure. It does not establish how the private workflow is
implemented.

A controlled probe kept the original strict answer schema and nested it inside
a separate transport object with an empty `tools` array. The native query then
returned the correct species, habitat and count. Structured text requests now
use that transport framing, with a random per-request field distinguishing it
from the caller's own JSON fields. The gateway removes only its own wrapper,
then validates the caller's original schema. Function decisions retain their
existing protocol. Literal strings and user fields named `tools` are preserved.
No caller schema is weakened and the server still executes no client function.

## Remote image inputs

The native files/query contract also supports images downloaded by the gateway
from public HTTP(S) URLs. Actual SDK Chat and streamed Responses calls correctly
identified the Python wordmark, blue/yellow symbol and logo type from a public
image URL. Stored continuation used a captured copy of the same image bytes.
The source URL and its query are not passed as model text. The original Hermes
vision tool continues to work through its own existing URL-to-inline pipeline.

## Normal-chat text and role limitations

The successful structured-object transport does not generalize automatically to
ordinary text. Three controlled native probes used a tools-empty transport with
a string payload. Two exact/literal-output requests were refused with explanations
that the service required Markdown headings and emojis. A serialized system/user
conflict instead produced the user's conflicting answer in formatted prose.
None returned the requested transport object. No ordinary-text protocol change
was deployed on this evidence. True client role delivery and native output-style
controls needed further investigation; local schema tests could not prove them.

## Native Playground instructions and literal text

Further tracing of frontend module 15752 found its `_o` export posting to
`/chats/m1/queries/playgrounds`. The request carries `instruction`, an empty
native `tools` array and a model configuration, without room/scenario/profile
filters. Its upload uses the same files route. Real requests returned exact
plain text and preserved leading spaces, a newline and a literal HTML comment.
A higher-priority native instruction also won over a conflicting user request.
Native instruction lengths of 8,152 and 70,052 characters were accepted and
produced the required answer without truncation.

This established a better text route than the normal chat workflow. The gateway
now delivers client system/developer content through that field and preserves
ordinary response bytes and immediate stream deltas. Text JSON output succeeds
directly; the old transport wrapper remains only on the normal chat route.
Native external-function tool passthrough did not yield usable function-call
fields, so the validated caller-executed decision protocol is retained.

Ordinary image metadata was not a vision input on Playground. Enabling its code
interpreter could read the uploaded file but emitted code and prose. That mode
is not enabled by the server; image requests retain the proven normal chat/file
route. Its instruction-priority boundary remains explicit in model metadata.

All observed Playground streams reported thread/log IDs of 1. The gateway treats
them as placeholders and never sends a normal-chat stop request for them. Actual
cancellation closed HTTP and propagated cancellation with zero native stop
calls. No token-usage fields were present in the observed Playground events.
Standard authenticated schema-discovery endpoints returned 404.

The native route passed eight real SDK instruction/literal/stream cases, a
strict-schema formatting-conflict case, a caller-executed Agents SDK function
loop, original Hermes file/command operations and context compression with fact
retention. The full 291-item iCampus briefing also completed in an isolated
profile. No account instruction, permission or native resource configuration
was changed. Details and remaining limits are in [text fidelity](text-fidelity.md).

## Normal-chat instruction field control

The normal chat endpoint accepts an `instruction` field at the HTTP layer, but
behavioral controls do not establish effective delivery. With a valid room ID,
all four control/probe requests returned HTTP 200. The text-only conflict still
followed the user rather than the native instruction. An image control read
MAGPIE 3826, two red circles and the blue triangle correctly; the same attachment
with a JSON-format instruction plus conflicting user request returned decorated
prose instead of JSON. The native field is therefore not enabled as a remedy
for image instruction priority. Initial probes without a required room ID
returned HTTP 500, so those were corrected before drawing this conclusion.

A search of the retained frontend assets found no actual temperature,
output-token, reasoning or response-format request fields. A `top_p` substring
was part of an unrelated syntax-highlighting token. This does not prove that no
private backend supports such options; it leaves no verified public contract.
Text stop matching is implemented locally and explicitly identified as gateway
behavior, rather than forwarding an unknown field and claiming native support.

## Output-token limit controls

A controlled native Playground comparison requested twenty English number
words. Baseline, top-level `max_output_tokens: 4`, and model-config
`max_completion_tokens: 4` all returned the identical complete twenty-word
sequence with natural `stop` completion. HTTP 200 did not mean these fields
were enforced. This establishes that those tested placements cannot be forwarded
as a working limit; it does not prove that every private backend option is absent.

The [official token-counting guide](https://developers.openai.com/api/docs/guides/token-counting)
also states that output limits include non-visible generation tokens. Truncating
the visible text with a local tokenizer cannot establish equivalent control.
The gateway therefore still rejects these options and identifies the exact
parameter with code `unsupported_parameter`. Native token accounting remains
unavailable; token usage continues to be reported as an estimate.


## Native image instruction path and final-answer boundary

The frontend also posts multipart text/files/model configuration to
`/assistants/m1/runs`. Selected-model and omitted-model probes both returned
HTTP200/status events without any answer. A read-only room catalog check found
five accessible rooms with PRIVATE/RAG service types, whereas the frontend's
Assistant route is selected only for FILE_SEARCH/CODE_INTERPRETER service types.
No such room is accessible. The blank path is not enabled as an inference route.
Catalog-listed gpt-4.1 hallucinated the image facts on Playground, and gpt-5 was
rejected there; neither was adopted as a substitute.

Further Playground code-interpreter probes did read the fixture accurately and
obeyed a higher-priority native instruction. The backend still rendered Python
inspection fences before its final JSON even when told not to show code. These
chunks all had replies.type=text, so a channel-type filter cannot distinguish
them. A JSON-string transport introduced double escaping on a literal that the
ordinary text path returned correctly. That failed protocol remains recorded.

A per-request final-answer delimiter instead passed all four raw controls:
actual image facts against a conflicting user request, exact whitespace/comments,
Unicode/code fences, and a schema-validated client function decision. The gateway
now supports this as playground_vision mode. It accepts only a bounded leading
native Python-fence prelude followed by one exact request-specific answer frame.
It never executes the code or searches arbitrary prose for a JSON object. The
payload is not JSON-decoded a second time; existing schema/function validation
still applies. Image streams are buffered until this validation succeeds.

An installed-wheel server without Hermes or the OpenAI SDK passed seven actual
SDK cases, covering image instruction/schema, streaming schema, literal values
across both APIs/stream modes, and stored image continuation with a caller-executed
function. The same seven cases passed in production0.8.0, with test records
deleted. Original Hermes vision also correctly identified the public Python logo
and blue/yellow colors through its unchanged pipeline. Production selects the
new mode via a separate local environment selector; package default auto retains
the legacy image route for compatibility. The hosted inspection can add latency;
no native token budget or billing usage is claimed.

A separate production text-only sample omitted two requested trailing spaces.
That result was retained, not trimmed or retested away. The non-image streaming
path is unchanged by this mode; deterministic API/SDK transport regressions
preserve the exact supplied characters in both modes. This remains contrary
model-level fidelity evidence and does not establish perfect instruction following.

## 0.11 document transport findings

The observed file-upload and Playground hosted-inspection contract also accepts
documents. Synthetic native probes read a CSV's actual values and sum, a DOCX's
paragraphs and a two-page raster PDF's headings/colored shapes. The PDF-only
sample misread several heading characters: its emitted inspection code cropped
the rendered page before OCR and omitted part of the heading. A subsequent mixed
PDF/CSV request read the same source facts correctly. Both results remain in the
evidence; no perfect OCR claim follows from the latter success.

The DOCX sample returned its source phrase with the original final period. Its
initial assertion had expected that phrase without the period, so that script
failure is distinguished from an actual reading failure.

Version0.11 adds API-side document validation, ordered attachment translation,
public URL byte snapshots and native inspection instructions to read complete
relevant pages/rows. It does not run a local document agent, execute file contents
or replace a PDF with a truncated text excerpt. It uses the existing hosted
inspection path, shared limits, cancellation, framing and caller-result protocol.
Original caller filenames are quoted transcript data mapped to generated native
filenames. No native file-ID storage, spreadsheet augmentation, token budget or
document token usage has been inferred from HTTP acceptance.

Live SDK evidence separately covers inline Chat PDF, original Hermes user-file
conversion, actual caller-returned CSV/DOCX/public-PDF inputs, streamed schema
facts, stored byte hashes and continuation across a real process restart. The
installed independent wheel has no Hermes or OpenAI SDK dependency. See
[file inputs](file-inputs.md) for supported formats and unresolved limits.

## Fresh public client recheck during async function work

At 2026-10-20 07:06 UTC, fresh unauthenticated HTTPS requests returned the same
landing-page build ID and the same SHA-256 for the query client chunk 7585 as
the archived source. That chunk still contains no `max_output_tokens`,
`max_completion_tokens`, `max_tokens`, `maxTokens`, `temperature`, `top_p` or
`reasoning_effort` fields. This is a scoped public client observation, not proof
that every private backend rejects those controls. Earlier live token-limit
probes remain the behavioral evidence; no new native control was inferred.

The new [async function semantics](async-functions.md) use the existing caller
decision protocol. No native asynchronous external-function route was discovered.
The returned async call and independent answer are validated together before
delivery; the calling application runs the job. A live SDK probe kept a caller
job blocked across a real API process restart, received a second independent
answer, then supplied and verified the actual late result. This validates state
and caller semantics, not early native dispatch or GPT-6 model equivalence.

## 0.14 Office document transport

The public upload client chunk
[`683-defc887f6ae08a74.js`](https://kingogpt.skku.edu/_next/static/chunks/683-defc887f6ae08a74.js)
lists XLSX and PPTX extensions. A fresh HTTPS fetch matched its archived SHA-256.
That source observation was followed by actual upload/Playground inspection:
the same hosted interpreter read two workbook sheets, cached values and a
formula string, plus three slides, body text and a slide table. Higher-priority
application instructions continued to win over conflicting user text.

The first mixed probe confused the archive identifier with a neighboring numeric
value. The failed raw response is retained. An otherwise identical probe naming
the exact sheet/cell addresses passed all expected fields. This supports transport
and the tested inspection behavior; it does not establish perfect spreadsheet
reasoning or OpenAI's spreadsheet augmentation. Embedded slide-image rendering
and legacy Office formats are not established.

The gateway accepts these files as Responses input documents and caller-result
parts. It identifies the actual OOXML package from bounded ZIP/content-type
metadata and checks the caller MIME/extension against it. Document bodies remain
opaque locally and go to the same native hosted inspection route as DOCX/PDF.
No openpyxl, python-pptx, Office renderer or document-execution dependency was
added to the server or Hermes; fixture-authoring libraries live in a separate
test environment. See [document inputs](file-inputs.md) for explicit archive and
native interpretation limits.

## Native usage recheck after Office transport

A fresh authenticated Playground text request returned the requested literal
`WREN`. Its response headers and every decoded native event were inspected for
token/usage/quota/budget fields. None appeared. The observed document schema still
contained text, placeholder thread/log IDs, timestamps, finish reason and stream
completion only. This is scoped to that request and route; it does not establish
that no other private backend has accounting data.

The public query client continues to select provider/model/deployment rather
than supplying verified generation-token or sampling controls. The public build
manifest exposes no separate model-settings/usage route. Existing unsuccessful
native limit probes remain the behavioral evidence; unsupported controls were
not enabled by guessing additional payload keys. Gateway usage remains estimated,
and no real native accounting or generation budget is claimed.

Separate actual OpenAI SDK usage-shape tests exposed a Hermes normalization bug:
Chat reasoning details were read from the Responses field name, and decoded JSON
usage was treated as an attribute object. Hermes now preserves these counters at
its generic usage boundary. This corrects client accounting when a provider
reports counters; it does not create native KingoGPT usage data or change the
server's inference protocol.

## Custom caller input: grammar definitions versus generated data

The selected transport now carries custom caller operations through its existing
validated decision protocol. Actual SDK probes exercise Lark multiplication,
byte-exact code input with whitespace/Unicode/literal comments, detached custom
streaming, and an actual caller result containing an uploaded image. The known
code fixture runs only in the test caller after exact equality is checked; the
gateway does not evaluate it. Native image facts and a caller-generated nonce
survive stored custom result history, upload deletion and a real API restart.

The first Chat regex probe failed all three bounded validation attempts. A fresh
direct native diagnostic showed the model copying the entire serialized format
description into its input string. The grammar itself correctly rejected it.
The catalog had presented the format object next to the requested input, leaving
their roles ambiguous. It now separately identifies the grammar source and asks
for data matching that grammar. An identical regex/request diagnostic then
returned `6 * 7`; complete SDK Chat/Responses continuation also passes. The
failed response and original prompt remain preserved; no output extraction,
whitespace trimming or weaker regex was used to obtain success.

The [custom-tool contract](custom-tools.md) uses bounded LLGuidance parsing after
generation, not native constrained sampling. This work establishes neither
native custom-tool registration nor native output-token/sampling/accounting
controls. The original native limit and usage findings still apply.

## Caller selection and optional operation guidance (0.17.1)

A fresh public landing/query-client fetch on 2026-10-20 still exposes build
`deznAsajYjJTwd-t8jhRP` and the previously archived query asset hash. It supplies
no newly verified native function-call, generation-budget or sampling control.
Caller selection therefore remains gateway validation over the existing native
decision protocol. The selected subset changes the rendered catalog; retaining
the original API request metadata does not establish native prompt-cache reuse.

An actual production 0.17 request allowed one optional `calculate` operation
while asking the model to answer `FROST` without tools. It instead selected
`calculate(value=0)`. That call was inside the allowed set, so it was a task
relevance failure rather than a whitelist escape. The failed response is retained.
General native and decision instructions now distinguish optional AUTO calls
from required/named calls, discourage invented arguments and allow completion
when no outside operation is needed. Three bounded final-wheel copies of that
logical request returned the requested answer without calls. A separate native
priority case still called `calculate(value=42)` when application instructions
required it despite the conflicting user no-call request.

These finite observations establish an improvement in the exercised cases, not
a general no-call guarantee. No prose-matching bypass or literal-output rewrite
was added. AUTO still permits selected calls; explicit `none` or an empty AUTO
allowed set disables new caller operations. Named selection validates exactly
one call before publication; required subsets validate one or more. See
[tool selection](tool-choice.md) for API shapes and explicit unsupported cases.

## Eager namespace identity over native decisions (0.18)

Official SDK namespace definitions group function/custom tools and expose
namespace separately from name in call items. This does not demonstrate native
KingoGPT registration or discovery. Eager namespace members are instead rendered
as distinct existing operation IDs with their group descriptions. Schema/grammar
validation and history mapping use exact group/name identity, preserving the
original nested public catalog.

A live native probe declares a root `lookup` plus `vision.lookup`,
`ledger.lookup`, `writer.lookup` and an unrelated `archive.lookup`. The actual
image observation selects vision; its caller computes42 and adds a random nonce;
ledger records that actual result; writer emits the requested exact custom input.
The same typed raw input/call IDs survive a real isolated API restart, detached
background completion and cursor replay. Original image facts and actual caller
results survive final stored continuation; the canonical Hermes transport also
preserves grouped history for an explicit stateless continuation.

Only the probe caller performs the whitelisted local calculations. KingoGPT
remains an inference API and never executes those caller operations. Hermes's
native registry has no namespace or freeform executor binding; its original loop
returns an admission error rather than treating provider scope or raw custom
input as an unqualified JSON operation. The actual canonical transport required
an additional correction: it had discarded custom/async/scope fields after the
lower-level adapter retained them. Controlled full-agent tests now exercise that
transport, serialization, admission and second-request replay together. Earlier
adapter-only tests did not establish preservation through that extra layer.

## API-owned conversation state and authentication renewal (0.19)

Conversations are gateway-owned durable item state over the existing native
transcript/instruction/media transport. Earlier native captures contained
placeholder thread IDs; those observations do not supply OpenAI conversation
IDs or prove native durable context/cache support. The API stores accepted
snapshots, validates the effective transcript, and atomically adds new input and
output after successful completion. No second agent loop or caller executor is
introduced. Retention and conflict behavior are explicit in
[Conversations](conversations.md).

Actual final-wheel SDK checks upload an image, create a conversation snapshot,
delete the original upload, obtain actual image facts through a namespaced
caller function, and return a caller-computed42 plus nonce. A detached custom
background call commits once. After a real API process restart, IDs, raw input,
creation time, conversation items and cursor replay remain stable. Stored
Responses are then deleted; the next native turn still recovers the original
image and caller facts from conversation state alone. Conversation deletion
retains referenceable items, which are reattached and individually removed.
These are gateway-local state and tested native interpretation claims, not
native room registration or upstream deletion guarantees.

The first live attempt failed during credential renewal before inference.
Sanitized exception classes/frames identified an expired token and a missing
Chromium revision for the independent runtime's Playwright1.64. The existing
production1.62 browser was installed. Installing the matching validation browser
and verifying an isolated local blank-page launch resolved runtime readiness;
the validation browser profile is now separate from production to avoid a newer
browser upgrading the production profile. Configured production authentication
renewal also succeeded, reporting only expiry/readiness metadata. Subsequent native proof used the freshly renewed token. Production login and
independent-runtime browser launch are separately scoped evidence. No credentials
or token values were exposed and no production dependency upgrade was needed.

Typed capture/missing/expired/corrupt-token failures now map to sanitized503
`upstream_authentication_error`, matching the existing server-authentication
failure category. They no longer appear as unexplained502 request failures.
This classification does not infer a new refresh endpoint or native generation
controls. Existing token/sampling/real usage findings remain unchanged.

## Request-level usage provenance and current SDK schemas (0.21)

A fresh authenticated Playground text generation on2026-10-21 completed with
WREN. Its entire SSE envelope was scanned recursively for token/usage/quota/
budget field names, and response header names were checked too. No candidate
metric fields or headers appeared. This is one observed text generation, not
proof that every native route lacks metrics. Private raw events and a field-path
report are retained separately; no inferred billing values were added.

The gateway now labels each new usage object as estimated and supplies its
character-based method, text-only scope and unreported detail list. Stored and
streamed/background usage preserve these extensions. Current SDK strict checks
also exposed missing required initial Response tool fields and the newer
input_tokens_details.cache_write_tokens detail; both are now supplied. Required
zero detail placeholders are explicitly unreported, not measured zeros.

Hermes independently recognizes the optional source extension, persists aggregate
origin and distinguishes provider-reported/estimated/mixed/unknown in its
displays. Current Responses cache-write counters are preserved without double
counting prompt totals; explicit zero wins over compatibility aliases. Controlled
fixtures verify arithmetic, while actual native workflows verify preservation.
Native token budgeting, sampling, reasoning and billable accounting remain
unestablished. See[usage provenance](usage.md) for the full contract and limits.

## Ordered caller tool declarations (0.23)

A fresh public recheck on2026-10-21 found the same landing build and query client
SHA256fb5fae95147a673825ca510ff395b1511da0924edc1a0803501a01117f9d41f7.
That client has no observed token-limit, sampling, reasoning-effort or
additional_tools field. This is scoped public client evidence; it does not
establish absence of all private backend capabilities. Earlier live native
control comparisons remain the behavioral evidence.

The official OpenAI [tool-search guide](https://developers.openai.com/api/docs/guides/tools-tool-search)
defines ordered developer additional_tools input items. These are implemented
as caller-owned declarations over the existing validated operation protocol,
not forwarded as an unverified native option. The declaration remains at its
actual transcript position instead of being collected into the earlier global
developer-instruction block. The API executes no caller function and creates
no new agent registry or tool loop. Schema immutability, early validation and
durable input/Conversation reconstruction use the existing catalog machinery.

## Hosted selection of declared schemas (0.24)

The official tool-search contract also defines server-executed search pairs with
null call IDs and selected paths. The gateway now resolves those paths only
against the caller's validated, already-declared deferred inventory. The native
model selects paths and then produces a validated caller operation using the
loaded definitions. The gateway does not execute that operation or query a new
caller registry. Search progress is monotonic and the whole workflow is bounded
by the existing request timeout. Input images/files retain their resolved bytes.
Native generation/token/sampling/accounting controls are unchanged. Reported
hosted usage aggregates text estimates across received native invocations and
repairs; it does not establish native token accounting or caching behavior.

## Literal custom inputs and private encoding (0.25)

Direct Playground traces of a previously failed custom input showed actual tabs
and line endings replaced with grammar/JSON escape syntax in model output.
Native event text and provider text matched; the bridge did not rewrite those
characters. Both the successful and failed caller fixtures were valid under
their unchanged complete grammars. Corrected encoding instructions alone passed
four of five comparison cases, as did the baseline; both failed the literal
backslash case. Numeric parser feedback alone also exhausted three attempts.

A private text/scalar-parts prototype then preserved that literal backslash case
in two attempts, and actual-control, non-singleton regex and recursive Lark cases
in one attempt each. This is a small sample subject to native model variability,
not a reliability guarantee. The server implements this lossless representation
over the existing decision protocol with unchanged complete grammar checks,
bounded repair attempts and deadline. Only model-provided parts are decoded;
caller operations still execute exclusively in the calling application.

The implemented source protocol passed the same four prior cases in three, one,
one and one attempts respectively. A fresh mixed-control holdout containing both
literal escape sequences and actual tab/LF/CRLF failed all three attempts. Those
failed candidates remain evidence of the native model's limitation; no target,
grammar or validation rule was relaxed, and no caller operation was executed.

LLGuidance's documented `validate_tokens`, `consume_tokens` and `compute_bitmask`
interfaces provide bounded private repair feedback using the existing byte
alphabet. Those bytes are not the native tokenizer and do not measure usage.
See the [LLGuidance API](https://github.com/guidance-ai/llguidance/blob/main/python/llguidance/_lib.pyi)
and [custom tool contract](custom-tools.md). Public schemas and native sampling,
token-budget, accounting and cache support remain unchanged.

## Bounded candidate-prefix feedback (0.25.1)

The mixed-control failure trace showed repairs regressing earlier correct input:
after fixing the literal backslash/t pair, a later candidate changed it back into
a backslash/tab pair. An isolated counterbalanced comparison added up to 256
Unicode scalars from the model candidate's grammar-valid prefix. Both baseline
and variant passed the old mixed case (two versus three attempts); a fresh case
passed the variant in two and exhausted three baseline attempts. These small
samples show variability and do not establish a reliability rate.

The implemented feedback only reproduces complete characters already supplied
by the model, starting at input byte zero. It marks samples that omit matched
bytes because of the scalar limit or a match ending within a multibyte character.
It never completes a character, infers input from a grammar, stitches a suffix
onto a previous prefix or treats grammatical validity as proof of caller intent.
The model must still return a whole independently validated decision/input.

Actual source-path tests passed the unchanged literal-backslash, prior failed
target, non-singleton regex and recursive Lark cases in one attempt each; the
previous mixed-control holdout passed in three and the fresh comparison case in
two. All used the same original targets/grammars, three-attempt bound and whole
request timeout. Native constrained sampling and deterministic success remain
unestablished.

Final-wheel SDK3.31 normal/stream tests also preserved the mixed-control input
and completed actual caller hashing plus a new-process session replay. The same
mixed-control fixture subsequently exhausted all three attempts in production,
whereas root/function and the other two custom fixtures succeeded. No hash or
tool result was fabricated for the failed case. Positive source/stage samples
therefore do not establish that this native escaping limitation has been fixed.

## Literal transcript framing (0.26)

An exact request reconstructed from that failed original-client session again
failed three native attempts. An isolated prompt variant rendered message strings
verbatim instead of adding another JSON string-escape layer, preserving roles,
order and metadata. That same request passed in one attempt. A counterbalanced
seven-case comparison then passed six baseline cases in thirteen total native
invocations and seven variant cases in eight, with unchanged targets/grammars.
The baseline failure combined literal escapes, actual controls, an astral symbol
and a combining character. This small comparison supports investigating the
representation; it does not establish a population reliability rate.

The source renderer retains a complete ordered message header and explicit paths
for each literal string, including typed text parts. Byte-counted content frames
copy text without trimming or normalization. Image/file parts and call/result
metadata retain their JSON structures; real nulls remain distinct from framing
placeholders. This also covers Responses' normal text-part arrays, which the
initial string-only prototype did not cover. No stored/public transcript changes.

The implemented source path, with no prompt/parser monkeypatch, passed all eight
native fixtures in one attempt each: the seven comparison targets and the old
mixed-control target through typed input_text parts. Existing complete grammar,
bounded repairs, caller-only execution and native control/accounting limits remain.

A separate typed text/image function-decision probe correctly returned the actual
image wordmark, circle count, polygon and fresh nonce, but copied a mixed-control
marker incorrectly. The schema required a string, not equality to that marker;
the call was schema-valid and the caller's stronger semantic check failed. The
failed probe is retained, no caller operation was executed, and its uploaded file
and response were deleted with 404 checks. Literal framing does not guarantee
that every schema-valid function argument matches the user's intent.

## Function strings and native media inspection (0.27)

Isolated comparisons kept the same image, public schema and requested marker.
In the default auto image path, both codec variants produced exact marker/image/
nonce values in one attempt; the baseline needed two attempts for the old case
and returned a wrong marker for a fresh case. Native output actually used the
parameter_text_parts fields in both variants. These are small samples, not a
reliability rate. A diagnostic initially assumed every image route used final
delimiter frames; source inspection established that auto uses native chat files,
while explicit playground_vision uses framed native analysis. The observations
remain separate by mode.

The explicit analysis route initially returned empty strings/zero for all image
facts despite schema-valid calls. Clarifying that native inspection must precede
the final caller decision, and that final tools:[] does not disable inspection,
yielded actual image facts in three of four comparison cases. The remaining
baseline case misidentified the polygon and marker. No caller operation executed
in these experiments; no image answers or argument values were filled by the
bridge.

The implemented decoder uses bounded explicit JSON paths to existing null slots
and only model-provided strings/Unicode scalars. Original whole-schema validation
still runs afterward. Four actual source-path probes used the new encoding in
both modes: three markers were exact and one auto marker was wrong; three image
fact sets were correct and one explicit-analysis response again used empty
strings/zero despite the inspection instruction. These
schema-valid semantic failures are retained. The feature preserves representation
and improves inspection guidance; it does not guarantee semantic correctness.

Final-wheel HTTP checks also used two newly rendered images with independent
random wordmarks, different circle counts and different polygons. These answers
were absent from the prompt/schema and withheld from caller error results. The
default auto route read its image correctly on the first call but needed actual
caller feedback to correct the marker. Explicit playground_vision returned the
other image's facts and marker correctly on its first call. Both completed real
caller recording, uploaded-file deletion, a new SDK process and background cursor
replay; the auto case also crossed a real stage restart/mode change. These are
holdout observations, not a deterministic vision guarantee.

A real caller FileNotFoundError was returned as a function result after a failed
local record write. The client repaired its own directory, the model retried, and
the client wrote exactly one validated record. Hash/nonce results and public JSON
arguments survived new-process continuation and stage restart. The API server
executed no caller operation. Original hosted and Chat Hermes loops still ran
their real file/terminal workflows; no client registry or dispatcher changed.

An initial SDK test incorrectly requested cursor replay for a foreground response
and received the gateway's documented400. Those failed test artifacts and actual
caller records remain separate. Corrected tests use the documented
[OpenAI background streaming pattern](https://developers.openai.com/api/docs/guides/background)
with background and stream enabled. No foreground cursor-parity claim is made.

The final 0.27 wheel and source each pass 634 tests (15 parameter-codec cases and
one media-instruction case added). Only the API server was deployed; the original
Hermes source, SDK, loop, registry and connected gateway process stayed unchanged.
Production uses its existing systemd native-vision override; auto remains the
base configuration default and the auto holdout is a separate stage observation.
Production caller validation completed a real failed write, actual directory
repair, one accepted record, new-process continuation, background cursor replay
and file/response deletion. Strict SDK 3.35.1 separately verified Conversation,
ordered declarations, actual sum/hash, background replay and deletion. All seven
captured successful production response IDs are 404 and absent from the store.

The actual October 22 08:00 iCampus cron completed at 08:01:52 Seoul with no
execution/delivery error, on API 0.26 before this deployment. It processed two
source-preserving batches and one final stage, keeping each request below the
native UTF-16 input bound. No manual cron invocation, status edit or test delivery
was used. This observation establishes that scheduled-run recovery, not a future
run guarantee for the newly deployed version. The full improvement goal remains
active; native controls, actual accounting/cache and broader API surfaces remain
unproven.

## Public streaming options and native refusals (0.28)

The current official Chat/Responses references include default stream padding,
create-time opt-out and a separate retrieval option. The former gateway rejected
create-time include_obfuscation and ignored the retrieval query. Version0.28
implements the public option with gateway UTF8 JSON bucket padding, without
altering native requests, caller arguments, output text or estimated usage.
See [streaming options](streaming-options.md) for the wire contract and limits.
The exact OpenAI padding algorithm/security equivalence is not established.

Source and independent wheel each pass646 tests. Actual strict SDK3.31 and isolated
SDK3.35.1 stage probes verify Chat option/usage shapes, real caller product42,
independent create/retrieve padding options, cursor/item identity and new-process
continuation after an actual stage restart. SDK3.35.1 Conversation/declaration/
custom-result replay also passes after that restart. Original hosted and Chat
Hermes file/terminal loops complete their original workflows; no client code or
registry changes were needed.

Two initial stage exact opaque-string Chat workflows fail their equality checks;
their first harness did not capture the actual returned text. A production opaque
string echo explicitly returns “I can’t comply with that request.” It remains a
failed workflow, even though subsequent instrumented stage cases pass. A focused
production Responses probe independently verifies options, actual caller product,
new-process results and cleanup; it does not replace the failed Chat case or
establish semantic reliability. No rejected model output was rewritten to match
the expected test value.

A separate initial harness compared high-level SDK stream helper events against
low-level replay. An offline reproduction confirms helper-added snapshot and
parsed_arguments fields. That failed workflow and its actual caller record are
retained; corrected wire probes compare low-level events in both directions.

Production migration additionally preserves a real unpadded0.27 background
response through deployment, then0.28 replays it with independent padding options
and continues its actual caller result. Actual HTTP SSE inspection confirms a
256-byte padded delta JSON object, opt-out removing only its transport field and
stable event/item sequence identities. Four captured production response IDs are
404/SQL0; stage API rows0 and temporary ports closed. Only the API service was
restarted; original Hermes SDK/source/history/config/gateway and cron remain.
Native generation controls/model fidelity, constrained sampling, actual token/
reasoning/accounting/cache support and broader API capabilities are still open.

## Native terminal metadata and original-client retry paths (0.29)

A freshOctober22 public landing/manifest/query-chunk fetch still has build
deznAsajYjJTwd-t8jhRP and query chunk SHA256
fb5fae95147a673825ca510ff395b1511da0924edc1a0803501a01117f9d41f7.
This checks the frontend assets, not the backend deployment or model policy.
Eight fixed-budget native comparisons preserve the same instruction and caller
values while comparing current role labels, raw user text and typed transcripts.
Two exact-string cases refuse (one raw-user case, one current-renderer case),
while both explicit role-priority controls pass. All eight native terminal
reasons are stop, with no authoritative refusal field. No refusal-format cause,
reliability rate or prompt-rendering fix is established; no format change ships.

The sync/async transports previously collapsed explicit native length and
content_filter terminal metadata into a generic backend error. They now retain
that metadata for public Chat finish reasons and Responses incomplete terminals.
Partial text is retained and stored with incomplete status, including background
replay and Conversation items; broken streams/timeouts remain errors. Native
refusal prose with stop stays ordinary completed text, without phrase heuristics.
Truncated private decisions/media frames never become caller operations. See
[incomplete responses](incomplete-responses.md) for the contract and limits.

Real TCP/strict originalSDK3.31 tests against explicitly controlled native terminal
fixtures exposed two original-client issues: the high-level SDK helper only
finalizes completed events, and Hermes treated valid incomplete output=[] as an
invalid response. The latter reproduced three duplicate requests before stopping.
Hermes now retains explicit terminals, accepts an empty incomplete terminal and
keeps incomplete message status when backfilling. Explicit content-filter results
stop without re-request or caller execution; original length policy is retained.
The corrected controlled probe observes exactly one gateway generation POST per
agent case, then retains incomplete Response/Conversation/cursor identity across
an actual stage restart and a new SDK process. These are controlled fixtures;
real native length/filter termination was not forced or observed.

All656 server source and independent-wheel tests pass. Scoped Hermes agent/run
tests pass4208 with9 skips and the previously recorded compressor test excluded;
41 focused terminal/transport checks and287 storage/session checks pass. Botocore
is supplied only by a private test overlay after an initial missing-optional-
dependency failure; production dependencies/SDK3.31 are unchanged. Real native
hosted and Chat original file/terminal loops pass separately; production hosted
loop/new-process resume and SDK3.35.1 Conversation/custom/result/replay pass.

API0.29 and the three client implementation files deploy independently; a planned
gateway handoff exits0 and reconnects Discord. Original registry/schema/defaults,
cron and811 historical full message rows are retained. Four captured successful
production Response IDs are404/SQL0; stage API rows0 and temporary ports closed.
The actualOct22 08:00 cron success remains evidence from0.26, not a0.29 run.
Native generation controls/model fidelity, constrained sampling, real accounting/
cache and broader API/native-tool capabilities still require work.
