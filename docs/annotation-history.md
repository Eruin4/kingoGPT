# Responses annotation history

Responses assistant output-text history can retain caller-supplied annotations.
They must be arrays of JSON objects containing valid Unicode. The gateway keeps
them with each original content part through request validation, stored input,
Conversations, linked response context, streaming and native prompt delivery.
Annotations are accepted on Responses assistant text parts, rather than user
input parts or Chat Completions content parts.

Both ordinary conversation and caller-tool decision prompts use the existing
literal text framing for annotated messages. This preserves each part's exact
whitespace and text alongside its metadata; offsets continue to address that
part instead of a joined display string. Empty annotation arrays preserve the
existing ordinary text rendering. URL/file identifiers remain metadata and do
not trigger downloads, file resolution or caller operations.

`kingogpt.annotation_history` in model metadata advertises this history path.
It does not claim that the upstream emits structured annotations or native
OpenAI web-search call items. Generated gateway output remains unannotated unless
an independently supported upstream path actually supplies that metadata; the
gateway does not infer citations from Markdown links.

In an authenticated Playground experiment on 2026-10-22, enabling the website's
`web_search_preview` flag produced an answer matching a separately fetched
official Python download page. The control said live lookup was unavailable.
Both streams exposed only text and ordinary completion metadata; no structured
search actions, sources or annotations were observed. This scoped observation
does not establish the OpenAI web-search output contract, search budget control
or universal behavior of other native routes. This release retains the explicit
unsupported-tool behavior for that API surface.

Official contract references: [web-search citations](https://developers.openai.com/api/docs/guides/tools-web-search)
and [Responses annotation stream events](https://developers.openai.com/api/reference/resources/responses/streaming-events).

On2026-10-23, additional owned native requests were read through HTTP EOF. Search
preview, status-enabled, requested nonstream generation, JSON Accept negotiation
and requested sources/budget variants exposed no structured search actions,
sources, citations or usage records. No events or text followed the first native
completion flag. This closes the specific concern that the reader's early
completion break hid trailing search metadata in these cases.

The native API accepted a nonnumeric max_tool_calls request, while it rejected
an invalid known sse_status_enabled boolean with a typed400error. Correct budget
validation/enforcement and source records remain unestablished. Matching a
separately fetched official page is evidence of answer freshness, not an observed
tool action, call count or full search contract. A published schema/HTTP200 alone
does not establish support, and no search-call events are synthesized from prose.
