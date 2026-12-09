# Streaming options

Chat Completions and Responses accept `stream_options.include_obfuscation` as a
boolean when `stream:true`. It defaults to true. Set it to false to omit random
padding. Chat also supports `include_usage:true`: ordinary chunks carry null
usage, then a final empty-choices chunk carries the request's estimated usage.
Options of the wrong type and options supplied without streaming return400.
Null/omitted stream_options leaves streaming defaults in place.

After 15 seconds without sending data, live streams send a `: keepalive` SSE
comment. This also applies to an idle connection following a background
response. Comments carry no event sequence number and are generated at delivery,
so replay cursors still count only response events. The upstream request deadline
continues to apply. [SSE keepalive guidance](https://html.spec.whatwg.org/multipage/server-sent-events.html#authoring-notes)

Responses background replay accepts the separate `include_obfuscation` boolean
query parameter with `stream:true`, independently of the original create option.
`starting_after` keeps its sequence-number meaning. Authorization, response/item
identities, cancellation, replay eligibility and deletion semantics are unchanged.

Padding is a top-level `obfuscation` string on Chat chunks and Responses delta
events. It never enters model prompts, output text, tool arguments, input history,
stored Response payloads or usage counts. Background transport events retain
their padding for stable default replay; opt-out removes just that transport
field. Legacy unpadded events can still replay. Transport storage limits include
actual padded event bytes.

The gateway normalizes each padded UTF-8 JSON data object to a 256-byte bucket
with 8–263 random URL-safe ASCII characters. Lifecycle/error/terminal Responses
events and Chat errors/[DONE] are not padded. This is gateway wire behavior, not
a native KingoGPT feature or an assertion of the exact OpenAI padding algorithm.
Bucket/timing/compression side-channel equivalence has not been established.

The contract follows the official references for
[Chat creation](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[Responses creation](https://developers.openai.com/api/reference/resources/responses/methods/create) and
[Responses retrieval](https://developers.openai.com/api/reference/resources/responses/methods/retrieve).
Those references describe default padding/opt-out but do not specify its byte
bucket algorithm. The gateway still reports estimated usage and emulated calling.
