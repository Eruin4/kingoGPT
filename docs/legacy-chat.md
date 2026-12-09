# Deprecated Chat function compatibility

Chat Completions accepts the official deprecated `functions` and `function_call`
request fields, assistant `function_call` history and named `role: function`
results. They use the existing validated caller-tool decision pipeline. The API
server never executes those functions; the calling application selects a choice,
executes the function and supplies its actual result before continuing.

The response uses `message.function_call` or `delta.function_call` with name and
arguments and `finish_reason: function_call`. Modern tools keep `tool_calls`.
Each legacy choice contains at most one function call, including with `n>1`.
Choice indices, streaming usage/obfuscation, storage, deadline and disconnect
semantics remain shared with modern Chat.

The legacy default is auto with a function catalog and none without one. Explicit
none disables callable definitions; a named choice must name a declared function.
Omitted function parameters define an empty argument object; additional arguments
are rejected and enter the existing bounded repair path. Modern tool definitions
and legacy function definitions/choice controls cannot be combined in one request.
Invalid definitions and errors use the caller's `functions`/`function_call` paths.
Functions and function_call are Chat fields and are rejected on Responses.

Legacy history can be followed by modern tool definitions and modern output,
supporting migration of existing conversations. Each legacy result must match
the preceding unresolved function by name. Unmatched/duplicate/skipped results
fail before inference. Private deterministic IDs connect normalized legacy pairs
and avoid every modern history ID, including later ones. They do not enter public
legacy output or saved original messages. Function-result null is empty text in
native context and remains null in stored original input. Caller dictionaries,
literal arguments, Unicode, whitespace and stored history are preserved.

Chat also accepts `logprobs: false` and `logit_bias: {}` as disabled/no-op options.
All choices still return `logprobs: null`. Actual token log probabilities and
nonempty logit bias remain unsupported and return an explicit parameter error;
false/empty options do not establish native logits, sampling control or metering.
Responses does not define these Chat fields and continues to reject them.

The current Python documentation renders both nullable values and some omitted
members as Optional. The TypeScript reference and installed SDK3.31 TypedDict
distinguish them: `stream_options` itself is nullable, whereas its
include_usage/include_obfuscation members are optional booleans. Their explicit
null remains invalid. No nested-null default was invented from that rendering.

Official references actually fetched on 2026-10-23:

- [Chat creation, Python](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)
- [Chat creation, TypeScript](https://developers.openai.com/api/reference/typescript/resources/chat/subresources/completions/methods/create)
- [Responses creation](https://developers.openai.com/api/reference/python/resources/responses/methods/create)

Raw public documents and the native before/after controls remain in the external
task evidence. Native requested GPT5.2, original Hermes SDK and client loop stay
unchanged. The adapter is an API compatibility layer, not another agent runtime.
