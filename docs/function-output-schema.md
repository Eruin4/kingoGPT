# Function output schemas

A Responses function may include `output_schema`, a JSON Schema describing the
JSON value encoded in a future caller-supplied string result. The gateway keeps
this definition with the callable, includes it in the native model's operation
catalog, and retains the original definition in response metadata and stored
history. It does not invent or execute a tool result.

The same definition is preserved for eager functions, namespace members,
client or hosted tool search, and developer `additional_tools` items. Deferred
schemas are withheld from the model until their tools are loaded. Rediscovering
an identical schema is allowed; a different output schema for the same callable
is rejected as a conflicting definition. An omitted or null schema is
unspecified, while `{}` is an explicit schema.

Schemas must be JSON objects with valid JSON Schema syntax and local references.
A malformed schema is rejected at its definition before inference. This gateway
does not validate caller results against the declared output schema and does
not implement programmatic tool execution. Content-array function outputs are
not described by this string-output schema.

See the official [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
and [programmatic tool calling guide](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)
for the corresponding OpenAI API fields.
