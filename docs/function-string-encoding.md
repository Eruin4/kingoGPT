# Native function-string encoding

Public Chat/Responses function calls still carry ordinary JSON arguments. No
caller API, tool schema, handler, session format or registry extension is needed.
The following representation belongs only to the native generation protocol.

Since 0.27, a model decision can encode an exact string separately from its
parameter object:

```json
{
  "operation": "op_1",
  "parameters": {"marker": null, "count": 42},
  "parameter_text_parts": [
    {"path": ["marker"], "parts": [{"codepoint": 92}, "t", {"codepoint": 9}]}
  ]
}
```

The resulting marker has Unicode scalars 92, 116 and 9: a literal backslash,
the letter t and a real tab. The model supplies every piece. Nothing is inferred
from the user prompt, schema defaults or grammar. The complete resulting object
passes the original caller JSON Schema before it can become a public call.

Each path addresses an existing null slot using exact object keys and zero-based
array indices. Objects/arrays are not created, values are not overwritten, and
paths are never interpreted as file paths or expressions. Literal keys containing
slashes, tildes or reserved-looking names remain data. Duplicate or invalid paths,
non-scalar codepoints, malformed parts and ambiguous populated slots fail closed.
Wrapped native tool calls retain outer or nested text metadata; specifying the
same encoding in both locations fails instead of silently dropping one copy.
Decoding is atomic and never mutates earlier arguments or conversation history.

Each operation permits at most 256 descriptors, 64 path components per descriptor,
and 262,144 aggregate UTF-8 text bytes and string/scalar pieces. Empty strings are
supported. These bounds apply to this optional private encoding; legacy JSON
arguments retain their existing behavior. Native custom tools continue to use
their separate input/input_parts contract. Search parameters use the same JSON
encoding and still pass their original schema/catalog checks.

Only decoded ordinary JSON appears in calls, streams, stored Responses and
Conversation history. Invalid partial arguments are never published. Existing
repair attempts, request timeout, namespace/async identity and caller-only
execution remain unchanged. Actual tools execute in the caller, including its
own validation and error-result loop.

This representation preserves supplied pieces; it cannot ensure that the model
chooses the intended pieces or reads an image correctly. A type-only string
schema does not establish equality to requested text. Such semantic failures
remain visible to the calling application's checks and tool results.

For explicit native image/document analysis with caller functions, native
inspection precedes the final operation decision. The final decision's tools:[]
field does not disable already-enabled native visual inspection. Caller functions
still execute only in the caller; this instruction enables no native execution
for ordinary text requests. The default upstream mode is unchanged.
