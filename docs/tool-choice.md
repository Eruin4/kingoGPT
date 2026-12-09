# Caller tool selection

Both APIs support `auto`, `none`, `required`, named function/custom choices and
`allowed_tools`. Selection is validated before remote downloads, file-reference
materialization, inference or background queuing. It constrains which caller
operations may be returned; it does not execute them.

Responses uses flat selectors:

```python
choice = {
    "type": "allowed_tools", "mode": "required",
    "tools": [
        {"type": "function", "name": "inspect"},
        {"type": "custom", "name": "emit"},
    ],
}
response = client.responses.create(
    model="kingogpt", input="Use an allowed operation.",
    tools=full_catalog, tool_choice=choice,
)
```

Chat uses its nested envelope and selector bodies:

```python
choice = {
    "type": "allowed_tools",
    "allowed_tools": {
        "mode": "required",
        "tools": [{"type": "function", "function": {"name": "inspect"}}],
    },
}
```

Selectors reference declared root tools by both name and kind.
Eager [namespace groups](tool-namespaces.md) use scalar auto/required/none. Supported references
contain only those fields. Namespace-qualified selectors, deferred/programmatic and hosted-tool
selectors remain unsupported. Malformed, undeclared or wrong-kind references
return HTTP 400, with an error parameter identifying the offending control.
The two APIs' envelopes cannot be interchanged.

## Counts and modes

- `auto` permits either an answer or calls from the selected set.
- `none` disables new caller calls for this response.
- `required` requires one or more calls from the selected set.
- A named function/custom choice requires exactly one call to that operation.
- An empty allowed set with `auto` is text-only. An empty `required` set is invalid.

`auto` leaves the decision to the model. Native guidance distinguishes optional
calls from required calls and asks for a direct finish when no outside action is
needed. This does not guarantee relevance or perfect instruction following. Use
`none`, or an empty automatic allowed set, when the application must disable new
caller operations. The gateway does not infer call authorization from user prose.

Allowed references are set membership: repeats do not duplicate the callable
definition, and original catalog order is retained. `parallel_tool_calls=false`
still prohibits a multi-call decision. A required set can return several
independent calls when parallel calls are allowed; a named choice cannot return
several copies of the same call.

All call names, argument schemas, custom inputs, counts and answer schemas are
validated before publication. Invalid model output can receive the existing
bounded repair attempts. Exhaustion produces failure without publishing any
calls, including in streaming mode.

## History, storage and implementation scope

The caller's original full catalog and choice are retained in Responses
metadata, storage and background replay. Historical calls and actual results
remain in context even when their tool is excluded from the new callable set.
Unresolved synchronous calls still require their matching results. A new
selection cannot erase pending work or authorize an orphan result.

The gateway renders the callable subset for its existing native decision
protocol. This can change the native prompt when a selection changes. Keeping
the public catalog unchanged does not establish native prefix-cache reuse,
constrained sampling or OpenAI-equivalent token usage. Model metadata identifies
this behavior as gateway subset validation.

Hermes's generic Responses adapter accepts Chat or Responses selector shapes,
including SDK selector objects, and emits the flat Responses shape. It preserves
mode, names, kinds, order and the original catalog without modifying the caller's
objects. Invalid controls raise before transport rather than disappearing.
The original tool registry and execution loop are unchanged.

The official [function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
and [Chat request reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
describe these public selection shapes.
