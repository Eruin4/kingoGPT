# Responses caller namespaces

Responses accepts eagerly declared groups of function/custom caller tools:

```json
{
  "tools": [
    {
      "type": "namespace",
      "name": "crm",
      "description": "Customer records.",
      "tools": [
        {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
      ]
    }
  ],
  "tool_choice": "required"
}
```

A generated function call has `name: "lookup"` and `namespace: "crm"` as separate
fields. Custom calls use the same identity fields with an exact `input` string.
The server never invokes either kind of caller tool. Results reference the exact
`call_id`, using `function_call_output` or `custom_tool_call_output` as usual.

Two groups may declare the same member name, and a root tool may also use that
name. Each `(namespace, name)` has its own schema/format and operation ID. A
decision that omits or invents group identity cannot alias a grouped callable.
Group descriptions are shown to the native model with their members. Public
response metadata retains the original nested catalog. Namespace fields survive
streamed added/done items, durable response history, background cursor replay and
explicit stateless history. Async members keep the existing pending-result rules.

Use scalar `auto`, `required` or `none` for grouped callables. SDK named function
and custom selectors have only `type` and `name`, with no namespace field; this
gateway resolves those selectors and `allowed_tools` references to root tools
only. It rejects undeclared root selections instead of choosing an ambiguous
member or inventing a qualified-name convention. Explicit namespace-qualified
forced/allowed selectors remain unsupported until their contract is established.
An empty AUTO allowed set still disables all caller operations.

Namespace members must be functions/custom tools; nested groups, duplicate group
names, duplicate member names within a group and programmatic callers are
unsupported. [Client tool search](tool-search.md) can defer definitions until an
actual matching caller discovery result loads them. Invalid definitions fail before media
fetching, inference or background queuing. Chat Completions has no namespace
transport here and rejects namespace definitions/history explicitly.

This is gateway identity and validation over native decision generation. It
does not register native functions, perform hosted tool search, constrain native
sampling, enable prompt caching or establish model-quality parity.

## Hermes

The generic Responses adapter accepts native grouped catalogs and retains
`response_namespace` separately from the normalized function name. It preserves
that identity through assistant/session serialization and outgoing Responses
history. A Chat fallback rejects grouped history rather than stripping scope.
Declared deferred/programmatic fields are forwarded to the backend instead of
silently changing them to eager/direct tools.

Hermes's native tool registry still contains its original unnamespaced JSON
operations. A provider call in a namespace has no registered native executor;
Hermes returns a local admission error for that call ID before either native
execution path. Other admitted root calls continue through the existing loop.
The adapter does not install another registry or infer bindings from a group
named `functions`. Program-produced calls are rejected as an unsupported
execution context rather than executed as direct local tools. An application
using grouped caller functions must own their executor and return actual results.

Contract sources: the installed official Python SDK's `NamespaceToolParam`,
`ResponseFunctionToolCall`, `ResponseCustomToolCall` and selector types; the
[official tool-search guide](https://developers.openai.com/api/docs/guides/tools-tool-search)
shows grouped definitions and separate call namespace/name fields. Deferred
search examples in that guide are not evidence of native KingoGPT search support.
