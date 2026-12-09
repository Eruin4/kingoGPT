# Tool search

## Hosted search over declared tools

Responses accepts `{"type":"tool_search"}` or explicit `execution: "server"`.
Declare the candidate function/custom definitions with `defer_loading: true`.
Only searchable root names/descriptions or namespace names/descriptions reach
the initial native decision. A validated search selects one or more declared
paths; the gateway loads those exact schemas and requests the next decision.
The gateway never executes caller functions or discovers an external registry.

When several paths perform similar operations, describe what distinguishes each
path in terms the user might use. For example, give two inventory root tools
the descriptions `Look up an inventory record by serial number` and
`Look up an inventory record by batch code`. For grouped tools, put the
distinguishing detail in the namespace description, which is visible before
the member definitions are loaded.

```python
response = client.responses.create(
    model="kingogpt", input="Look up customer C42.",
    tools=[{"type": "tool_search"}, {
        "type": "namespace", "name": "crm", "description": "Caller customer records.",
        "tools": [{
            "type": "function", "name": "get_customer", "defer_loading": True,
            "parameters": {
                "type": "object", "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"], "additionalProperties": False,
            },
        }],
    }],
)
# response.output can contain a hosted search call/output pair before the
# actual function_call. Your application executes only the function_call.
```

Hosted search items have `execution: "server"` and null `call_id`. A search
call contains `arguments: {"paths": [...]}` and is followed by its actual
`tool_search_output`. Loaded namespace output contains only previously deferred
members; eager members remain callable. Loaded root tools use their own-name
namespace, consistently with client search. Preserve the complete pair and its
position when replaying stateless history. Previous-response and Conversation
state restore it without another search. An orphan, mismatched path or invented
call ID is rejected. Existing immutable-schema rules still apply.

Each search must load at least one currently deferred path. Multiple paths may
load together and successive searches must make progress; the finite declared
inventory bounds the number of successful search rounds. The entire hosted
workflow uses `KINGOGPT_REQUEST_TIMEOUT`, including generation and validation
repairs. Cancellation stops the active native request. Buffered search/function
output is delivered only after successful validation; this does not create a
caller execution loop. Resolved image/file byte snapshots remain pinned across
search rounds. If loaded schemas exceed the native context limit, the request
fails before the next generation.

Responses `max_tool_calls` additionally limits the number of hosted search
calls processed in this response. One lookup of multiple paths is one call.
When the budget is exhausted, subsequent native decisions can use only already
loaded caller definitions; further hosted search is unavailable. The original
public tool catalog and stored history are preserved. The maximum is echoed in
created, terminal and retrieved Response metadata, including background streams.

The value is a non-negative integer or null. Omitted/null retains the existing
inventory-bounded behavior. Zero disables hosted search for this response while
allowing eager or previously loaded caller tools. `tool_choice: "required"`
with zero budget and no available caller tools is rejected before generation,
just as required tool choice with an empty callable set is rejected. Hidden
definitions still pass schema validation. A new response gets its own budget;
previous history's search pairs do not consume it.

Caller function/custom calls and client-owned discovery are not hosted processing
and do not consume this budget. The gateway still executes no caller operation.
This limit governs the gateway's declared hosted search only: it does not meter
hidden native media-analysis work, model retries, output tokens or billing.
Chat Completions rejects this Responses-only parameter. The official
[Responses contract](https://developers.openai.com/api/reference/python/resources/responses/methods/create)
defines the maximum across built-in calls; hosted search is the built-in surface
currently provided by this gateway.

Usage is a sum of character-based estimates for every native invocation that
returned text, including decision repair and optional prose regeneration.
`token_count_scope` identifies this aggregation. It excludes media, hidden native
tokens and failed requests without returned text; it is not measured billing or
evidence of native prompt-cache savings. Native operation catalogs are rebuilt
for each search round; this does not establish OpenAI-equivalent prefix caching
on the KingoGPT model. Hosted output streams are buffered. Typed item events,
durable background replay and cancellation use the existing
response lifecycle.

The supported paths are declared root names and namespace names. A root and
namespace sharing one hosted path are rejected as ambiguous. MCP search,
programmatic callers and qualified selectors remain unsupported. Hosted search
is gateway metadata selection over native model decisions, not a verified native
KingoGPT search facility.

## Client-owned discovery

Responses accepts client-owned tool discovery. KingoGPT generates a validated
search request; the calling application performs discovery and returns actual
definitions. The API server has no caller registry, discovery service or executor.

```python
first = client.responses.create(
    model="kingogpt",
    input="Find the shipping ETA tool, then look up order_42.",
    tools=[{
        "type": "tool_search", "execution": "client",
        "description": "Find the caller tools required for this task.",
        "parameters": {
            "type": "object", "properties": {"goal": {"type": "string"}},
            "required": ["goal"], "additionalProperties": False,
        },
    }],
    tool_choice="required",
)
search = next(item for item in first.output if item.type == "tool_search_call")
# Your application implements discovery and returns its real definitions.
definitions = discover_tools(search.arguments)
second = client.responses.create(
    model="kingogpt", previous_response_id=first.id,
    input=[{
        "type": "tool_search_output", "execution": "client",
        "call_id": search.call_id, "status": "completed", "tools": definitions,
    }],
)
# Execute second's actual function/custom call in your application, then return
# a function_call_output/custom_tool_call_output with that call's call_id.
```

`tool_search_call.arguments` is an object, rather than a JSON-encoded string.
Calls and results require matching nonempty `call_id` values. Supplied history
must be completed, client-executed search data. An actual empty result is valid;
an error string is not an empty catalog. A pending search prevents dependent
continuation until its actual result arrives. Each search is the only operation
in its turn. Scalar auto/required/none choices apply; named search selectors and
namespace-qualified selectors are not implemented.

Function/custom definitions may use `defer_loading: true` when declared with
client search. The native decision prompt receives only root callable names and
descriptions or namespace names and descriptions. Deferred parameter schemas,
custom grammars and namespace member details are withheld. Matching caller
results activate definitions; a model cannot call a hidden definition directly.
Caller-discovered definitions need not have been declared in the initial request.
Loaded root callables use their own name as the namespace, following the
official guide's root-function example; explicitly grouped definitions retain
their group namespace. Custom root loading follows the same gateway policy.

Full definitions are retained in immutable input items and Conversations, not in
a global catalog. Stateless history, previous_response_id and conversation state
reconstruct the available catalog from validated call/result pairs. Deleted
response records do not delete independently retained conversation items. An
identical rediscovery is idempotent. Conflicting callable schemas or namespace
descriptions fail before inference rather than replacing earlier definitions;
this immutability rule is an explicit gateway policy. Definitions are fully
validated before media fetching, inference or background queuing.

Streaming emits typed output-item added/done events; search arguments are
buffered. Background completion, replay and cancellation use the existing durable
response lifecycle. Search results can load synchronous/asynchronous functions
and custom tools, including namespaced definitions. Their execution remains the
caller's responsibility.

MCP discovery and programmatic callers remain unsupported. Chat Completions rejects search definitions and typed search
history. This is gateway protocol validation over native model decisions; it
does not establish native KingoGPT search, constrained sampling, caching or
OpenAI-equivalent model behavior.

## Add caller definitions during a conversation

Responses also accepts a developer `additional_tools` input item, without
requiring a search call:

```python
response = client.responses.create(
    model="kingogpt",
    input=[
        {"role": "user", "content": "Look up customer C42."},
        {"type": "additional_tools", "role": "developer", "tools": [{
            "type": "function", "name": "get_customer",
            "description": "Read the caller's customer record.",
            "parameters": {
                "type": "object", "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"], "additionalProperties": False,
            },
        }]},
    ],
    tool_choice="required",
)
# Execute response.output's actual caller operation in your application,
# then return the matching function_call_output. The server never executes it.
```

Items accept an optional nonempty ID and require the `developer` role and a
tools array. Function and custom definitions, namespaces and async functions
use the same validated loaded-catalog path as client search. A root definition
uses its own name as namespace; namespace members keep their explicit group.
This also activates an identical previously deferred definition without creating
a second alias. A supplied `defer_loading` flag remains in the original input
record but does not defer an explicitly added definition.

Declarations retain their actual position in input-item retrieval, stored
continuations, Conversations and the native transcript. A matching historical
call cannot precede its declaration unless that callable was already declared
at the start of the request. Manual replay must retain the item's position.
Identical redeclarations are idempotent; schema or namespace-description
conflicts fail before media fetching, inference or background queuing. An invalid
Conversations append changes neither items nor membership. An additional-tools
item is not a search output and cannot satisfy a pending search call.

The public response `tools` field retains the request's top-level catalog;
additional definitions remain in ordered input items. Availability after response
deletion follows the independent Conversations item lifecycle. Chat Completions
does not accept additional-tools items. Tool choice retains the existing scalar
modes and selector limits described above.

## Original Hermes client

The generic Responses adapter preserves typed search calls through canonical
normalization, assistant serialization, SessionDB reopen and outgoing history.
Structured actual caller results retain their definitions and identities without
injecting defaults into those definitions. An older SDK that retains unknown
response fields can use this path without a dependency upgrade.

The original Hermes adapter also preserves ordered hosted call/output pairs with
null call IDs in its canonical response, assistant history and SessionDB. Explicit
`agent.tool_search: hosted` (or `tool_search_enabled="hosted"`) declares the existing
native functions as deferred roots in a fixed request catalog. Exact loaded schemas
bind own-name namespaces to the original Hermes executor. Metadata is retained
without executing a same-named search function. A new client process restores the
binding from actual stored history. Changing mode or catalog requires a new session.
The default stays disabled, and `true` retains client-executed discovery.

The actual SDK/client workflow verifies a file edit, command result and reopened
session against this API. Native usage remains estimated and native prefix-cache
parity is unproven. The adapter rejects lossy transport fallback, malformed hosted
state and unsupported completed provider items.

Ordered developer additional-tools input is also preserved by the original
Hermes adapter. Its existing typed-message storage retains declaration IDs,
position and exact supported definitions through a new process. Explicit native
discovery can bind only exact currently enabled JSON function definitions, using
root own-name scopes or the existing hermes_native group; it adds no executor.
Generic custom declaration replay remains distinct from native execution.
Malformed data and lossy fallback fail explicitly. The initial request catalog
remains fixed; native server catalog reconstruction and cache limitations remain.

The original Hermes client can explicitly enable native discovery with
`agent.tool_search: true` or `AIAgent(tool_search_enabled=True)` in Responses
mode. It returns exact selected definitions from its existing enabled JSON
catalog and binds only actual discovered `hermes_native` calls to its original
execution paths. Definitions, active names and retained history must still match;
this does not register provider-invented tools. The default remains disabled.
An unbound search terminates with `client_tool_search_unavailable`, preserving
the pending call. It does not dispatch a same-named ordinary function, fabricate
loaded tools or retry through a transport that loses search identity. This is
typed transport behavior. Existing native tools continue through the original
agent loop and registry; the optional discovery binding is entirely client-owned.

Contract reference: [official OpenAI tool-search guide](https://developers.openai.com/api/docs/guides/tools-tool-search).
