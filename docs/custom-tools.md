# Caller custom tools

Chat Completions and Responses accept `custom` tools with string inputs. The
application executes them and returns its actual result. KingoGPT never runs
the input as Python, a shell command, a patch or another application operation.

```python
tool = {
    "type": "custom", "name": "expression",
    "description": "The application evaluates a mathematical expression.",
    "format": {"type": "grammar", "syntax": "lark", "definition": '''
start: INT " * " INT
%import common.INT
'''},
}
response = client.responses.create(
    model="kingogpt", input="Use expression to multiply six by seven.",
    tools=[tool], tool_choice={"type": "custom", "name": "expression"},
)
call = response.output[0]  # custom_tool_call; input is "6 * 7"
# The caller evaluates call.input and supplies the real result:
followup = client.responses.create(
    model="kingogpt", previous_response_id=response.id,
    input=[{"type": "custom_tool_call_output", "call_id": call.call_id,
            "output": "42"}],
)
```

Responses definitions have flat `name`, `description` and `format` fields.
Chat definitions use `{"type":"custom","custom":{...}}`; their grammar format
is `{"type":"grammar","grammar":{"syntax":"lark","definition":"..."}}`.
Chat calls use `type: custom` with `custom.name` and `custom.input`. Responses
calls use `type: custom_tool_call`, `name`, `input` and `call_id`; their matching
result item uses `type: custom_tool_call_output`. Function and custom calls
retain their separate kinds. A result cannot resolve a call of the other kind.

Omitting format or selecting `{"type":"text"}` permits arbitrary valid Unicode,
including an empty string. Inputs preserve leading/trailing whitespace, line
endings, comments, code fences and strings that happen to be JSON. Tool names
must be unique across function and custom definitions. Named tool selection
checks both name and kind; the parallel-call policy also covers mixed batches.

## Grammar validation

Formats accept Lark or Rust regex syntax, checked by LLGuidance. The parser must
consume the entire UTF-8 input and reach an accepting state. A valid prefix
does not suffice. Invalid, unfinished or oversized inputs are never published
as a successful call. Existing bounded output-repair attempts may request a new
decision; after exhaustion, the request fails without publishing any calls.

This applies grammar validation after model generation. It does not configure
native constrained sampling. Calls remain buffered until the complete decision
and all function arguments/custom inputs validate. Streamed Responses then emit
`response.custom_tool_call_input.delta` and `.done` with stable item IDs and
output indices. No tool is dispatched early while native generation continues.

Since 0.25 the private model decision protocol also accepts `input_parts`: literal
text strings and explicit Unicode scalar objects, concatenated without separators.
For example, `[{"codepoint":92},"t"]` represents a literal backslash followed by
`t`, whereas `[{"codepoint":9}]` represents a tab. This reduces ambiguity between
JSON escaping, grammar escaping and caller text. It only decodes parts actually
provided by the model; it never infers missing text from a grammar or user prompt.
The decoded string passes the same complete grammar and byte limits. Legacy
string decisions remain supported. Public calls and stored history always use
the original string `input`; `input_parts` is not a public input-item format.

On a grammar mismatch, a bounded retry may receive the first invalid UTF-8 byte
offset, the received byte, whether the input could end, and at most eight possible
next bytes. This private feedback is distinct from Unicode scalar values and is
omitted from public errors and logs. The existing attempt count and whole-request
timeout are unchanged. Model variability and exhausted repairs can still fail;
neither the codec nor parser feedback establishes native constrained sampling.

Since 0.25.1 private repair feedback also includes up to 256 Unicode scalars from
the previous model candidate's grammar-valid prefix. A sample always starts at
byte zero, contains only complete characters, and reports its UTF-8 byte count
and whether it covers the entire matched byte prefix. A byte match ending inside
a multibyte character does not invent or complete that character. This encoding
aid helps the model retain an already correct prefix while correcting later
escapes. Grammar validity alone does not establish caller intent: the model may
correct earlier semantic mistakes too. Every retry still supplies a whole input,
validated independently; the server never appends a generated suffix to stored
prefix text or constructs a call from parser suggestions.

Since 0.26 native decision prompts frame message text verbatim with UTF-8 byte
lengths. Ordered headers retain roles, call/result metadata and typed content;
explicit paths bind text-part strings to their frames. Non-text parts remain
complete JSON. This avoids adding another visible JSON escape layer around a
caller request that already contains JSON or literal backslashes. It changes
only the native prompt representation: public input/output, stored messages and
the complete custom grammar remain unchanged. This is still generated and
validated output, not native constrained sampling.

Function/search string parameters have a separate optional
[native text-parts encoding](function-string-encoding.md). It materializes only
model-supplied values into explicit JSON slots before the original whole-schema
validation; custom tools retain their own raw input grammar and call kind.

Definitions are bounded at 16,384 UTF-8 bytes each and inputs at 262,144 bytes.
LLGuidance's grammar, lexer-state/fuel and parser-item limits also bound work.
The 32-entry cache retains grammar source, not mutable parsing state. Each input
uses its own matcher. Compiler/parser details and caller literals are omitted
from errors. Imports resolve through the grammar engine's built-ins; no caller
module is imported or code evaluated. The parser's byte alphabet is unrelated
to the native model's tokenizer and is never used for usage accounting.

## History, async and media

Stored Responses, branches, input-item paging, background execution and durable
event replay retain original call kinds and exact inputs. Custom result arrays
can carry the same text/image/document parts as function results, including
uploaded IDs and stored byte snapshots. Normal calls need actual results before
continuation. Responses custom tools may specify boolean `async` and follow the
[existing pending-result policy](async-functions.md). Chat rejects async flags.
Eager Responses [namespace groups](tool-namespaces.md) preserve custom call scope.
Programmatic callers and deferred loading remain unsupported.

Hermes's Responses adapter preserves custom metadata and raw input through its
existing normalized tool representation, session storage and request replay.
It does not JSON-repair or canonicalize a custom input. Its native function
registry and execution loop are unchanged; this transport support does not
install a raw-code executor or reinterpret a native tool's argument schema.

See the official [function/custom calling guide](https://developers.openai.com/api/docs/guides/function-calling).
