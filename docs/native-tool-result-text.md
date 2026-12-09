# Exact text from caller tool results

The public Chat Completions and Responses interfaces remain unchanged. KingoGPT
translates a native model decision into the public assistant text. When a caller
has already supplied a textual tool result, the private native decision protocol
can select an existing string instead of regenerating every character.

The model can return a final `answer_reference` with a supplied `call_id` and an
optional `json_path`. For an array-valued tool result, it must also explicitly
select the zero-based `part_index` of one caller-supplied text part. Without a
path, the selected raw result or text part is copied as text. With a path, that
text must be unambiguous standard JSON; exact object keys and zero-based array
indices must select a string. Empty strings, whitespace, Unicode, literal
line-number-looking prefixes, escapes and delimiter-looking text are preserved.
A path can contain at most 64 keys or indices. There are no expressions,
wildcards, inferred paths, filesystem reads or tool execution.

Only one result in the current request may match the selected call ID. For an
array, the eligible indices refer to the original caller text parts: image and
file parts and their generated attachment labels cannot be selected as text.
Missing, duplicate or non-textual sources, invalid paths, non-string leaves,
non-standard JSON, duplicate object keys and invalid Unicode are rejected. A
reference cannot coexist with a generated answer or caller-operation decision.
Native decisions with duplicate object keys are rejected rather than silently
choosing one value. Error messages do not echo source text or reference values.

This is a codec for an explicit model selection while caller tools are active;
requests with tools disabled retain ordinary incremental text generation. It does
not guarantee that the model will choose a reference or interpret it correctly.
KingoGPT does not decide which
tool result answers the question, repair a wrong selection, execute caller code,
or synthesize a source from a filename. The model still decides whether the task
requires a fresh operation, a literal copy, a transformation or a generated
answer. Tool-result data retains its original trust level. Existing required-tool
choice, output-format validation, incomplete-decision handling, streaming and
resource ownership rules still apply.

Automatic compaction can summarize a tool result for the model while keeping
its original input available to the exact-copy resolver for the current
request. Text part indices refer to their positions in the original result.
A replay can resolve the original text while the source response is stored
under the same bearer identity. Deleting or expiring the source ends exact-copy
lookup from that checkpoint. The summary and attachment snapshots remain
available for context. [Automatic compaction](compaction.md#automatic-compaction-during-a-follow-up)

Copied source text is data, so prose-style enforcement does not rewrite it.
Private reference fields are not emitted in public messages or stored assistant
text. Public clients receive normal text. Estimated usage continues to describe
the gateway's native prompt/private completion text; a short reference may expand
to more delivered text. This is not native token accounting or billing evidence.

In bounded native research, a generic instruction alone still lost literal
prefixes, and an appended optional-reference example did not improve the saved
sample. Integrating the reference form into the main decision example passed the
10 saved/control cases. The isolated prototype passed10 new cases versus7 for the
current implementation, plus4 original-Hermes file-read turns across both API modes,
including a changed file on the second turn. These small samples do not establish
universal accuracy. Earlier failures are retained in the research artifacts.

A subsequent production check passed3 of4 original-Hermes turns. One Chat answer
still omitted a literal prefix after a correct fresh read. Reference resolution
preserves a selected source string, but the model's choice of source or generated
answer remains a quality limit. Production raw native decisions were not traced
in that check, so it does not independently locate the failure inside the native
generation or protocol path. The controlled empty/whitespace cases exercise the
API core; they do not establish original-Hermes empty-file behavior.

The [OpenAI Docs function-calling guide](https://developers.openai.com/api/docs/guides/function-calling)
allows caller-selected tool-output formats, including text and JSON. JSON decoding
here occurs only when the model explicitly selects a JSON path.

KingoGPT remains an API server. Hermes continues to own its tools, agent loop,
permissions, file access, sessions, memory and schedules. Native identity, model
controls, billing, extraction/OCR quality and physical file-lifecycle limitations
remain separate requirements.
