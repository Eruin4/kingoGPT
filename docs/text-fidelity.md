# Text and instruction delivery

The site's frontend exposes an authenticated Playground query route,
`/v2/athena/chats/m1/queries/playgrounds`. Its request has a separate
`instruction` field and does not apply the normal chat workflow's mandatory
Markdown/emoji presentation. KingoGPT 0.6 uses it for text by default.

Client system/developer messages are delivered through that native field;
user, assistant and tool-result history remain in the conversation transcript.
The gateway preserves instruction order and states the role priority explicitly.
This is a translation to the native endpoint, not passthrough of OpenAI's raw
multi-message request. The [official instruction guidance](https://developers.openai.com/api/docs/guides/prompt-engineering)
defines the intended instruction-over-user behavior.

Ordinary text responses preserve the model's actual characters: leading/trailing
spaces, newlines and HTML comments are not removed. Stream chunks are forwarded
as they arrive, including short whitespace deltas. The old HTML metadata cleaner
is used only on the normal chat route, which still adds its own footer.
Structured output remains locally validated with bounded repair. Text requests
no longer require the normal chat route's JSON transport wrapper. User functions
still use the validated operation protocol and are executed by the caller.
Text-only requests enable no native built-in tools. The `playground_vision` image
mode uses upstream hosted image inspection; client functions still execute only
in the caller. See [native image analysis](native-image-analysis.md).

## Configuration and multimodal boundary

| `KINGOGPT_UPSTREAM_MODE` | Text | Images |
| --- | --- | --- |
| `auto` (default) | Playground with native instructions | Normal chat/file route |
| `chat` | Legacy chat route and serialized instructions | Normal chat/file route |
| `playground` | Playground with native instructions | Rejected before inference |
| `playground_vision` | Playground with native instructions | Native hosted inspection and validated final answer |

Ordinary uploaded image metadata was not delivered to the model by Playground
in a live probe. A native code-interpreter probe could read the file but emitted
code and prose; it is not used as a replacement for vision. The existing image
route is retained. Model metadata reports `instruction_delivery` separately for
text and images; full instruction-priority parity for image requests remains
unproven on that legacy route. A subsequent normal-chat control correctly read the fixture image,
but adding native `instruction` did not enforce the required JSON format against
a conflicting user request. A text-only normal-chat role conflict also followed
the conflicting user request. That field is not promoted as an image fix.

The separate `playground_vision` mode instead passes actual image instruction,
schema, literal-character and caller-function tests through the native instruction
field. It is enabled in this deployment. Image replies are buffered until their
final-answer boundary validates; native inspection code is not caller output.

A production text-only exact-output sample in 0.8 omitted two requested trailing
spaces. Its original result is retained. The text route is unchanged by image
mode selection, and deterministic HTTP/SDK regressions preserve supplied trailing
spaces across both modes, endpoints and stream types. This establishes gateway
character preservation, not perfect model adherence to every literal request.

The query and instruction together share the gateway's 150,000 UTF-16-unit
budget. Usage estimates include both fields. A native probe accepted a
70,052-character instruction without truncation. Native tokenizer usage was not
present in the observed streams, so counts remain identified estimates.

Playground repeatedly returns placeholder thread/log IDs of 1. They are not
used for persistence or a chat stop RPC. Cancellation closes the HTTP stream;
only the normal chat route sends the bounded stop request for an observed real
thread. Local Responses snapshots remain independent of both native routes.

## When to reuse a native chat

Keep one chat for follow-ups that depend on earlier facts or decisions. Start
a separate chat when you want separate history, and include a short brief if
the new chat still needs facts from the old one.

On November 20, 2026, a live comparison used the GPT-6.1 Sol selector with
`low` effort on the native HTTP chat route. Each recall trial seeded a random
project tag and asked for it by project name. Each arithmetic trial started
with a standing prefix rule in the reused thread, then asked for a standalone
sum with an explicit answer format. Fresh threads received the same question,
with a one-line brief added in one recall condition. Condition order varied
across trials.

| Task | Chat setup | Observed results |
| --- | --- | --- |
| Recall a project tag | Reuse the seeded chat | Correct tag in 3 of 3 |
| Recall a project tag | Fresh chat with the tag in a one-line brief | Correct tag in 3 of 3 |
| Recall a project tag | Fresh chat with no brief | `UNKNOWN` twice and one response with no text |
| Solve a standalone sum | Reused chat with an earlier prefix rule | Correct sum in 3 of 3, with the earlier prefix absent |
| Solve a standalone sum | Fresh chat | Correct sum in 3 of 3 |

All 14 completed replies included presentation such as headings, emoji, or
math markup. The table scores the underlying value. Group medians for the
completed requests ranged from 7.56 to 8.70 seconds across this small sample.
Use the gateway's validated JSON Schema output when a program expects an exact
structure. [Session CLI and structured answers](#instructions-from-a-json-file)

### Carry a brief into a fresh chat

Use `--brief` with a saved gateway session to generate a JSON document with the
objective, facts, decisions, open questions, and next steps. The CLI validates
the document against a schema. It summarizes selected details from the
completed history in a new model request and leaves the session at its current
turn.

```sh
kingogpt-session --session state/project.json --brief > project-brief.json
kingogpt-session --session state/project-next.json --brief-from project-brief.json \
  'Use the brief as context and help resolve the remaining questions.'
```

`--brief-from` validates the file and sends it as user context immediately before
the first prompt. It works with a text-only gateway. The saved conversation
carries the brief into follow-up turns. Continue using `--instructions` for
application rules.

In three paired live lookups with GPT-6.1 Sol, both a text brief and a JSON
attachment recovered the exact ID in all three cases. Median time was 2.28
seconds for text and 6.59 seconds for attachment inspection in this sample.

You can also paste the JSON as context into a new web chat. Use the original
attachments alongside the brief when you need their exact contents.

## Instructions from a JSON file

Keep reusable rules in a local UTF-8 JSON file. Read the file as text and send
it as a developer message in the first Responses request, then use
`previous_response_id` for follow-ups. The gateway carries the developer message
forward with the conversation. Use the request-level `instructions` string
for rules intended for one turn only.

```sh
kingogpt-session --instructions examples/instructions.json \
  'Reverse this list using the configured rules.
WORDS: river maple cloud' \
  'Apply the same rule to this new list.
WORDS: cedar ash birch'
```

From the project directory, install the CLI with `python -m pip install -e
'.[session]'`. It uses the OpenAI Python SDK and a running KingoGPT gateway.
`KINGOGPT_BASE_URL` and `KINGOGPT_SERVER_API_KEY` select the gateway and its
bearer key. Use `--instructions /path/to/rules.json` to add rules to a session.
The repository example loads its bundled word-order rules by default.
[Example script](../examples/instructions.py)

Pass the same `--session` path to resume from another shell invocation. The
session file keeps the latest completed response ID and fingerprints for the
gateway, model and rules. Initial rules, when supplied, stay in the stored
conversation as a developer message. Use a separate session file for a fresh task.
Add `--compact` to a turn to enable automatic compaction. Use `--stream` to see
answer text as it arrives. If a stream is interrupted or ends early, the session
file keeps the last completed turn. [Compaction guide](compaction.md#automatic-compaction-during-a-follow-up)

```sh
kingogpt-session --session state/word-order.json --instructions examples/instructions.json \
  'Reverse this list using the configured rules.
WORDS: river maple cloud'
kingogpt-session --session state/word-order.json --compact --stream \
  'Apply the same rule to this new list.
WORDS: cedar ash birch'
```

Run `--compact` without a prompt to save a checkpoint before the next turn.
Older assistant text may be summarized. Use `--fork-from` with a new session
path if you want to keep the original session at its current turn.

```sh
kingogpt-session --session state/word-order.json --compact
```

For a longer checkpoint operation, add `--background`, then run `--resume`
with the same session and model. The CLI advances the session after it receives
the completed checkpoint. It prints confirmation to standard error.
[Explicit checkpoint behavior](compaction.md#explicit-trigger-in-responses)

For a chat with a lot of pasted text, use `--compact-user-history` with your
next prompt, `--interactive`, or `--brief`. It allows compaction to summarize
earlier user text while carrying forward the latest prompt and attachments.
[User history compaction](compaction.md#summarize-earlier-user-text)

Use `--last` to recover the most recent stored text answer without another model
call. It follows previous-response links past standalone checkpoints and reads
the last saved turn while a background turn is pending. The required
response records must still be available in the gateway.

```sh
kingogpt-session --session state/word-order.json --last > answer.txt
```

The output contains the stored UTF-8 text byte for byte, including its existing
whitespace and line endings.

Use `--keep-partial` on a plain-text turn to save a nonempty answer if the
model reaches its output limit. The next turn can continue from the partial
answer, and `--last` can retrieve it. [Length-limited answers](incomplete-responses.md#continue-a-length-limited-answer-in-the-cli)

Use `--history` to export the stored user and assistant text as JSON Lines,
one message per line, with its role, ID, and text parts. It retrieves original
messages across checkpoints and keeps the ordering and exact text values. It
reads the completed history without making another model call. The export
requires any earlier stored records that supply text hidden by checkpoints.

```sh
kingogpt-session --session state/report.json --history > transcript.jsonl
```

Add `--include-files` to embed the saved input documents and images in their
original turns. The archive uses the gateway's stored bytes, including files
that originally arrived through a URL or a Files API upload.

```sh
kingogpt-session --session state/report.json --history --include-files > transcript-with-files.jsonl
```

Start a fresh session from the export with `--history-from`. The CLI sends
the archived user and assistant messages before your first prompt. The new
gateway assigns its own message IDs. Supply application rules with
`--instructions` and any additional local source files with `--attach`.
Both gateway and website exports made with `--include-files` carry inline user
attachments. A file-inclusive export needs the saved attachment bytes, and
the destination gateway applies its ordinary attachment limits. For a long archive, use
`--compact-user-history` if a summary of earlier text is sufficient.

```sh
kingogpt-session --session state/restored-report.json --history-from transcript.jsonl \
  'Continue from the archived conversation.'
```

Use `--interactive` to keep a saved conversation open in one terminal. Press
Enter to send each line and Ctrl+D on Unix or Ctrl+Z then Enter on Windows to
exit. Replies stream by default. Each completed turn is saved under `--session`
and can be resumed in another invocation. A failed turn leaves the previous
completed turn available for your next message.

```sh
kingogpt-session --session state/report.json --interactive --compact
```

Type `/model gpt-6.1-terra` to switch models on your next message in the
same conversation. After that turn succeeds, the session uses Terra for
follow-ups. Enter `/model` on its own to clear a pending selection and use
the saved model. Type `/effort high` to set reasoning effort for the rest of
the terminal session. The levels are `low`, `medium`, and `high`. Enter
`/effort` on its own to return to the gateway default. These commands apply
outside multiline drafts. Prefix either command with an extra slash to send
it as message text.

To paste several lines as one message, enter `/paste`, add your text, then enter
`/send` on its own line. The draft keeps indentation and blank lines. Use
`/discard` to drop the draft. Closing input before `/send` also discards it.
Type `//send` or `//discard` to include either command as a literal draft line.
Type `//paste` to send the literal `/paste` as a single-line message.

Pass `--stdin` to read one UTF-8 prompt from a file or pipeline. The CLI
preserves indentation, line endings and trailing newlines.

```sh
kingogpt-session --session state/word-order.json --stdin < follow-up.txt
```

Use `--fork-from` to try an alternative using the same history and JSON rules.
Choose a new destination for `--session`. The destination is saved after its
first completed turn. Later calls can resume either branch by its own session
path.

```sh
kingogpt-session --fork-from state/word-order.json \
  --session state/word-order-alternative.json \
  'Apply the same rule to these words.
WORDS: pine oak willow'
```

Pass `--model` to switch aliases in the current session or in a fork. Later
turns use the alias from the latest completed turn when `--model` is omitted.
[Switch between Sol and Terra](native-models.md#use-sol-and-terra-from-one-gateway)

Use `--update-instructions PATH` with an existing session to change the JSON
rules while keeping its evidence and previous turns. You can also pass it
with `--fork-from` to try revised rules in a branch.

```sh
kingogpt-session --session state/word-order.json \
  --update-instructions revised-rules.json 'Apply the revised rule to the latest list.'
```

The revision becomes active after a successful answer and is saved in the
private session file. Follow-ups send it as higher-priority request instructions.
The initial developer message remains in the history, and the revision directs
the model to treat it as historical. A pending background revision becomes
active when `--resume` collects the completed answer.

Pass `--attach PATH` to send a local document or image as user input. Repeat
the flag for multiple attachments. They are sent with the first prompt in the
invocation, and later turns use the gateway's stored snapshots. Supply a JSON
rules file with `--instructions` when it should act as an application rule.
[File inputs and limits](file-inputs.md)

```sh
kingogpt-session --session state/evidence.json \
  --instructions rules.json --attach report.pdf --attach chart.png \
  'Summarize the report and explain the chart.'
```

Pass `--json-schema PATH` to require a structured answer. The file contains a
JSON Schema with an object at its root. The schema applies to every prompt in
that invocation. Use `--instructions` for developer rules that carry across
turns in the saved session.

Save this schema as `report-schema.json`.

```json
{
  "type": "object",
  "properties": {
    "tag": {"type": "string"},
    "counts": {"type": "array", "items": {"type": "integer"}}
  },
  "required": ["tag", "counts"],
  "additionalProperties": false
}
```

```sh
kingogpt-session --session state/evidence.json \
  --attach report.txt --json-schema report-schema.json --stream \
  'Extract the tag and counts from the report.'
```

With `--stream` and `--json-schema` together, the CLI prints the complete JSON
answer after validating it. An invalid answer reports an error and keeps the
session at the last completed turn.

For a longer task, use `--background` with a single prompt and a saved session.
The command returns after the gateway accepts the request. Use `--resume` in a
later invocation to wait for the answer and advance the session.

```sh
kingogpt-session --session state/evidence.json \
  --background --reasoning-effort high 'Cross-check the extracted counts against the source.'
kingogpt-session --session state/evidence.json --resume
```

`--reasoning-effort` selects `low`, `medium`, or `high` for the new requests in
that invocation. It can also be used with foreground prompts.
[Supported model and attachment routes](native-models.md#reasoning-effort-on-gpt-61-sol-and-terra)

Press Ctrl+C while waiting to leave the job running and collect it later. Use
`--cancel` with the same session to cancel the pending turn and return to the
previous completed turn. If it has already finished successfully, `--resume`
can still collect it. If the gateway says the response is unavailable, `--cancel`
clears the local handle. Gateway restarts, worker failures, and response expiry
follow the [background response lifecycle](background-responses.md).

Background collection prints the complete answer. Use `--stream` on a
foreground request to see text as it arrives. When a background request uses
`--json-schema`, the private session file retains the schema until collection
or cancellation, so the original schema file is only needed at submission.

A live comparison used the GPT-6.1 Sol selector at low effort. It checked exact
output for three tasks covering word order, literal Unicode, and a conflicting
request. Each delivery method ran once per task.

| Delivery | Exact matches | Median time |
| --- | --- | --- |
| JSON in the native instruction field | 3/3 | 2.94 s |
| Prose in the native instruction field | 2/3 | 2.80 s |
| JSON inside the user message | 3/3 | 1.84 s |
| JSON uploaded as a user attachment | 3/3 | 6.61 s |

The prose reversal included the role label and introductory words in the
answer. This sample supports using the JSON file as local source for a
developer instruction. Three tasks give a limited basis for comparing JSON and
prose reliability. Uploaded JSON follows the document inspection path as user
content. An early follow-up with the broad reversal rule included earlier
messages in its output. The example specifies the latest user message and the
`WORDS:` line to give the transformation an explicit input boundary. Two live
runs of the revised example matched all four expected outputs, including a
follow-up with `USER` as a literal word in the input.

## Behavioral evidence and limits

Actual official SDK checks passed system-over-user instruction handling and
exact literal strings across Chat/Responses and stream/nonstream calls (eight
cases). The original Hermes workflow still read, patched, executed and read back
a real file; an independent assertion confirmed the sum was 42. Original context
compression reduced 38 messages to six without a fallback and retained the
original survey fact. A real official Agents SDK loop executed the supplied
addition function in the client, then returned 42 in two model turns.

One additional acknowledgment probe used the ambiguous sentence “answer exactly
ACKNOWLEDGED.” and produced a final period. That original result is retained in
the task evidence. A clarified replacement instruction and subsequent stored
fact recall passed. The gateway preserves the actual output; it does not remove
punctuation to manufacture an exact match. Model instruction following remains
generative, and these tests do not prove perfect behavior for every prompt.
