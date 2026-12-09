# Request provenance in native conversation framing

The native KingoGPT query route accepts one text query rather than the caller's
typed OpenAI message list. The gateway serializes that list while preserving
the original message order, roles, caller call IDs and literal contents.

Each native history frame now has explicit role-labelled message boundaries
around its existing metadata and byte-counted literal blocks. Text appears once,
without another JSON escape layer. Marker-looking caller text remains within
its declared byte length. Original annotations/offsets, typed parts, real nulls,
whitespace and refusal history remain attached to their original parts.
Appending a message keeps the preceding framed history prefix intact.

For caller operation decisions, a separate conversation cursor identifies the
latest consecutive group of user messages and links each provided result to the
assistant call and the preceding consecutive user group. These groups describe
message positions; they do not establish whether later input replaces an
unfinished task. Only the call/result-ID linkage is explicit; task intent still
comes from the supplied instructions and complete history. Ordinary system/developer
instructions stay outside this transcript; ordered additional tool declarations
retain their place. Indices in the cursor address the displayed frame indices.
Result arrival order does not change call origin, including for async functions.
Unknown origins remain unknown. The cursor is gateway framing, not an extra
public API item and not an execution timestamp or freshness attestation.

This information does not execute, force or suppress caller operations. The
model still chooses under the supplied tool_choice and caller instructions.
The caller executes actual functions; Hermes retains its original loop, registry,
tools, memory, history, approvals and cache/compression policy. Stored API input
items and client messages are not rewritten. Native token/cache metering is
still unavailable; a preserved text prefix does not prove native cache hits.

The framing was evaluated using actual caller reads and hidden changed file
values absent from the original history/prompts. At the research checkpoint,
two counterbalanced sets gave original0/8 versus candidate8/8 fresh reads.
Terminal and consecutive-user controls passed, and an explicit historical-line
question needed no new read. One earlier historical-value answer omitted the
ACTUAL_FILE label while returning the correct token; that strict-format failure
is retained. These are scoped observations, not a general model-accuracy claim.

Delayed async results expose a separate limit: the model cannot infer an earlier
physical read time merely from when its output was posted. Both original and
candidate reused an arriving old result for an ambiguous current-value question.
When a new read was explicitly requested, both issued a new call; historical
result-only questions issued none. Do not infer that provenance makes every
arriving result current, or promise that the model always performs fresh I/O.

An October 26 follow-up used actual caller jobs with separate read and delivery
barriers, application-recorded request times, and actual observation timestamps.
The first three timing cases passed, but a separate repetition reused an old
snapshot for a current-value request (two of three semantic cases passed).
This failure remains evidence against a general freshness guarantee. In the same
work, a Hermes Responses history-repair defect was reproduced and corrected:
valid delayed results and distinct user messages now survive original-loop resume
and SQLite/JSON replay. That transport correction does not repair the native
model's choice of an old snapshot.

The official [conversation-state guide](https://developers.openai.com/api/docs/guides/conversation-state)
and [Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
describe ordered message/tool-result replay and call-ID linkage. This gateway
framing improves their representation on the native text route; it is not proof
of native OpenAI-style role channels or native external-function delivery.
