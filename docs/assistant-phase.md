# Assistant history phase and status

Responses and Conversations accept an assistant message's optional `phase`:
`commentary`, `final_answer`, or null. Non-null phase values on other message
roles, invalid types and unknown labels return HTTP 400 at `input.N.phase`
(or `items.N.phase`) before media retrieval and inference. Null means unspecified.
The existing message status values remain `in_progress`, `completed`,
`incomplete`, or null.

Supplied assistant phase/status now reach the native model on both ordinary
text and caller-operation decision paths. Literal frames preserve the original
typed content, whitespace, annotations and refusal parts. A static instruction
explains that commentary is intermediate, final_answer labels a prior final
reply, and generation status does not establish task completion or execution.
The instruction stays the same across Responses iterations, including requests
without these labels. No caller data is promoted into that instruction.

Storage retains the complete normalized input item, including its ID and labels.
Continuation through previous_response_id, Conversations and item references
uses the stored labels. IDs remain storage/reference bookkeeping; automatic
random message IDs are omitted from native inference to keep repeated context
stable. This does not guarantee that a model can read back a bookkeeping ID.
Caller execution and conversation policy remain the client's responsibility.

The native backend has not exposed typed phase information for newly generated
assistant messages. The gateway therefore does not invent output phase from
prose, finish reason or generation status. Existing Chat rendering is unchanged;
this feature does not create a new Chat phase extension. Preserving supplied
labels through a textual native adapter is not a claim of full native OpenAI
phase support or a model upgrade.

Official guidance: [assistant phase](https://developers.openai.com/api/docs/guides/deployment-checklist)
and [conversation state](https://developers.openai.com/api/docs/guides/conversation-state).
The official documentation recommends preserving original assistant phase on
follow-up requests for models that support it. The configured native GPT-5.2
selector remains unchanged.

`tests/test_assistant_phase.py` covers both deliveries and renderers, explicit
nulls, rejection before media, exact rich content, stable inputs without random
IDs, storage, references and restart. Live SDK readback and original Hermes
continuation provide separate native evidence; unit tests alone do not prove
native model behavior.
