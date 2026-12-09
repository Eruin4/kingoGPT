# Assistant refusal history

Responses accepts prior assistant messages containing `type: "refusal"` parts:

```python
response = client.responses.create(
    model="kingogpt",
    input=[
        {
            "type": "message",
            "id": "msg_previous_provider",
            "role": "assistant",
            "status": "completed",
            "phase": "final_answer",
            "content": [{"type": "refusal", "refusal": "Earlier provider response."}],
        },
        {"role": "user", "content": "What is thirty four plus eight?"},
    ],
)
```

Mixed `output_text` and refusal parts retain their order and exact strings in
stored input items. Message IDs, status and phase remain part of the original
history. Retrieval, `previous_response_id`, Conversations, item references and
background-stream replay use that same typed history after a server restart.
The refusal explanation is visible to the native model as prior assistant data;
it is not elevated to a new application instruction or treated as a function call.

Chat Completions accepts the corresponding assistant `refusal` string, including
messages with `content: null`, and a `content` array containing exactly one
`{"type":"refusal","refusal":"..."}` part. When the refusal field and content
are both supplied, both are included in the prior-message transcript. Stored
Chat input messages retain the refusal field and the original content; multipart
content is returned in `content_parts`, consistent with the messages endpoint.

Refusal strings, including empty strings, count toward the rendered context
budget. Non-string or invalid-Unicode explanations and refusal parts in user,
system, developer or tool content fail validation before media downloads or
generation. A Chat refusal part cannot be mixed with other content parts;
Responses may retain mixed typed history. Caller data inside an explanation, such as a quoted
tool-call example or transcript delimiter, remains data. The API executes no
caller operation.

This supports **caller-supplied prior refusals**. The current native website has
not provided an observed authoritative refusal part for its new replies. New
plain-text refusal prose remains `output_text`; matching a phrase does not turn
it into a typed refusal, content filter, or successful completion of the user's
task. Native sampling, token limits, billing and model-policy equivalence are
not established by accepting history. Usage remains explicitly estimated.

The official OpenAI documentation describes
[Chat assistant content parts](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[Responses conversation migration](https://developers.openai.com/api/docs/guides/migrate-to-responses)
and [typed refusal output](https://developers.openai.com/api/docs/guides/structured-outputs).
