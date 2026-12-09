# Caller function history

The gateway returns function decisions and never executes caller functions.
The calling application runs them and sends their actual results back with the
call IDs supplied by the API. Request validation checks those references before
fetching images, starting inference or returning a successful streaming response.

For Chat Completions, an assistant `tool_calls` array is followed by one `tool`
message for each call. Results can arrive in any order within that batch. Each
result's `tool_call_id` must match an unresolved call in the preceding assistant
message. Duplicate calls within a batch, repeated results, orphan results and
unanswered calls return HTTP 400 with the offending `messages` parameter.
Ordinary conversation can continue once every call in the batch is answered.

Responses uses an item sequence rather than Chat's contiguous message batch.
Consecutive `function_call` items and interleaved messages are retained as such.
Each `function_call_output.call_id` must reference an earlier unresolved call
in the effective input, including the stored `previous_response_id` history.
Call IDs are unique within that history and a result can be supplied once.
Only calls marked `async: true` may remain unanswered when starting a new
inference request. Ordinary synchronous calls require their actual results.
Pending async calls survive stored turns. Branches inherit only their own ancestry,
so a result cannot reference a call from a sibling branch. Forks may independently
resolve a call inherited from their shared parent.

Responses function results can contain a string or an array of `input_text`,
`input_image` and supported `input_file` parts. Inline and public URL images use the same validation,
request-wide image/byte limits and native upload path as user images. They remain
attached to `function_call_output.call_id` in the rendered tool result; they are
never promoted to a new user message. Stored input items retain the original
`output` array and snapshot remote image bytes for continuation after URL expiry
or a server restart. Mixed user and tool images share attachment order.

```python
response = client.responses.create(
    model="kingogpt", previous_response_id=prior.id,
    input=[{"type": "function_call_output", "call_id": call.call_id,
            "output": [
                {"type": "input_text", "text": "Screenshot from the caller"},
                {"type": "input_image", "image_url": screenshot_data_url},
            ]}],
)
```

Supported documents follow the [file-input policy](file-inputs.md). Audio parts
remain unsupported and fail before inference. Uploaded document/image IDs follow
the [Files API](files-api.md) lifetime policy. Chat tool results do not gain image or file support from this Responses
feature. A client may still use its existing user-image flow for Chat.

The [async function policy](async-functions.md) describes independent answers,
late results and buffered decision delivery. This is emulation through the
validated model-to-function decision protocol. See the
official [function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
for result shapes and the [async tool guide](https://developers.openai.com/api/docs/guides/async-tool-calling)
for why Responses pending-result semantics differ from Chat message batching.

`tests/test_tool_history.py` covers invalid histories without inference or
storage, both streaming flags, parallel result order, generated call IDs, delayed
stored results and branch isolation. Native SDK probes and the original Hermes
file/edit/terminal/readback workflow verify the real caller continuation path.
`tests/test_tool_output_images.py` adds mixed content, URL snapshot/restart,
download failure, precise output error locations and shared-limit checks.
## Request provenance

Native serialization retains explicit role boundaries and request/call/result
links without rewriting stored items. See [request provenance](request-provenance.md)
for ordering, async arrival and model-behavior limits.

Responses assistant messages also preserve their supplied phase/status during
native projection. See [assistant history labels](assistant-phase.md) for
validation, stable ID handling and native output limitations.

Chat [participant names](participant-names.md) remain attached to their original
message roles, including caller tool results; names do not replace call IDs.

