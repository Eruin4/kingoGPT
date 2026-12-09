# Native incomplete responses

An explicit native terminal finish_reason of length or content_filter is retained
by the sync and async HTTP transports. The API presents it as Chat finish_reason
length/content_filter or Responses status incomplete with incomplete_details.reason
max_output_tokens/content_filter. It never guesses these states from refusal text,
socket closure, timeout or the amount of output. Native stop with a refusal string
remains a completed text answer; a broken stream remains an error.

Plain partial text, including whitespace and Unicode, is retained in normal and
streamed responses, stored retrieval, background cursor replay and Conversation
items. Response message status is incomplete, completed_at is null and error is
null. The terminal event is response.incomplete, never response.completed. A
finished incomplete response can be referenced by previous_response_id. Native
terminal metadata causes no automatic server regeneration or validation retry.

Partial structured JSON is output_text on an incomplete response and need not be
valid JSON. A private emulated tool decision, image-answer frame or internal
normal-chat JSON envelope cannot be converted reliably from a truncated fragment.
Those buffered fragments produce incomplete status without a public operation or
private-protocol text. No argument is inferred, stitched or executed. This is an
explicit limitation of emulated calling, not full native partial-call parity.

Several supported OpenAI SDK stream helpers expose incomplete/failed events but
their get_final_response helper requires response.completed. Hermes now retains
the actual terminal response, avoiding a duplicate generation caused by treating
that SDK helper behavior as a lost stream. Its fallback preserves incomplete
message status. Explicit content-filter termination returns a partial result
without executing caller operations or retrying the filter. Length handling and
ordinary completed calls keep the existing agent loop and registry behavior.

The implementation follows the official
[Responses terminal events](https://developers.openai.com/api/reference/resources/responses/streaming-events)
and [Chat finish reasons](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events).
The native service has no max_output_tokens control. The gateway enforces
`max_completion_tokens` / `max_output_tokens` itself and reports a cut answer
through this same path; see [request parameters](request-parameters.md). The
gateway does not turn estimated usage into native token counts or guarantee that
benign prompts will not receive refusals.

## Continue a length-limited answer in the CLI

Use `--keep-partial` with a saved session when requesting a long text answer.

```sh
kingogpt-session --session state/report.json --keep-partial --stream 'Draft the report.'
kingogpt-session --session state/report.json 'Continue from the last paragraph.'
```

If the gateway reports the output limit and returns nonempty text, the CLI
prints the partial answer and saves its response ID. A single invocation stops
with exit status 1 so scripts can detect truncation. The same option works in
`--interactive`, where the terminal stays open, and in `--background`, where
`--resume` collects the result and reports truncation.

`--last` retrieves the exact stored text. Content-filtered responses, failed
streams and empty fragments leave the prior saved turn available.
`--keep-partial` requires a plain-text turn without `--json-schema`.
