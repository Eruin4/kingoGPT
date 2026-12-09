# Request parameters and OpenAI error behavior

The gateway answers like an OpenAI reasoning model. A request that the real API
would accept is accepted. A request it would reject gets the same HTTP status,
error `type`, `param`, `code` and message wording.

## Sampling controls

The native service exposes no sampling controls. As with OpenAI reasoning models,
the default value is accepted and any other value is rejected.

| Parameter | Accepted | Other values |
|---|---|---|
| `temperature` | `1` | 400 `unsupported_value` (range 0–2 checked first) |
| `top_p` | `1` | 400 `unsupported_value` (range 0–1 checked first) |
| `frequency_penalty`, `presence_penalty` | `0` | 400 `unsupported_value` (range −2–2 checked first) |
| `seed` | any integer | determinism is best effort, as in OpenAI |
| `service_tier` | `auto`, `default` | `flex`, `scale`, `priority`: 400 `unsupported_value` |

Responses report `service_tier: "default"`, and Responses objects report the
`temperature` and `top_p` in effect (`1.0`). Nothing about these parameters is
sent upstream. Out-of-range values return `decimal_above_max_value` or
`decimal_below_min_value`, and wrong types return `invalid_type`.

## Output limits

| Endpoint | Parameter | Minimum |
|---|---|---|
| Chat Completions | `max_completion_tokens` | 1 |
| Responses | `max_output_tokens` | 16 |

`max_tokens` is rejected with OpenAI's reasoning-model message pointing to
`max_completion_tokens`. Using the other endpoint's field is rejected with
`unsupported_parameter`.

The native service has no output limit, so the gateway enforces it. Output is
counted with the same estimate that usage reports (characters ÷ 4). When the
output passes the budget:

- the gateway stops reading, which stops and deletes the native generation;
- the answer is cut to exactly the budget, so `completion_tokens` /
  `output_tokens` equal the limit;
- Chat returns `finish_reason: "length"`. Responses returns `status:
  "incomplete"` with `incomplete_details.reason: "max_output_tokens"`, and the
  stream ends with `response.incomplete`.

The length-limited answer then follows the
[native incomplete response](incomplete-responses.md) rules. A tool decision cut
off by the limit never becomes a tool call, and its fragment is not returned as
text. Hidden reasoning is not counted because the native service does not expose
it. The budget applies to each Chat choice and to each step of hosted tool
search. If an antislop rewrite exceeds the budget, the original answer is kept.

## Error envelope

Every error, including routing errors, uses the OpenAI shape
`{"error": {"message", "type", "param", "code"}}`.

| Case | Status | Message / code |
|---|---|---|
| Unknown path, e.g. `/v1/embeddings` | 404 | `Invalid URL (POST /v1/embeddings)` |
| Wrong method on a known path | 405 | `Invalid URL (PUT /v1/chat/completions)` |
| No API key | 401 | `You didn't provide an API key…`, code `null` |
| Wrong API key | 401 | code `invalid_api_key` |
| `model` omitted | 400 | `you must provide a model parameter` |
| Unknown model | 404 | `` The model `x` does not exist or you do not have access to it. ``, code `model_not_found` |

Chat messages always include `refusal` and `annotations`, as OpenAI's do.
Clients that echo a message back in history with `refusal: null` keep native
thread reuse.
