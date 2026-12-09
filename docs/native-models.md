# Native model selectors

The public API serves a primary text alias (`KINGOGPT_MODEL_ID`, default
`kingogpt`) and dedicated [audio aliases](audio.md), `kingogpt-tts` and
`kingogpt-transcribe` (derived from that setting). The primary text selector defaults to
Azure GPT-6.1 Sol, with `model_name` and `deployment_name` both `gpt-6.1-sol`.
Changing the alias alone does not change the upstream model.

The API server can explicitly select a different native text model at startup:

```bash
export KINGOGPT_UPSTREAM_MODE=playground
export KINGOGPT_NATIVE_MODEL_CONFIG='{"provider":"azure","model_name":"gpt-6.1-terra","deployment_name":"gpt-6.1-terra"}'
kingogpt-openai-server
```

The JSON object must contain exactly those three nonempty string fields.
Malformed, partial, duplicate-key or extra-field configurations fail at startup.
Selectors are immutable per provider. Each request gets its own native payload,
and an unsupported or rejected selector returns an error.

## Use Sol and Terra from one gateway

Set `KINGOGPT_ENABLE_GPT61_ALIASES=true` at gateway startup to add
`gpt-6.1-sol` and `gpt-6.1-terra` to `/v1/models`. Choose either ID in `model` on
Chat Completions, Responses, or standalone Responses compaction. The primary
alias and audio aliases keep their existing settings. All aliases share gateway
authentication, storage, and concurrency limits.

The added aliases use Playground for text and hosted inspection for
attachments. If the gateway is configured with `KINGOGPT_UPSTREAM_MODE=playground`,
the added aliases are text-only as well. A primary alias that already has either
of the added names keeps its route when its selector matches.

```sh
kingogpt-session --model gpt-6.1-sol --session state/design.json 'Review this design.'
kingogpt-session --model gpt-6.1-terra --session state/terra.json 'Review this design.'
```

The CLI remembers the alias from the latest completed turn. To switch models
and keep working in the same session, pass `--model` for the next turn.

```sh
kingogpt-session --session state/design.json --model gpt-6.1-terra 'Review the earlier findings.'
kingogpt-session --session state/design.json 'Expand on the second finding.'
```

The second command uses Terra. For a background turn, the switch takes effect
when `--resume` collects the completed result. In an interactive session, type
`/model gpt-6.1-terra` before your next message.
[Interactive commands](text-fidelity.md#instructions-from-a-json-file)

Use a fork when you want to keep both versions of the conversation.

```sh
kingogpt-session --fork-from state/design.json \
  --session state/sol-review.json --model gpt-6.1-sol 'Offer an independent review.'
```

Older session files need their original alias. Continue once with that alias
to save it, or pass it as `--fork-source-model` when forking an older file.

The source and branch use the same gateway. API callers can switch models
using `previous_response_id`, including when their stored history has been
compacted. The gateway reissues inherited checkpoints for the new alias. A
checkpoint supplied directly in `input` remains bound to its issuing alias.
Named Conversations retain their items and rebuild their checkpoint as needed
when the model changes.

## Native client and route settings

The standalone solver and Python client default to GPT-6.1 Sol and read the
same `KINGOGPT_NATIVE_MODEL_CONFIG` setting. Python callers can override the
environment by passing a `NativeModelConfig` to `KingoGPTClient`. Each selector
has its own saved thread for a given session key and system prompt. In a live
text probe, `gpt-6.1-terra` completed arithmetic and recalled a project label
on a follow-up in the same native chat.

For GPT-6.1 Terra with images or documents, set
`KINGOGPT_UPSTREAM_MODE=playground_vision`. Terra uses native hosted inspection
for attachments and ordinary Playground for text. The legacy `chat` and
`auto` modes are available for GPT-6.1 Sol and the previous GPT-5.2 selector.
Other selectors require text-only `playground`.

To keep GPT-5.2 after upgrading, set

```bash
export KINGOGPT_NATIVE_MODEL_CONFIG='{"provider":"azure","model_name":"gpt-5.2","deployment_name":"gpt-5.2-gs-2025-12-11"}'
```

An omitted selector now selects GPT-6.1 Sol. Restart the server after changing
its configuration or upgrading the source.

`GET /v1/models` and model retrieval include this optional gateway extension:

```json
{"kingogpt":{"native_model":{"requested_selector":{"provider":"azure","model_name":"gpt-6.1-sol","deployment_name":"gpt-6.1-sol"},"identity_source":"server_configuration","independently_attested":false}}}
```

This describes the selector sent upstream, rather than an independently attested
model identity. It does not establish native sampling, reasoning or token usage
support. Responses continue to report the configured public alias.

The November 10 update verified the new selector against the live service and
updated the attachment upload route. See [current site observations and
verification](site-update-20261110.md).

## Reasoning effort on GPT-6.1 Sol and Terra

For GPT-6.1 Sol and Terra, clients can choose `low`,
`medium`, or `high` with `reasoning: {"effort": "high"}` on Responses or
`reasoning_effort: "high"` on Chat Completions. The override applies to the
current request, including its internal search and repair calls. A later
request chooses its own effort, including when it continues a stored response.
This works for text and for images or documents routed through
`playground_vision`. GPT-6.1 Sol also supports explicit effort for text in
`chat` mode. Use `playground_vision` when sending images with an explicit effort,
since `auto` routes image-only requests through legacy chat.
[OpenAI request fields](https://developers.openai.com/api/docs/guides/reasoning)

For a native chat turn, pass `--reasoning-effort high` to the CLI or
`reasoning_effort="high"` to `KingoGPTClient.chat()`. You can change the effort
on the next turn while keeping the same session key and conversation. Omitting
effort on a native chat turn uses the upstream default.

For a persistent change in Responses, add a
`{"type":"configuration_update","reasoning":{"effort":"high"}}` input item.
Continue with `previous_response_id`, a Conversation, or the same item in
replayed history. The latest update wins independently for effort and
`text.format`. A text update can set a JSON schema or return the conversation
to plain text. Responses report the request-level `reasoning` and the effective
`text` configuration. To compact a history with updates, use
`compaction_trigger` in Responses and replay the settings after the checkpoint.
[KingoGPT compaction guide](compaction.md#explicit-trigger-in-responses) ·
[OpenAI conversation configuration](https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation)

Set `KINGOGPT_NATIVE_REASONING_EFFORT` to choose a server-wide default. Omitting
both request and server values leaves the choice to the upstream service.
Text requests use this setting in each supported mode. A media request without
an explicit effort uses the upstream default. Model metadata
reports the server setting as `kingogpt.native_model.requested_reasoning_effort`.

The website's request builder places a selected reasoning effort under
`llms.model_config.reasoning_effort`. A live m1 Playground probe using the
GPT-6.1 Sol selector completed the same arithmetic task with the field omitted
and with `low`, `medium`, or `high` supplied. The task did not complete with
`none` or an invalid value. The successful responses exposed no reasoning-token
counts. Whether the accepted values change the model's reasoning remains
unverified.
[Website request builder](https://kingogpt.skku.edu/_next/static/chunks/pages/_app-9ea91f05495830ea.js)

A paired m1 Playground run with the GPT-6.1 Sol selector used the same prompts
for `low` and `high`, varied their order, and checked integer answers against
enumerated solutions. Both values answered all six tasks correctly. Median
request time was 5.47 seconds at `low` and 10.23 seconds at `high`. The hardest
counting problem took 68.48 and 98.80 seconds respectively. These six pairs
show a latency difference on those requests. They provide limited evidence
about accuracy on other tasks.

## Earlier catalog observations

On 2026-10-22 the authenticated unfiltered website catalog returned nine model
records, while its `usageScope:AI_TOOL` filter returned zero. Catalog-derived
GPT-5.2, GPT-5.1 and GPT-4.1 selectors each completed a fresh nonce/arithmetic
text fixture through Playground. The catalog's literal `gpt-5 mini` selector
returned HTTP 400 (`azure model not provided`). These are account-, route- and
time-specific observations; listing a model is insufficient evidence that it
works. No catalog record is automatically advertised as an API model, and no
upstream rejection triggers fallback to the default model.

The October 26 recheck returned the same 9 unfiltered records and zero AI_TOOL records.
The public query builder and native Playground request schema remain unchanged.
GPT-5.2's catalog-level `reasoning` flag is false, while its selected resource's flag
is true. The UI still serializes only the existing three selector fields; neither
flag establishes a selectable reasoning effort or native accounting. No new model
generation or selector change was made in this recheck. See the current
[upstream controls/metering observations](upstream-analysis-20261020.md).
