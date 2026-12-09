# Token usage and provenance

The native streams observed so far do not report tokenizer counters. The gateway
estimates input and output independently using ceil(Unicode characters/4), with
zero for empty strings. The text is the gateway's serialized prompt/instruction
and adapted output. Media, hidden reasoning, native tool work and other internal
generation are not measured. Tool JSON/frame transformations may also differ
from the native generated representation. These are neither billable token
counts nor an output-budget control.

For tool decisions and [text references](native-tool-result-text.md), the estimate
uses the private native completion, rather than the expanded public answer. A
short explicit reference can select a much longer supplied string. Its expansion
does not establish the native tokenizer count or a billing saving.

Every newly generated Chat/Responses usage object has optional extensions:

```json
{
  "token_count_source": "estimated",
  "token_count_method": "unicode_characters_div_4",
  "token_count_scope": "gateway_text_excluding_media_and_hidden_tokens",
  "unreported_token_details": [
    "cached_tokens", "cache_write_tokens", "reasoning_tokens", "media_tokens"
  ]
}
```

These fields are a gateway contract, not official OpenAI schema fields. Compatible
SDKs preserve them as extra fields. Standard Responses detail objects contain
required numeric placeholders, including cache_write_tokens=0. The unreported
list explicitly distinguishes those placeholders from measured zeros. Clients
that ignore extensions still receive the standard estimates; they cannot infer
native accounting from their presence.

Chat streaming returns usage only when stream_options.include_usage=true.
Responses final events and background replay carry the same usage as retrieval.
Stored records preserve their generation-time payload; older records without
the extension are not relabeled after deployment. Model metadata still reports
usage=estimated. Queued/in-progress background usage remains null, not zero.

Hermes reads token_count_source generically without importing this package or
checking model/endpoint names. It persists aggregate source alongside counters:
reported, estimated, mixed, or unknown. Reported means supplied by a provider,
not independently verified usage or a settled invoice. Unlabeled legacy database
rows remain unknown. Hermes also persists per-counter detail coverage for cache
reads/writes, reasoning and media: reported, unreported, partial or unknown. This
coverage survives incremental updates and database reopen. Unlabeled historical
coverage stays unknown; placeholder zero does not become a measured zero merely
because it was saved. CLI, gateway and TUI preserve the distinction.

Current agent instances accumulate costs per call at their historical rates.
An unpriced call keeps total coverage unknown even when another call has a known estimate. A saved
numeric subtotal can therefore be incomplete; neither it nor an initial zero
proves a complete session charge. Fictional pricing fixtures verify arithmetic,
not the native provider's real prices or invoices.

The Oct26 native account role-usage read reported `enabled=false` with null used
credit, maximum credit, usage rate and reset fields. No per-response native
accounting follows from that payload, and disabled/null reporting is not evidence
of free, zero or unlimited usage.

An October 28 read of the native history endpoint returned the exact log and
thread IDs of an earlier synthetic image-generation test, with no token, cache,
cost or usage counters. Selecting its optional `o200k_base` encoder returned an
identical record. The endpoint's `max_tokens` and `encoder` query parameters
therefore do not establish generation-budget enforcement or measured usage.
The deprecated debug-log GET timed out after 25 seconds without returning data;
that timeout establishes neither available counters nor their absence. These
checks generated no new messages and changed no account or service settings.

Compatibility hints such as `prompt_cache_key` are not forwarded to the native
website and do not establish cache affinity, retention, writes or hits. Hermes
can keep its original hint behavior without interpreting the gateway's numeric
placeholders as measured cache use.

OpenAI's [counting guide](https://developers.openai.com/api/docs/guides/token-counting)
states that output/completion usage includes non-visible generated tokens.
Its [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
identifies Responses input_tokens_details.cache_write_tokens. Hermes recognizes
that field while retaining the older alias, with explicit zero taking precedence.
Cache reads/writes are removed from its inclusive prompt total before calculating
the uncached input bucket; reasoning remains an output subset, not extra tokens.

Controlled strict SDK/storage/replay tests verify protocol preservation, not native
billing. Actual native proof must keep that distinction. No local tokenizer or
text truncation is substituted for unavailable native generation controls.
