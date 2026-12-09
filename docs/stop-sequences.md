# Chat text stop sequences

Chat Completions accepts `stop` as a non-empty string or an array of up to four
non-empty strings. Omitted, null and empty-array values leave output unchanged.
The [official Chat Completions contract](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
defines stop strings as excluded from the returned text, with a `stop` finish
reason. This gateway implements matching itself; native upstream support has
not been established.

```python
stream = client.chat.completions.create(
    model="kingogpt",
    messages=[{"role": "user", "content": "Write an answer followed by <END>."}],
    stop=["<END>"],
    stream=True,
)
```

Text before the first completed sequence is returned. Matching is literal,
case-sensitive, supports Unicode and works across arbitrary upstream chunks.
If multiple sequences finish at the same character, the longest match wins.
For overlapping `abcd` and `b`, the latter completes first and returns `a`.
The same rule is used for streaming and completed answers. An unmatched partial
prefix is released when the model finishes. Only a possible matching suffix is
withheld while streaming; unrelated text is sent immediately.
The legacy chat route additionally retains its existing metadata-cleaning buffer.

A streaming match cancels the provider task and closes its HTTP connection
before reporting completion. The normal chat route also performs its existing
bounded native stop cleanup for an observed real thread. Playground's placeholder
thread ID is never passed to that operation. A subsequent request can acquire
the released concurrency slot. With nonstreaming or buffered prose enforcement,
the upstream answer is already complete when matching occurs; no savings in
native generation are claimed for these paths.

`stop` cannot be combined with an active function catalog or JSON/JSON Schema
output: truncating their protocol could produce an invalid operation or violate
the validated-output guarantee. Such requests fail with HTTP 400 before image
downloads or inference. `tool_choice="none"` allows text stopping even if the
caller supplied an unused catalog. Responses has no `stop` request parameter
and continues to reject it explicitly.

Usage remains an estimate. For stopped text the completion estimate reflects
the delivered prefix, not native tokens generated before cancellation. This
feature does not provide sampling controls, an output token budget or native
billing information. Model metadata reports `stop_sequences: gateway_chat_text`.
