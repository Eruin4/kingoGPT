# Nullable default controls

Chat Completions and Responses accept `stream: null` as nonstreaming output and
`parallel_tool_calls: null` as the enabled default. Omission and explicit null
produce the same effective operation catalog and constraints. Responses returns
`parallel_tool_calls: true` in initial, completed, stored and background metadata.
Explicit false keeps the serial-call constraint. A forced named tool still
requires exactly one operation. `stream_options` requires `stream: true`.

Chat Completions accepts `n: null` as its default single completion choice.
Boolean values are invalid for `n`; Python's `True == 1` does not make JSON true
a valid choice count. Validation rejects them before media preparation,
inference or persistence. Supported completion count remains one.

The nullable controls previously failed with HTTP400, while `n: true` incorrectly
passed validation. Accepting null also requires consistent default projection:
truth-testing null as false would incorrectly disable the batch catalog and
report false in Responses metadata. A shared effective parallel-control default
now governs prompt preparation, Responses conversion and public metadata.
Caller input/history is preserved; the request dictionary is not rewritten.

Current official Python references describe these request controls with nullable
types: [Chat creation](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)
and [Responses creation](https://developers.openai.com/api/reference/python/resources/responses/methods/create).
The installed3.31SDK declares Chat parallel_tool_calls as bool, while the fetched
current reference permits null; its runtime still transmits explicit null.
Responses parallel_tool_calls, streaming defaults and Chat n also have nullable
SDK signatures. Original SDK3.31 is retained; tests exercise actual wire bodies
and strict returned models without modifying SDK types.
