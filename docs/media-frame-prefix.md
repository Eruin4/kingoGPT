# Media response frames and reusable prefixes

Actual image/document requests still use a fresh random final-answer delimiter
for each request. The native instruction now describes that protocol without
embedding the random delimiter. A separate API TRANSPORT FRAME block at the end
of the native query supplies this request's opening/closing tags. Original
conversation data precedes that block. Repair feedback is inserted before the
same final block, keeping the expected boundary last and unchanged during repair.

The strict response parser is unchanged: exactly one expected outer frame,
no surrounding prose, no unrelated JSON/code extraction, bounded native Python
inspection prelude, and no guessed marker. The payload within the boundary
retains leading/trailing whitespace, literal backslashes, Unicode, comments and
caller code fences. A frame from another request remains invalid. Caller fake
frame text stays caller data. The existing bounded validation/repair and buffered
media streaming policies remain in force; caller functions execute in the client.

This moves request-specific transport data out of the reusable instruction
prefix. Identical media requests can now have identical instruction strings and
conversation prefixes while retaining independent boundary keys. The complete
native query still differs by its final block. Added transport text is included
in the UTF-16 query bound and existing estimated gateway usage calculation.
Stored input items and original Hermes messages do not gain the transport block.
No parser relaxation, shared frame key, persistent secret, native identity,
client memory/toolset/cache/compression policy or executor is introduced.

Configured playground_vision falls back to Playground for ordinary text without
attachments. Those requests already have stable instructions and do not gain a
media block. Actual media uses vision and the existing native file-upload path.
New upload identifiers or other backend rendering may also affect cache reuse.
Native cache tokens/hits and native usage are not exposed by the observed route;
this change does not establish cache hits, latency improvements or billing gains.
The official [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
explains matching prefixes. Its model-specific cache controls are not claimed
as native KingoGPT capabilities.

Research used unchanged caller bodies with actual image observations, exact
literal copying, fake frame examples and validated caller-tool arguments. Both
the original and suffix prototype passed2/2for each of four conditions. Captured
native wire data separately verifies the instruction/query layout. The final
implementation also retains the original explicit instruction against JSON
quoting/re-encoding. Tests and installed native SDK/image/document probes verify
the final implementation independently of the research observer.
