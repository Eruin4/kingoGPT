# Native image analysis

`KINGOGPT_UPSTREAM_MODE=playground_vision` selects the site's Playground image
analysis path. Text requests use the ordinary native-instruction text route;
image requests additionally enable the upstream's hosted code interpreter to
inspect the already uploaded image. This capability was found and tested through
the site's real frontend contract. It creates no account setting or permission.
Document inputs also use this hosted inspection route and final-answer boundary;
see [file inputs](file-inputs.md) for their shapes, routing and independent limits.

The upstream executes its own inspection code in its hosted environment. The
gateway remains an HTTP/API translator: it never evaluates code, edits caller
files, executes caller functions or runs an agent loop. Hermes retains its own
loop and tools. Native inspection is restricted by instruction to observing the
supplied images/documents; client functions remain validated JSON decisions for the caller.

This path delivers system/developer instructions through the native instruction
field, including for images. The older normal-chat image path serializes them in
the conversation and has failed role/format conflict probes. `auto` retains that
legacy image route; select `playground_vision` to use native image instructions.
`chat` and text-only `playground` remain available explicitly.

## Final-answer transport

The native service renders inspection code as leading Python code fences in its
text stream. It does this even when told to return JSON only. A JSON string
transport wrapper also introduced double escaping on a caller literal that the
ordinary text route returned correctly, so that protocol was rejected.

Each image request instead creates unpredictable final-answer delimiter tags.
The model places the actual answer, unchanged, between those tags. The gateway
accepts only complete leading native Python fences followed by exactly one
matching final-answer frame, with no surrounding prose. It does not search for
arbitrary JSON in a failed answer, interpret code, or decode a caller string a
second time. Tags, fences, HTML comments, Unicode and leading/trailing whitespace
inside the final payload remain data. Ambiguous, truncated or missing boundaries
receive bounded repair, then a protocol error rather than partial success.

Both Chat and Responses buffer image answers until framing and any caller schema
or function decision validate. Inspection code, frame markers and invalid partial
decisions are never streamed to the client. Text-only requests keep immediate
text deltas. A plain Chat stop sequence applies to the validated final image
answer; native inspection has already completed on this buffered path.

This mode can take longer than ordinary vision because the upstream may run
multiple inspection steps. It respects the existing request deadline. Cancellation
closes the HTTP stream and never invokes the normal-chat stop RPC on Playground's
placeholder thread ID. Local Responses image snapshots and continuation remain
independent of that native thread. Usage counts remain estimates and include
generated transport/inspection text; they are not native billing information.

Model metadata reports `instruction_delivery.images: native_instruction`,
`image_processing: native_code_interpreter` and
`image_streaming: buffered_validated` when this mode is selected.

Raw native probes passed image facts under a conflicting user instruction,
literal whitespace/comments, Unicode/code fences and a validated client function
decision. Server regression tests cover both endpoints and streams, boundary
ambiguity, bounded repair, schema/function validation and cancellation. No claim
of perfect generative instruction following or native output-token limits is made.

## Response frame placement

The request-specific response delimiter is supplied after the native transcript;
the instruction describing it stays stable. See [media frame prefixes](media-frame-prefix.md)
for strict validation, storage, repair and cache-measurement limits.

Successful native uploads are reused only within the current API request's
generation chain. See [native upload reuse](native-upload-reuse.md) for exact
attachment/credential matching, cleanup and measured lifetime limits.


## PDF OCR coordinates

PDF requests additionally guide the hosted inspector to use the dimensions of
the actual rendered page, retain complete OCR line bounds with padding, and
expand crops when text touches a boundary. A fixed crop height can clip a
heading when the rendering DPI changes. This guidance applies when OCR is
needed; it does not add OCR, a local document renderer or a caller executor to
the API server. It supplies no expected heading values and never rewrites an
answer to match a fixture. JSON/schema validation still does not establish
semantic accuracy, and model errors remain possible. Text-only, image-only and
non-PDF document requests keep their existing native instructions.

The PDF guidance also asks the hosted inspector to promote pixel channel arrays
before arithmetic, scale detection thresholds to the rendered image and verify
counts/vertices against the whole page. Casting after unsigned addition or
subtraction cannot recover values that already wrapped. This responds to actual
native inspection code; it does not introduce local code execution or expected
object counts into the request. It is generative guidance, not a guarantee of
correct counting or OCR.

The same PDF policy applies after uploaded-file materialization and URL download,
including extensionless URLs whose type is discovered from their bytes. It is
added once per prepared request. Its full text is included in the query bound
and estimated prompt usage; a PDF discovered after download that now exceeds
the native character limit fails before inference or a foreground stream starts.
Non-PDF documents keep their existing instructions.
