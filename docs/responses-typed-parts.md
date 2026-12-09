# Chat and Responses typed text parts

Chat and Responses message content and their supported tool outputs can carry
arrays of typed parts. When no caller tool is active, the native transcript
preserves part boundaries for multi-part messages, empty single text parts,
prior assistant refusal parts and every array-valued tool result. Length-framed
text keeps empty parts, whitespace, Unicode, and delimiter-looking caller text
distinct. A single ordinary nonempty message-text part and string tool results
keep their existing format. Multi-part system and developer messages retain
their typed parts in the native application-instruction field. Metadata in a
part is history data; this does not implement upstream prompt-cache controls.

Image and file inputs still use the existing ordered native attachments. Their
transcript positions contain the generated attachment placeholders; file bytes
and remote URLs do not become literal prompt text. Stored input items retain the
original public parts, not the internal transcript framing.

This changes how the native model receives structured data; it does not assure
that the model will interpret the parts or copy text correctly. Ordinary text
streaming remains incremental when no tool decision or structured-output
validation requires buffering. Invalid Unicode in text or text-part metadata is
rejected before inference.

The [Chat API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
and [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
describe typed content and function-output arrays.
