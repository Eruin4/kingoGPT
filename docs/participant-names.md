# Chat participant names

Chat Completions preserves supplied participant names in the native request.
Named user/assistant messages keep their role, name and original literal content
in existing byte-counted history frames. Caller function results retain their
optional Hermes name alongside call-ID linkage. Operation-decision history also
keeps names. Names never become function selection, execution, or role changes.

A static native Chat interpretation rule identifies name as the literal supplied
metadata field, including opaque participant identifiers. Without this rule,
the first framed candidate still answered null for opaque names in the original
question, despite carrying them in the native query. That negative is retained.
The rule text stays unchanged before and after optional names first appear.
Existing per-request image transport delimiters vary independently; this does
not establish a stable complete native instruction or native cache hits. Legacy flat Chat
queries carry the rule when they contain names. The caller question and provided
name values are not rewritten.

Named system/developer authors stay with their instructions at their original
priority, in order within each role. A name on a user or tool message does not
move that data into native high-priority instructions. Names are JSON metadata;
embedded quotes, line breaks and role-like text stay data. Nameless messages keep
their existing rendering. Existing annotated assistant history remains exact.

Non-string non-null names and invalid Unicode fail at messages.N.name before
media/inference/storage for both streaming flags. The gateway retains its prior
null-as-unspecified behavior so exported stored messages can be replayed.
No undocumented identifier alphabet or length restriction is inferred from the
SDK's string field. Overall native query limits still apply. Stored input is
unchanged, including names; automatic storage IDs are not added to inference.

This is a Chat field. Responses does not gain a nonstandard participant-name
extension. Newly generated answer authors are not guessed from earlier names.
Caller tools, history, memory and execution remain in the original Hermes client.

The actual0.36before request read both opaque body tokens but neither supplied
participant name, with and without caller tools. Separate before/after native
SDK cases verify names and swapped-name controls without putting expected names
into instructions, output schemas or the final question. Unit tests cover
priority, role-like names, literals, exact storage, restart, SDK deliveries,
prefix stability, null compatibility and malformed-name rejection.

Official [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
defines name as participant information for distinguishing authors of the same
role. In the installed official SDKs, the stored-message type inherits an
assistant-only role; strict validation of a stored user-message list fails for
that type. The gateway preserves real input roles. Creation is tested with
strict SDK validation; stored input listing is checked through raw HTTP and
normal SDK parsing. No SDK model rewrite or role coercion is used.
