# Native uploads within one API request

The native provider reuses a successfully uploaded media batch within a single
public request's generation chain. Schema/frame repair, hosted schema discovery
and optional prose regeneration can therefore use the same uploaded file IDs.
Multiple Chat Completions choices also share one upload while each choice runs
its own native generation. This applies to both streaming and nonstreaming
requests.
Caller functions still execute in the client. This changes no original Hermes
loop, toolset, prompt, memory, compression or caching policy.

The scope belongs to the provider and current request context. A match requires
the exact credential and ordered multipart inputs: filename, MIME type and bytes,
including duplicate occurrences. A changed credential or attachment batch causes
a new upload. Authentication rejection explicitly discards scoped metadata before
refresh; files are uploaded under the refreshed credential. Existing transient
transport retry, output-emission and error policies remain unchanged.

Upload metadata is copied when saved and retrieved. Request completion, failure
or cancellation clears the scope, including contexts inherited by child tasks.
Concurrent public requests, stored Responses continuations and subsequent client
turns upload independently. Direct provider calls without an API request scope
also remain independent. Native file IDs, credentials and upload state are not
stored in public input history or persistent cache records.

Actual native research uploaded owned PNG/PDF/mixed batches once per condition
and used each batch twice. The six queries accepted those uploads. Downloading
the four distinct owned native files after both generations returned bytes
exactly equal to the originals. Upload metadata exposed id/name; the observed
own-file getter additionally exposed a download URL, with no explicit expiry.

On November 20, a stored gateway Responses follow-up on GPT-6.1 read the
original upload ID and returned a value that the previous answer had omitted.
A synthetic request carrying a nonexistent ID instead returned HTTP 500 with
the generic message `unknown error`. That error gives the gateway no reliable
signal for reuploading an expired file. Reuse stays within one request; the
gateway uploads the stored input bytes again on subsequent turns.

In the same live check, each two-choice Chat Completions request made one
physical upload. Both streamed Playground choices returned the exact tag in
a synthetic PDF. Both normal-chat choices identified a synthetic red image
and added headings or emoji to the requested plain-text answer.

Native content accuracy is a separate unresolved concern. The typed research
retained two strict failures among six observations (a triangle called a square
and incorrect PDF headings). Earlier untyped/typed research failures are also
retained. Request-scoped metadata reuse neither verifies native facts nor repairs
them. There is no new retry on unrelated permanent backend errors and no guessed
expiry period. Successful short repeated reads do not prove indefinite validity.

The strict response-frame parser and per-request random suffix are unchanged.
Real cached-token metering, cache-hit rates, latency and billing gains have not
been established. Fewer upload calls within tested multi-generation requests is
the directly measurable improvement.
