# Native file lifecycle observations

Update, 2026-11-10: the old upload route below now returns HTTP 404. The gateway
uses `POST /v2/datahub/chats/logs/files`, as the updated website does. The response
still supplies `files` entries with native `id` and `name`. The remaining October
storage observations are historical; see the [November update](site-update-20261110.md).

Verified against the live website on 2026-10-24. These observations concern the
site's attachment storage, separately from the gateway's [Files API](files-api.md)
and immutable completed-response input snapshots.

## Routes and identifiers

The live build remains `deznAsajYjJTwd-t8jhRP`. Three freshly fetched frontend
assets match the saved analysis byte-for-byte: the application bundle, chat/file
chunk and archive page. Their request code distinguishes these resources:

| Operation | Site route | Identifier |
| --- | --- | --- |
| Upload attachment | `POST /v2/athena/chats/m1/files` | Returns native `id` and `name` |
| Obtain download metadata | `GET /v2/athena/chats/m1/files/{id}` | Native upload UUID |
| Delete an archive association | `DELETE /v2/datahub/chats/logs/files` | UI passes an array of `chatLogFileId` values as `ids` |
| Delete chat thread | `DELETE /v2/datahub/chats/threads/{id}` | Chat thread integer ID |

The archive UI downloads via a record's `fileId`, but deletes via its separate
`chatLogFileId`. The two values are not interchangeable. The archive request
client uses `DATAHUB_URL`; the upload/download client uses `ATHENA_URL`.

## Observed storage behavior

Only generated fixtures were uploaded or used for mutation probes. A direct
`DELETE` of a disposable native upload's resource URL returned HTTP404; subsequent
metadata and content requests still returned its exact bytes. This does not
establish the absence of every possible native deletion route.

Download metadata declares a signed-URL duration of900 seconds. An older generated
fixture still returned fresh metadata and byte-exact content more than ten hours
after its earlier recorded verification. The timed probe also requested the
original URL after its actual deadline: storage returned HTTP403 with an
expiration message. Fresh metadata for the same native ID returned a different
URL and the exact original bytes. Signed-URL expiration therefore does not
establish that the underlying attachment expires or is deleted.

A new normal-chat generation attached a generated PDF to a new thread. Its own
log names `azure`, `gpt-5.2` and `gpt-5.2-gs-2025-12-11`, matching the requested
selector. This is a native reported identity, not independent model attestation,
and does not establish equivalent reporting for Playground's placeholder IDs.

Deleting that exact owned thread succeeded. A later lookup retained its metadata
with `isChatThreadsDeleted=true`, and the uploaded PDF remained downloadable with
the same hash. Native thread deletion is thus soft deletion in this observed case;
it does not prove physical deletion of attachments.

The attempted archive query included only the generated filename and own thread
ID, but returned ten records that did not exclusively match that fixture. The
probe rejected the result without retaining those records or issuing an archive
deletion. An accepted query/filter parameter is insufficient evidence of its
scope. No native upload UUID was passed as a `chatLogFileId`.

## API boundary

The gateway keeps input bytes locally so a stored continuation does not depend
on an old signed URL or an assumed native attachment lifetime. Request-scoped
native upload reuse remains bounded to the original caller, credential and exact
attachment sequence; these observations do not justify persistent cross-request
native-ID caching.

Local file deletion and expiry remain implemented and tested. General native
attachment expiry, archive-association deletion and physical erasure remain
unverified. Local API success must not be presented as proof that separate
upstream copies were erased. No sampling, reasoning, token-accounting or native
tool capability is inferred from these file probes.

The OpenAI [file creation contract](https://developers.openai.com/api/reference/resources/files/methods/create)
and [file deletion contract](https://developers.openai.com/api/reference/resources/files/methods/delete)
define the compatibility target; site observations are separate evidence.
Raw owned-fixture traces, hashes and scoped results are retained in the task's
`site-lifecycle-20261024` evidence directory. Tokens, signed download URLs and
account profile data are not included in this document.
