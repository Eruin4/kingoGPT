# Reusable Files API objects

The gateway implements `POST/GET /v1/files`, `GET/DELETE /v1/files/{id}` and
`GET /v1/files/{id}/content` for `purpose=user_data`. The official SDK can upload
once and reuse the returned ID in Chat PDF, Responses document or Responses
image inputs, including supported tool-result content arrays.

```python
uploaded = client.files.create(file=open("report.pdf", "rb"), purpose="user_data")
response = client.responses.create(
    model="kingogpt",
    input=[{"role": "user", "content": [
        {"type": "input_file", "file_id": uploaded.id},
        {"type": "input_text", "text": "Summarize this report."},
    ]}],
)
client.files.delete(uploaded.id)
```

For Chat use `{"type":"file","file":{"file_id": uploaded.id}}`; only PDFs
are usable in Chat file parts. Responses images use
`{"type":"input_image","file_id": uploaded.id}`. A file's bytes are validated
for the selected input shape when it is used; uploading opaque `user_data` does
not claim that its format is understood by the native model.

The wire contract follows the official [Files API](https://developers.openai.com/api/reference/resources/files/methods/create),
[listing](https://developers.openai.com/api/reference/resources/files/methods/list)
and [deletion](https://developers.openai.com/api/reference/resources/files/methods/delete)
shapes. Uploads are local resources of this gateway, independent of the site's
native attachment IDs. No model call occurs during upload or CRUD.

## Lifetime and deletion

Files persist until explicitly deleted by default. Optional
`expires_after={"anchor":"created_at","seconds":3600}` sets an expiry between
one hour and thirty days. Retrieval, listing and new inference references omit
expired files immediately. The existing cleanup loop also removes expired blob
bytes. This differs from Responses' separate thirty-day snapshot retention.

IDs, file content, metadata, lists and pagination cursors are scoped by the API
caller's hashed bearer identity. Files share the existing private SQLite database
but occupy a separate table. Private creation permissions, secure deletion and
transactional operations apply to blobs too. Filename strings never become local
paths. Content downloads use attachment disposition and `nosniff`.

Inference resolves IDs after the whole request's structural/options/history
validation and before external URL downloads or native inference. Repeated IDs
share a local lookup but each occurrence counts toward the existing combined
20 MB attachment budget. Missing, expired, foreign and incompatible references
fail with HTTP 400 before generation; file CRUD returns HTTP 404 for unavailable
IDs. Empty lists and missing lookups do not create an unused state database.

Stored Chat/Responses capture the actual observed input bytes, replacing upload
IDs with canonical inline data just as URL input snapshots already do. Deleting
the reusable File object prevents new references to that ID. It does **not**
erase those independently retained completed-input snapshots. Delete the stored
Chat/Response resources to remove their captured bytes too. This local immutable
snapshot policy is explicit; it is not a claim about OpenAI's internal storage.

These deletion and expiry rules apply to the gateway's local objects and bytes.
Inference uploads a separate copy to KingoGPT. Native attachment lifetime and
physical deletion are not established by local CRUD or by a signed download
URL's expiry. A generated native fixture remained downloadable more than ten
hours after its earlier verification, and deleting its own chat thread did not
remove the attachment. See [native file lifecycle](native-file-lifecycle.md) for
the observed routes, identifiers and limits of that evidence.

## Uploads and paging

Multipart parsing accepts one file and the documented purpose/expiry fields.
The file limit is 20 MB, with bounded multipart overhead, field counts/sizes and
the configured request timeout. Truncated requests, disconnects, cancellation and
validation failure close parser temporary files. Authentication precedes parsing.

Files are opaque binary uploads; [document/image input policies](file-inputs.md)
still govern which bytes can be used for inference. Other purposes, training,
Assistants, vector stores and the separate multi-part Uploads API are not enabled
by this resource implementation. The gateway does not claim OpenAI's larger
platform storage or upload limits.

Listing supports `purpose`, `order=asc|desc`, `limit=1..10000` (default10000) and
`after`; descending creation time is the default. Equal-second times have a
stable insertion-order tie breaker. The official SDK's automatic pagination
works across these pages.

`tests/test_files_api.py` covers SDK lifecycle/restart, ownership, expiry,
metadata/content, pagination, mixed image/document/tool references, independent
snapshot lifetime, bounds/auth/timeouts/disconnect cleanup, physical blob removal
and concurrent API instances. Live native proofs are recorded separately.
