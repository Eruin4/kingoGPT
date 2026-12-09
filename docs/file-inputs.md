# Document inputs

Responses accepts `input_file` parts in user messages and
`function_call_output.output` arrays. Chat Completions accepts inline or uploaded
PDF `file` parts in user messages. Both base64 data URLs and bare base64 data are accepted.
Responses also accepts public HTTP(S) `file_url` inputs and uploaded `file_id`
references. See the [Files API](files-api.md) for upload, reuse and lifetime.

```python
response = client.responses.create(
    model="kingogpt",
    input=[{"role": "user", "content": [
        {"type": "input_file", "filename": "report.pdf",
         "file_data": "data:application/pdf;base64," + pdf_base64},
        {"type": "input_text", "text": "Summarize the report."},
    ]}],
)
```

Chat uses `{"type":"file","file":{"filename":"report.pdf","file_data":...}}`.
This follows the endpoint-specific shapes in the official
[file input guide](https://developers.openai.com/api/docs/guides/file-inputs).

## Processing and limits

Files are uploaded to the site's observed file route and inspected through its
native Playground hosted interpreter. The gateway never executes file contents,
macros, caller functions or an agent loop. It validates the request and transforms
attachments; Hermes retains its original agent loop and tools.

`auto` selects native hosted inspection when documents are present.
`playground_vision` also supports them. Explicit legacy `chat` and text-only
`playground` modes reject documents. Text-only requests keep their existing route.
Document answers buffer until the final-answer frame and any schema/function
decision validate, just as native image analysis does. Inspection code is not
returned as a successful caller answer.

- PDF, DOCX, XLSX and PPTX; UTF-8 text/code, Markdown, CSV/TSV, JSON, XML and HTML inputs.
- At most eight files, plus the existing sixteen-image limit. The combined
  file/image bytes in the effective request history must fit within 20 MB.
- These are gateway limits. They do not claim OpenAI's 50 MB file limit or its
  spreadsheet augmentation process.
- Supported signatures, MIME/extension consistency and UTF-8 text are checked.
  OOXML containers must have one matching main document part, root relationships
  and a matching content-type declaration. Identification also works without a
  filename or MIME hint. The gateway reads only bounded content-type metadata;
  it never extracts document bodies, worksheets or slides locally.
- Office central directories are limited to 4 MB and 16,384 entries; content-type
  metadata is limited to 64 KiB. Split/ZIP64 archives, encrypted packages,
  embedded VBA projects, unsupported ZIP compression and XML DTDs are rejected.
  These are gateway validation limits, not a complete document parser or a
  guarantee that every malformed file can be read by the upstream model.
- Caller filenames remain quoted transcript data mapped to generated native
  names. They cannot select a local path on the gateway.
- Responses file `detail=auto|low|high` is an advisory hint; native preprocessing
  and token accounting are not controlled by that hint here.
- Usage remains a transcript/generation estimate. It does not count the native
  extracted document text or rendered page-image context as actual billable tokens.

Remote documents use the existing public-byte downloader: pinned public DNS/IPs,
verified origin TLS/SNI, inherited proxies/CA trust, bounded redirects and a
shared download deadline/byte budget. There is no direct fallback around a proxy
denial. Request/native credentials, cookies and ambient netrc are not forwarded.
Repeated file URLs share a download within a request and count as separate
attachments in the byte budget. Unsupported options and malformed histories fail
before downloads.

Stored Responses retain each file in its original user/tool position, snapshot
remote bytes as inline `file_data`, and preserve call IDs. Continuation uses those
bytes after a URL expires or the server restarts. Opt-in stored Chat retains its
input PDF bytes in the input-message endpoint. It does not append that history to
new Chat requests automatically.

## Evidence and remaining limits

The raw native probes read a CSV sum, a DOCX report and a two-page raster PDF with
colored shapes. One PDF-only probe misread heading characters after using a
partial OCR crop; its failure is retained. A mixed PDF/CSV probe read the same
headings and shapes correctly. Document instructions now request full relevant
pages and caution against inferring characters from cropped OCR, but this does
not guarantee perfect OCR or fact extraction.

The initial DOCX probe returned the exact source phrase including its period;
its assertion had incorrectly expected the phrase without that period. The raw
answer and failed assertion are preserved separately from later SDK proof.

`tests/test_file_inputs.py` checks both endpoint shapes/streams, mixed media,
shared limits, invalid sources/MIME/filenames, safe download failures, stored URL
snapshots/restart and excluded modes. Live SDK evidence is recorded separately
from these mocked transport tests.

The Office probe read two XLSX worksheets, cached formula values and formula
text, plus three PPTX slides and their table. Its first response confused the
archive identifier with a different numeric cell. The failure is retained; a
request naming exact sheet/cell addresses passed. Office-specific instructions
now ask the native reader to distinguish addresses, labels, formulas and cached
values. They do not guarantee correct cell selection or spreadsheet computation.
No OpenAI spreadsheet augmentation, local formula calculation, embedded visual
rendering or full native Office fidelity is claimed. Legacy DOC/XLS/PPT and
ODT/RTF formats remain unsupported.

`tests/test_office_inputs.py` covers real container identification, package
metadata bounds, unsupported/encrypted/macro containers, DTD handling including
UTF-16, unchanged native bytes, endpoint boundaries, uploaded user/tool file
snapshots, remote-byte deduplication and restart/deletion continuation.

The installed Python SDK's stored-Chat-message model still types its content
parts as text/image only. The documented HTTP response also supports `file`.
Use the SDK's `with_raw_response` accessor when inspecting stored PDF input parts
with that SDK version; coercing them through its older model emits serializer
warnings. The gateway preserves the documented file object and original bytes.
