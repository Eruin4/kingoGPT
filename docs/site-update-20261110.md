# GPT-6.1 and website update, 2026-11-10

Version 0.54 defaults to the website's Azure `gpt-6.1-sol` model and deployment.
The public API alias remains `kingogpt`, so existing clients keep their model
name and base URL. The standalone solver and Python client share the new default.
Explicit GPT-5.2 selectors retain their existing text and media routes; see
[native model configuration](native-models.md) to keep GPT-5.2 or select another
catalog model.

## Website changes

The inspected public build is `Ac2XxjCcAGBuBU91-zynZ`, with application bundle
[`_app-9ea91f05495830ea.js`](https://kingogpt.skku.edu/_next/static/chunks/pages/_app-9ea91f05495830ea.js).
Authenticated catalog reads returned `gpt-6.1-sol` and `gpt-6.1-terra` selectors
whose deployment names match their model names. These are the site's configured
selectors, not independently attested engine identities.

Attachment uploads moved from Athena to Datahub. The previous
`POST /v2/athena/chats/m1/files` now returns HTTP 404. Both synchronous and
asynchronous gateway uploads use `POST /v2/datahub/chats/logs/files`, which
returned HTTP 200 with the same `files: [{id, name}]` metadata contract. Native
file identifiers remain attached to inference requests; file bytes stay out of
the text transcript. Existing native storage/deletion guarantees are unchanged.

The website also added a separate m2 generation protocol. Playground creation
returns HTTP 201 with a handle, then a GET using that handle streams typed
`replies` arrays. A synthetic arithmetic request verified that flow. The gateway
continues using the live-verified m1 POST/SSE inference routes, which still accept
GPT-6.1 Sol and preserve its existing instruction and cancellation behavior.
This patch changes uploads independently of inference transport.

Fresh automatic SSO login with an isolated browser profile and token cache
succeeded through the updated website. The existing login selectors required
no change. No credentials or raw account payloads are included here.

## Playground transport recheck, 2026-11-20

The public app still uses an HTTP 201 creation request followed by a GET stream
for m2 Playground. In the sampled m2 streams, visible output arrived in ordered
`answer` pieces inside `replies` arrays. The final document carried an empty
array, `is_sse_finished=true`, and `finish_reason=stop`. The shared gateway
decoder now accepts those answer pieces as well as its legacy text format.
Status and reasoning pieces stay outside the returned answer.

Both m1 and m2 matched all six paired short instruction-priority controls
across two runs using GPT-6.1 Sol and Terra. The first run's median completion
times were about 1.7 seconds for m1 and 1.5 seconds for m2. The m2 multiline
copy matched once in two attempts, including a match with the shared decoder.
The sampled m2 creation and stream responses exposed no token or cost counters.
The gateway uses m1 for inference and reports estimated usage.
[Public app bundle](https://kingogpt.skku.edu/_next/static/chunks/pages/_app-9ea91f05495830ea.js)

## Continue a website chat from the CLI

The current website route reads a room and a thread from
`/chat/<category>/<room>/<thread>`. The site's authenticated thread lookup
returned one record with its room, thread, owner and deletion status for a
synthetic chat. The CLI verifies those fields before sending a turn from
`--web-chat URL`. It checks the thread in the native reply before printing
the answer. [Public chat route](https://kingogpt.skku.edu/_next/static/chunks/9546-f2dfcdd2f2a6172b.js)

A live GPT-6.1 probe created a synthetic chat through the website's m2
protocol. The CLI recalled its project label, and a subsequent m2 turn
recalled a new label added by the CLI. The thread record reflected all three
turns. The command rejected the link after the disposable thread was deleted.
[CLI usage](../README.md#connect-directly-to-the-native-service)

## Export website history to the gateway

`kingogpt-api-solver --export-web-chat URL` reads an owned thread and writes
its completed question and answer text as JSON Lines. It checks the owner,
room and thread on each page and checks for updates before emitting the file.
The export preserves the stored text, including whitespace and Markdown.
Incomplete turns and website settings stay in the web chat.
[Website log request](https://kingogpt.skku.edu/_next/static/chunks/pages/_app-9ea91f05495830ea.js)

Add `--include-files` to embed the original bytes of supported input documents
and images in their user turns. The command fetches signed downloads through
the website and embeds the file data in the archive. The gateway accepts up
to 20 MB of attachments, with a maximum of eight documents and sixteen images.
A live test preserved a UTF-8 text file and a PNG byte for byte. GPT-6.1 Terra
read both after import and returned the expected facts in validated JSON.
[Supported attachment types](file-inputs.md#processing-and-limits)

`kingogpt-session --history-from` reads this file when starting a gateway
session. Supply JSON rules with `--instructions` and an answer schema with
`--json-schema` when you need them. Later prompts can resume the gateway
session from its saved session file. [Export and import commands](../README.md#connect-directly-to-the-native-service)

## Verification

- All 963 offline regression tests passed, including explicit GPT-5.2 media
  configuration and both upload transports.
- Real SDK Chat streaming preserved a random exact answer from a higher-priority
  instruction despite a conflicting user message.
- Real SDK Responses parsed a strict structured object, and Chat completed a
  validated caller-function request/result loop.
- The default image route and `playground_vision` each read a synthetic image's
  text, two red circles and blue triangle correctly with GPT-6.1 Sol.
- A Responses document request recovered a verification code and inventory from
  an attached UTF-8 file through native hosted inspection.
- Synchronous provider generation also returned the expected arithmetic answer.
- Direct normal-chat image probes also succeeded with explicitly selected
  GPT-5.2 after the upload change.

These probes verify the gateway behavior on this deployment and account. Native
sampling controls, reasoning-effort enforcement, exact token accounting and
independent engine identity remain unverified. The new website's schema mentions
`reasoning_effort`; its presence alone does not establish enforcement, and this
patch does not add new public generation controls.
