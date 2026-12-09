# Image inputs

Chat Completions accepts `image_url` parts and Responses accepts `input_image`
parts. Both support inline base64 data URLs and public HTTP(S) image URLs:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1")
response = client.responses.create(
    model="kingogpt", store=False,
    input=[{"role": "user", "content": [
        {"type": "input_text", "text": "Describe the image."},
        {"type": "input_image", "image_url": "https://www.python.org/static/img/python-logo.png"},
    ]}],
)
print(response.output_text)
```

This follows the documented [OpenAI image input shapes](https://developers.openai.com/api/docs/guides/images-vision).
The gateway validates the API request before any download, obtains image bytes,
uploads them through the native KingoGPT file route and sends the returned file
IDs with the inference request. Image URLs, signed query strings and base64 data
are not inserted into model text. Text placeholders preserve attachment order.
The server never executes image contents or client functions.

## Gateway limits

- PNG, JPEG, WebP and GIF inputs; supported MIME signatures are checked.
- At most 16 images and 20 MB of image bytes in the effective request context,
  counting repeated attachments. These are gateway limits, not OpenAI limits.
- URL length at most 8192 characters; at most three redirects per image.
- A shared 30-second download deadline for the request, with five-second DNS,
  connect and read bounds. A cancelled read stops at its next read boundary.
- Servers are asked for identity encoding. Other HTTP content encodings are
  rejected; use an unencoded image resource or an inline data URL.

Duplicate URLs share one download within the request. No download cache is
shared between callers or requests. `detail=auto|low|high|original` is accepted
as an advisory hint; preprocessing remains controlled by the native service.

## URL and network behavior

Image URLs must use HTTP or HTTPS without embedded credentials. Loopback,
private, link-local, shared, multicast and reserved addresses are rejected,
including mixed public/private DNS results and private IPv4 addresses embedded
in IPv6. Every redirect is validated and resolved again before contacting it.
The connection uses the selected public IP literal to prevent a second DNS
lookup from changing the destination. The HTTP Host header, TLS SNI and
certificate hostname checks still use the original hostname.

Environment proxy and NO_PROXY settings are selected for the original URL.
Connections use those routes with the pinned IP destination; a proxy denial
does not trigger a direct-route fallback. A restricted proxy must permit that
pinned destination. Proxy credentials stay on the proxy connection. Configured
Requests/SSL CA files or directories remain in effect, and origin and HTTPS
proxy certificates are checked against their respective hostnames. This uses
[urllib3's documented custom SNI and proxy interfaces](https://urllib3.readthedocs.io/en/stable/advanced-usage.html),
with urllib3 2.8 or newer to keep origin and proxy TLS policies separate.

API authorization, native KingoGPT tokens, ambient netrc credentials, cookies
and referer headers are not forwarded to image hosts. Download errors omit URL
query strings, credential-bearing exceptions and response bodies. Failed image
downloads return HTTP 400 with `invalid_image_url` before streaming starts;
they do not invoke the model.

## Stored image context

A stored Response captures the downloaded bytes as an inline data URL, retaining
the detail hint. Listing input items returns that canonical image snapshot.
Continuation uses it without refetching an expired or changed source URL.
Snapshots follow the [same retention and deletion rules](responses-storage.md)
as their Response. Chat Completions uses the image inputs supplied by each request;
`store=true` also captures their bytes for retrieval through the stored completion's
input-message endpoint. It does not automatically append them to later requests.

Real native SDK probes have checked two distinct images in both orders, a repeated
image pair and continuation from a stored first image to a second image. These
checks establish those cases; the configured 16-image limit is not a claim that
every native model reliably distinguishes sixteen images.
