# Credential coordination

The API is an inference gateway. Credential maintenance stays inside its
transport layer; Hermes uses HTTP and owns its original agent/tools/session loop.

Two controlled races reproduced before0.20:

- Two independent callers rejected the same old token and each renewed it.
- A client completed inference with an old cache snapshot, then saved its native
  session and restored the old credentials over a peer's newer token.

Atomic file replacement prevented partial JSON, but did not coordinate these
read/modify/write operations.0.20 adds stable private sidecar locks around cache
renewal and completed-session patches. The holder rereads the latest cache.
A different token with more than300seconds left can satisfy a caller that
rejected the old token; the same rejected token must renew even before expiry.
JWT expiry is only a local freshness hint. Profile lookup and native requests
still validate authentication with the service.

The gateway shares one validated upstream identity across its configured model
aliases. A Sol or Terra request can reuse a fresh result for up to 60 seconds.
If concurrent requests reject the same token, the first refresh publishes a
new identity for the others to use. Each request still carries its selected
model and reasoning settings. Each gateway instance owns its in-memory cache.

Browser capture uses a second lock for its resolved profile directory. Different
caches therefore cannot open the same persistent browser profile concurrently.
The public async capture function owns the cache lock itself; the synchronous
solver passes an explicit held guard instead of recursively locking that cache.
Only a held guard for the current process and cache is accepted. Async waiting
polls nonblocking OS locks and is cancellable without a detached acquisition
thread. OS descriptors release ownership after cancellation or process exit;
sidecars remain to keep all waiters on the same lock inode.

Session persistence rereads under that cache lock and modifies only its own
session key, the latest room/thread markers and a missing default room. It never
writes the inference-start credential snapshot back. Different session keys
coexist. Concurrent inference using the same native session is still the
caller's responsibility; the last completed write supplies its stored state.

Capture's deadline includes waiting for cache/profile ownership and browser work;
browser close can take another five seconds. The synchronous solver separately
bounds its initial cache wait by token_refresh_timeout, HTTP renewal by its
connection/read timeouts, and browser fallback by the capture deadline. This is
not one total end-to-end solver deadline. Authentication failures remain
credential-safe503 upstream_authentication_error responses at the API boundary.

These are local filesystem coordination semantics for cooperating implementations,
not distributed locking or protection against older processes/raw cache editors.
Cache paths use the resolved parent directory and filename, matching atomic
pathname replacement. Browser directory paths resolve fully. Sidecars are0600;
never unlink them while users of the cache/profile are running. Unix tests use
actual separate processes, termination, directory aliases and async cancellation.
The Windows byte-lock implementation has not been run in this deployment.

On2026-10-21, the freshly downloaded public app asset matched the earlier SHA256
b9aba63e8d208a6da0cd83ee5fa90c09f91d949ca9870b41d3acfb06ac653c29.
It still posts accessToken and refreshToken to/token/refresh with
publicRuntimeConfig.LOGIN_URL. The public page resolves that base to
https://kingogpt.skku.edu/identity. No new authentication endpoint was inferred.
The concurrency tests use synthetic tokens and a simulated HTTP refresh; they
do not establish expired-token renewal behavior at the real endpoint. Earlier
production browser login evidence is separately scoped.

Validation also retained a live literal-copy failure: a separate HTTP inference
omitted two requested trailing spaces. That call's raw native text was not
recorded, so its cause is unproven. A subsequent single native call records its
raw result, provider chunks, API stream and SDK output together; all match,
including the requested whitespace. This proves preservation in that call,
not universal literal instruction following or a repair of the earlier failure.
Native generation controls and real usage accounting remain unestablished.
