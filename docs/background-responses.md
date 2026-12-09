# Background Responses

`POST /v1/responses` accepts `background: true`. It validates the request and
local upload references, saves a queued response and schedules inference under
the existing concurrency limit. Remote inputs are fetched by the background
worker; their actual bytes are captured before native inference. The returned
response ID can be polled with `GET /v1/responses/{id}`.

```python
import time

response = client.responses.create(
    model="kingogpt", input="Analyze this report.", background=True,
)
while response.status in ("queued", "in_progress"):
    time.sleep(0.5)
    response = client.responses.retrieve(response.id)
if response.status == "completed":
    print(response.output_text)
```

Generation belongs to the API service after acceptance. Disconnecting the
creating client or a stream reader leaves it running. Caller functions are
returned to the application; background processing adds no function execution
or autonomous agent loop. Existing bounded validation retries still apply.

## Cancellation and deletion

`client.responses.cancel(id)` returns a cancelled response when the request is
queued or in progress. Repeating cancellation returns the same terminal state;
a completed/failed response keeps its existing state. Only background responses
can be cancelled by ID. A foreground request uses connection cancellation.

Cancellation signals the owning worker, closes its inference HTTP connection
and ends stream readers. The acknowledgement/polling object carries cancelled
status and any already recorded partial output, with unfinished items marked
incomplete. Cancellation does not emit a successful completion event. Native
service retention and computation after HTTP closure are separate from gateway
state; the selected Playground route has no verified thread-stop RPC.

Deleting an active response also signals cancellation and removes its record,
inputs and events. A late worker result cannot recreate a deleted or cancelled
response. Callers sharing a configured API key share their response namespace,
as for normal stored Responses.

## Streams and resumption

Create with both `background=true` and `stream=true` to retain a replayable
stream. Each event has a durable sequence number. Reconnect using
`GET /v1/responses/{id}?stream=true&starting_after=<last_sequence>`; omitting the
cursor starts at the first event. A cursor excludes the event it identifies.
Replay follows the same request and item IDs and starts no new generation.
Only background responses originally created with streaming can be replayed.

Queued and in-progress responses have null usage until completion. Validated
function/schema/image decisions retain their existing buffering: no call is
published before the whole decision validates. Text output can be recorded
incrementally. Failure is represented by a failed response/error and a
`response.failed` event. After explicit cancellation, clients use the cancellation
acknowledgement or polling to obtain the terminal object; a stream ends without
a fabricated successful completion.

## Retention and worker failure

Normal `store=true` retention uses the configured Responses lifetime, beginning
when background work terminates. `store=false` still uses temporary local
storage for asynchronous execution/polling and retains the terminal record for
600 seconds. An accepted active job's expiry is renewed while its worker lives.
These temporary records can be retrieved/continued during that window, and can
be explicitly deleted earlier. Source snapshots have the same lifetime as the
record. Foreground `store=false` remains stateless.

The SQLite record/event log survives API restarts. Generation itself runs in its
own worker process lifetime. Graceful shutdown marks unfinished work failed and
cancels its HTTP request. An abandoned worker lease expires after 60 seconds;
another instance or a polling request then marks its work failed. Such requests
are not automatically resubmitted: the application decides whether to create
another response. A completed response remains replayable after restart, and
only completed responses are accepted as continuation parents.

`KINGOGPT_MAX_BACKGROUND_JOBS` defaults to 32 queued/running jobs across the
shared database. Capacity exhaustion returns HTTP 429 before remote fetching
or generation. The existing `KINGOGPT_MAX_CONCURRENCY` controls actual active
generation. `KINGOGPT_BACKGROUND_EVENT_BYTES` defaults to 8,000,000 retained event
bytes per response, plus the bounded terminal snapshot/event. If metadata alone
cannot fit, creation returns HTTP 413. A job exceeding the event budget fails
and its HTTP generation is cancelled. These are gateway resource limits.

This implements gateway request lifecycle behavior following the official
[background guide](https://developers.openai.com/api/docs/guides/background).
It does not establish a native KingoGPT job endpoint, real token accounting or
native output-token/sampling controls.
