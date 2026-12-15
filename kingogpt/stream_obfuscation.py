"""Public SSE padding; never changes model text, arguments or token accounting."""
import json
import secrets

BUCKET_BYTES = 256
MIN_PADDING = 8


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':'))


def stream_json(payload, *, obfuscate=True):
    """Normalize UTF-8 JSON size to a bucket, keeping durable event padding stable."""
    if not obfuscate:
        return _json({k:v for k,v in payload.items() if k != 'obfuscation'})
    if isinstance(payload.get('obfuscation'), str):
        return _json(payload)
    padded = {**payload, 'obfuscation':''}
    size = len(_json(padded).encode('utf-8'))
    length = (-size) % BUCKET_BYTES
    if length < MIN_PADDING:
        length += BUCKET_BYTES
    # URL-safe ASCII requires no JSON escaping; only its length affects the bucket.
    padded['obfuscation'] = secrets.token_urlsafe(length)[:length]
    return _json(padded)


def response_event_json(event, *, obfuscate=True):
    if event['type'].endswith('.delta'):
        return stream_json(event, obfuscate=obfuscate)
    return _json(event)
