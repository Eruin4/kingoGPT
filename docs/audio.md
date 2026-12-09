# Speech and transcription

The gateway exposes the existing authenticated KingoGPT audio service through
OpenAI-compatible endpoints. Hermes's existing OpenAI voice tools can call them
over HTTP; no KingoGPT package or second agent loop is needed in Hermes.

| Endpoint | Default public model | Supported parameters |
| --- | --- | --- |
| `POST /v1/audio/speech` | `kingogpt-tts` | `input`, `voice`, `response_format`, `speed`, `stream_format=audio` |
| `POST /v1/audio/transcriptions` | `kingogpt-transcribe` | Multipart `file`, `prompt`, `language`, `temperature`, `response_format=json/text`, `stream=false` |

Both require `model`. Public aliases are derived from `KINGOGPT_MODEL_ID` by
appending `-tts` and `-transcribe`. `/v1/models` lists the text alias first,
followed by both audio aliases; retrieval describes each endpoint and limits.
Audio aliases cannot be used for Chat Completions or Responses.

```python
import os
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["OPENAI_API_KEY"])
audio = client.audio.speech.create(
    model="kingogpt-tts", voice="alloy", input="Hello from the audio gateway.",
    response_format="mp3",
)
Path("speech.mp3").write_bytes(audio.content)
with open("speech.mp3", "rb") as source:
    print(client.audio.transcriptions.create(model="kingogpt-transcribe", file=source).text)
```

Speech input is nonempty valid Unicode, at most 4096 Unicode code points; the
JSON body is bounded to 32 KiB. Voices are `alloy`, `echo`, `fable`, `onyx`,
`nova` and `shimmer`. Output formats are MP3 (default), Opus in Ogg, AAC in ADTS,
FLAC, WAV and raw PCM. WAV/PCM use 24 kHz mono signed 16-bit little-endian samples.
Speed is a finite number from 0.25 to 4. Responses contain buffered binary audio;
SDK streaming wrappers can read the response but generation is not streamed.
SSE speech, custom voices and `instructions` are rejected before generation.

The native speech route returned a decodable MP3 on 2026-10-23. Its requested
WAV response lacked a WAV header and failed independent decoding, so the gateway
always requests MP3 and uses fixed FFmpeg arguments for format and tempo changes.
Default MP3 at speed 1 passes through the actual native bytes. Install FFmpeg
on the server for other formats or speeds; absence returns HTTP 503 before
generation. No caller command, filter, file path or media URL reaches FFmpeg.
Native output is limited to 64 MiB and converted output to 256 MiB. Conversion
failure returns an error; raw or mislabeled bytes are never a fallback.

Transcription accepts one nonempty file of at most 25 MiB with an extension of
MP3, MP4, MPEG, MPGA, M4A, WAV, WebM, Ogg, AAC or FLAC. This is the gateway's
upload policy; the native model still determines decodability. Filenames must
be basenames of at most 255 characters. Optional prompt text is preserved,
language is a two-letter ISO-639-1 code and temperature is finite from 0 to 1.
The native request always asks for JSON; `response_format=text` returns the
actual transcript text without stripping whitespace. Unknown fields, duplicate
parts, streaming, timestamp/diarization controls, SRT/VTT/verbose JSON and
logprob requests are rejected. Temporary upload files close on validation
failure, cancellation and success. Raw audio is not written to Responses storage.

Authentication, request deadlines and generation capacity are shared with the
existing API. Client disconnects cancel active generation; media subprocesses
are killed and reaped when cancelled. Authentication renews once for a rejected
token, with no general generation retry. Backend bodies and credentials stay
out of public errors. Observed native speech/transcription provided no usage
metering; the gateway invents neither audio token counts nor billing amounts.

The default Azure deployment selectors are
`gpt-4o-mini-tts-gs-2025-12-15` and
`gpt-4o-mini-transcribe-gs-2025-12-15`. Override them at server startup with
`KINGOGPT_SPEECH_DEPLOYMENT` and `KINGOGPT_TRANSCRIPTION_DEPLOYMENT`.
Model metadata reports the requested selector, without independent identity
attestation. There is no fallback to another deployment on rejection.

For Hermes, configure `tts.provider: openai`, `tts.openai.model: kingogpt-tts`,
`tts.openai.base_url` and `stt.provider: openai`,
`stt.openai.model: kingogpt-transcribe`, and `stt.openai.base_url` to the API's
`/v1` URL. The configured STT URL applies with either a config key or an
environment key. Without a config URL, `STT_OPENAI_BASE_URL` remains available
as a startup override. Managed gateway tokens keep their managed origin.
Supply `VOICE_TOOLS_OPENAI_KEY` with the gateway key.
The usual text model, tools, history and voice-provider defaults are unchanged.

The protocol shapes were compared with the official
[speech](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create)
and [transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)
references. These endpoints do not establish support for OpenAI Realtime,
inline Chat audio or every feature of the official audio models.
