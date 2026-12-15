"""Translate OpenAI image inputs to bounded native multipart attachments."""
import base64
import binascii
import json
from pathlib import PurePosixPath
import re
import time

import httpx
import requests

from kingogpt.exceptions import AuthenticationError, BackendError, ImageInputError, FileInputError
from kingogpt.file_inputs import MAX_FILES, file_bytes, prepare_file, resolve_file, snapshot_file
from kingogpt.remote_images import DOWNLOAD_SECONDS, download_image, validate_remote_url

MAX_IMAGE_BYTES = 20_000_000
MAX_IMAGES = 16
ATTACHMENT_TYPES = frozenset({'file', 'input_file', 'image_url', 'input_image'})
NATIVE_UPLOAD_URL = 'https://kingogpt.skku.edu/v2/datahub/chats/logs/files'
MIME_EXTENSIONS = {'image/png':'png', 'image/jpeg':'jpg', 'image/webp':'webp', 'image/gif':'gif'}
IMAGE_MIME_BY_SUFFIX = {f'.{extension}': mime for mime, extension in MIME_EXTENSIONS.items()}
IMAGE_MIME_BY_SUFFIX['.jpeg'] = 'image/jpeg'


def image_url(part):
    value = part.get('image_url')
    if isinstance(value, dict):
        value = value.get('url')
    if not isinstance(value, str):
        raise ImageInputError('Image input requires an image_url string or object with a url.')
    return value


def image_bytes(data, number, mime=None):
    signatures = {
        'image/png':data.startswith(b'\x89PNG\r\n\x1a\n'),
        'image/jpeg':data.startswith(b'\xff\xd8\xff'),
        'image/webp':data.startswith(b'RIFF') and data[8:12] == b'WEBP',
        'image/gif':data.startswith((b'GIF87a',b'GIF89a')),
    }
    detected = next((kind for kind, matches in signatures.items() if matches), None)
    if not detected or (mime is not None and mime != detected) or len(data) > MAX_IMAGE_BYTES:
        raise ImageInputError('Image content does not match its supported MIME type or size limit.')
    return {'name':f'image-{number}.{MIME_EXTENSIONS[detected]}', 'data':data, 'mime':detected}


def inline_attachment_part(data, filename):
    mime = IMAGE_MIME_BY_SUFFIX.get(PurePosixPath(filename).suffix.lower())
    attachment = image_bytes(data, 1, mime=mime) if mime else file_bytes(data, 1, filename=filename)
    encoded = base64.b64encode(data).decode('ascii')
    url = f'data:{attachment["mime"]};base64,{encoded}'
    if mime:
        return {'type': 'input_image', 'image_url': url, 'detail': 'auto'}
    return {'type': 'input_file', 'filename': filename, 'file_data': url}


def validate_detail(part):
    detail = part.get('detail', (part.get('image_url') or {}).get('detail','auto')
                      if isinstance(part.get('image_url'),dict) else 'auto')
    if detail not in ('auto','low','high','original'):
        raise ImageInputError('Image detail must be auto, low, high or original.')


def decode_image(part, number):
    url = image_url(part)
    validate_detail(part)
    match = re.fullmatch(r'data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\r\n]+)', url)
    if not match:
        raise ImageInputError('Use a base64 PNG, JPEG, WebP or GIF data URL, or a public HTTP(S) image URL.')
    mime, encoded = match.groups()
    if len(encoded) > (MAX_IMAGE_BYTES * 4 // 3) + 4:
        raise ImageInputError('Image input exceeds the 20 MB gateway limit.')
    try:
        data = base64.b64decode(encoded.replace('\r','').replace('\n',''), validate=True)
    except (ValueError, binascii.Error):
        raise ImageInputError('Invalid base64 image input.') from None
    return image_bytes(data, number, mime)


def validate_image_part(part):
    if part.get('type') == 'input_image' and part.get('file_id') is not None:
        file_id = part['file_id']
        if not isinstance(file_id,str) or not file_id or len(file_id)>128 or part.get('image_url') is not None:
            raise ImageInputError('Provide exactly one supported image URL or non-empty file ID.')
        validate_detail(part)
        return
    url = image_url(part)
    validate_detail(part)
    if url.startswith('data:'):
        decode_image(part, 1)
    else:
        validate_remote_url(url)


def prepare_images(messages, *, response_input=False):
    """Prepare ordered image/document attachments (legacy helper name retained)."""
    rendered, images = [], []
    total_bytes = 0
    image_count = file_count = 0
    for message_index, message in enumerate(messages):
        content = message.get('content')
        if not isinstance(content,list):
            rendered.append(message)
            continue
        parts = []
        for part_index, part in enumerate(content):
            kind = part.get('type')
            if kind in ('file', 'input_file'):
                file_count += 1
                if file_count > MAX_FILES:
                    raise FileInputError(f'At most {MAX_FILES} file inputs are supported per request.')
                attachment = prepare_file(part, len(images)+1, response_input=response_input,
                                          param=f'messages.{message_index}.content.{part_index}')
                images.append(attachment)
                total_bytes += len(attachment.get('data', b''))
                if total_bytes > MAX_IMAGE_BYTES:
                    raise FileInputError('Total attachment bytes exceed the 20 MB gateway limit.')
                fields = part if response_input else part['file']
                label = f'[File attachment: {attachment["name"]}]'
                if fields.get('filename'):
                    # The stable native filename is generated by the gateway;
                    # retain the caller's name as quoted transcript data.
                    label += ' Caller filename: ' + json.dumps(fields['filename'], ensure_ascii=False)
                parts.append({'type': 'text', 'text': label})
                continue
            if kind not in ('image_url','input_image'):
                parts.append(part)
                continue
            if image_count >= MAX_IMAGES:
                raise ImageInputError(f'At most {MAX_IMAGES} image inputs are supported per request.')
            image_count += 1
            if part.get('type') == 'input_image' and part.get('file_id') is not None:
                image = {'name':f'image-{len(images)+1}', 'file_id':part['file_id']}
                images.append(image)
                parts.append({'type':'text','text':f'[Image attachment: {image["name"]}]'})
                continue
            url = image_url(part)
            if url.startswith('data:'):
                image = decode_image(part,len(images)+1)
            else:
                validate_image_part(part)
                image = {'name':f'image-{len(images)+1}', 'url':url,
                         'param':f'messages.{message_index}.content.{part_index}'}
            total_bytes += len(image.get('data',b''))
            if total_bytes > MAX_IMAGE_BYTES:
                raise ImageInputError('Total attachment bytes exceed the 20 MB gateway limit.')
            images.append(image)
            parts.append({'type':'text','text':f'[Image attachment: {image["name"]}]'})
        rendered.append({**message,'content':parts})
    return rendered, images


async def resolve_images(images):
    """Fetch only after the whole API request has passed structural validation."""
    total = sum(len(image.get('data',b'')) for image in images)
    if total > MAX_IMAGE_BYTES:
        raise ImageInputError('Total image inputs exceed the 20 MB gateway limit.')
    deadline = time.monotonic() + DOWNLOAD_SECONDS
    resolved = []
    downloaded = {}
    for number, image in enumerate(images,1):
        if 'url' not in image:
            resolved.append(image)
            continue
        if image.get('kind') == 'file':
            decoded = await resolve_file(image, number, MAX_IMAGE_BYTES-total, deadline,
                                         data=downloaded.get(image['url']))
            downloaded[image['url']] = decoded['data']
            if total + len(decoded['data']) > MAX_IMAGE_BYTES:
                raise FileInputError('Total attachment bytes exceed the 20 MB gateway limit.', param=image['param'])
            total += len(decoded['data'])
            resolved.append(decoded)
            continue
        try:
            if image['url'] not in downloaded:
                downloaded[image['url']] = await download_image(image['url'], MAX_IMAGE_BYTES-total, deadline=deadline)
            data = downloaded[image['url']]
            if total + len(data) > MAX_IMAGE_BYTES:
                raise ImageInputError('Total image inputs exceed the 20 MB gateway limit.')
            decoded = image_bytes(data,number)
        except ImageInputError as exc:
            raise ImageInputError(str(exc),param=image['param']) from None
        total += len(data)
        resolved.append(decoded)
    return resolved


def response_attachment_parts(item):
    if item.get('type') in ('function_call_output', 'custom_tool_call_output'):
        content = item.get('output')
    elif item.get('role') == 'user':
        content = item.get('content')
    else:
        return []
    return [part for part in content if part.get('type') in ATTACHMENT_TYPES] if isinstance(content, list) else []


def snapshot_response_images(items, images, *, response_input=False):
    """Store the observed image bytes so expiring/changing URLs cannot alter history."""
    result = []
    if response_input:
        start = next((index + 1 for index, item in enumerate(items) if item['type'] == 'compaction'), 0)
        if start:
            # A signed window already contains snapshots. Only the suffix is
            # mutable, and its media come last in the expanded window.
            result, items = items[:start], items[start:]
            count = sum(len(response_attachment_parts(item)) for item in items)
            images = images[len(images) - count:]
    images = iter(images)
    for item in items:
        is_tool_output = response_input and item.get('type') in ('function_call_output','custom_tool_call_output')
        field = 'output' if is_tool_output else 'content'
        content = item.get(field)
        if (item.get('role') != 'user' and not is_tool_output) or not isinstance(content,list):
            result.append(item)
            continue
        parts = []
        for part in content:
            if part.get('type') in ('file', 'input_file'):
                parts.append(snapshot_file(part, next(images), response_input=response_input))
                continue
            if part.get('type') not in ('image_url','input_image'):
                parts.append(part)
                continue
            image = next(images)
            if image_url(part).startswith('data:'):
                parts.append(part)
                continue
            value = 'data:'+image['mime']+';base64,'+base64.b64encode(image['data']).decode('ascii')
            copy = dict(part)
            if isinstance(copy.get('image_url'),dict):
                copy['image_url'] = {**copy['image_url'],'url':value}
            else:
                copy['image_url'] = value
            parts.append(copy)
        result.append({**item,field:parts})
    return result


def uploaded_files(response, expected):
    if response.status_code in (401,403):
        raise AuthenticationError(f'Image upload failed: HTTP {response.status_code}')
    if response.status_code != 200:
        raise BackendError(f'Image upload failed: HTTP {response.status_code}')
    try:
        data = response.json()
    except ValueError:
        raise BackendError('Image upload did not return valid metadata.') from None
    files = data.get('files') if isinstance(data,dict) else None
    if (not isinstance(files,list) or len(files) != expected
            or any(not isinstance(f,dict) or not f.get('id') or not isinstance(f.get('name'),str) for f in files)):
        raise BackendError('Image upload returned incomplete file metadata.')
    return files


def upload_images(token, images):
    with requests.post(NATIVE_UPLOAD_URL,
            headers={'Authorization':'Bearer '+token},
            files=[('files',(i['name'],i['data'],i['mime'])) for i in images],
            timeout=(10,60), allow_redirects=False) as response:
        return uploaded_files(response,len(images))


async def upload_images_async(token, images):
    async with httpx.AsyncClient(timeout=httpx.Timeout(60,connect=10),follow_redirects=False) as client:
        response = await client.post(NATIVE_UPLOAD_URL,
            headers={'Authorization':'Bearer '+token},
            files=[('files',(i['name'],i['data'],i['mime'])) for i in images])
        return uploaded_files(response,len(images))
