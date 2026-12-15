"""Read input files referenced by a verified native chat log."""
import asyncio
from pathlib import PurePosixPath
import re
import time
from urllib.parse import urlsplit
from uuid import UUID

import requests

from kingogpt.exceptions import AuthenticationError, BackendError
from kingogpt.file_inputs import MAX_FILES
from kingogpt.media import IMAGE_MIME_BY_SUFFIX, MAX_IMAGE_BYTES, MAX_IMAGES, inline_attachment_part
from kingogpt.remote_images import download_image


FILE_LINK_ROUTE = 'https://kingogpt.skku.edu/v2/datahub/presigned/chat/{}/source'
SIGNED_PATH = re.compile(r'/v2/datahub/presigned/chat/source/[A-Za-z0-9_-][A-Za-z0-9_.~-]*')


def _attachment_url(token, file_id, timeout):
    try:
        with requests.post(
            FILE_LINK_ROUTE.format(file_id),
            headers={'Authorization': f'Bearer {token}', 'Accept': 'application/json'},
            timeout=timeout, allow_redirects=False,
        ) as response:
            if response.status_code == 401:
                raise AuthenticationError('Chat attachment lookup failed: HTTP 401')
            if response.status_code != 200:
                raise BackendError(f'Chat attachment lookup failed: HTTP {response.status_code}')
            metadata = response.json()['data']
        url = metadata['presignedUrl']
        parsed = urlsplit(url)
        if (metadata['fileId'] != file_id or parsed.scheme != 'https'
                or parsed.netloc.lower() != 'kingogpt.skku.edu' or not SIGNED_PATH.fullmatch(parsed.path)):
            raise ValueError()
        return url
    except (AttributeError, ValueError, TypeError, KeyError):
        raise BackendError('KingoGPT returned an invalid chat attachment link.') from None
    except requests.RequestException:
        raise BackendError('Chat attachment lookup failed: network error or timeout.') from None


class WebChatAttachments:
    def __init__(self, token, deadline):
        self.token = token
        self.deadline = deadline
        self.remaining_bytes = MAX_IMAGE_BYTES
        self.images = self.files = 0

    def input_parts(self, log):
        entries = log.get('files')
        if entries is None:
            return []
        if not isinstance(entries, list):
            raise BackendError('KingoGPT returned invalid chat attachment records.')
        parts = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get('type'), str):
                raise BackendError('KingoGPT could not identify the input attachments for a chat turn.')
            if entry['type'] == 'input':
                parts.append(self._input_part(entry))
        return parts

    def _input_part(self, entry):
        file_id, name = entry.get('id'), entry.get('name')
        try:
            if str(UUID(file_id)) != file_id:
                raise ValueError()
        except (ValueError, AttributeError, TypeError):
            raise BackendError('KingoGPT returned an invalid chat attachment ID.') from None
        if (not isinstance(name, str) or not name or len(name) > 255 or '/' in name or '\\' in name
                or any(ord(char) < 32 or ord(char) == 127 for char in name)):
            raise BackendError('KingoGPT returned an invalid chat attachment filename.')
        if PurePosixPath(name).suffix.lower() in IMAGE_MIME_BY_SUFFIX:
            self.images += 1
        else:
            self.files += 1
        if self.images > MAX_IMAGES or self.files > MAX_FILES or self.remaining_bytes <= 0:
            raise BackendError('Chat attachments exceed the gateway limit of 20 MB, eight documents, or sixteen images.')
        timeout = self.deadline - time.monotonic()
        if timeout <= 0:
            raise BackendError('Chat export exceeded the request time limit.')
        url = _attachment_url(self.token, file_id, timeout)
        data = asyncio.run(download_image(url, self.remaining_bytes, deadline=self.deadline, follow_redirects=False))
        self.remaining_bytes -= len(data)
        return inline_attachment_part(data, name)
