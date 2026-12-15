"""Bounded document inputs for the observed native hosted inspection route."""
import base64
import binascii
from pathlib import PurePosixPath
import re
from urllib.parse import unquote

from kingogpt.exceptions import FileInputError, ImageInputError
from kingogpt.remote_images import download_image, validate_remote_url
from kingogpt.office_files import OFFICE_TYPES, office_extension

MAX_FILE_BYTES = 20_000_000
MAX_FILES = 8
PDF = 'application/pdf'
TEXT_TYPES = {
    'txt': 'text/plain', 'md': 'text/markdown', 'csv': 'text/csv', 'tsv': 'text/tab-separated-values',
    'json': 'application/json', 'xml': 'application/xml', 'html': 'text/html',
    'py': 'text/x-python', 'js': 'text/javascript', 'ts': 'text/plain', 'css': 'text/css',
    'sql': 'text/plain', 'yaml': 'text/plain', 'yml': 'text/plain', 'log': 'text/plain',
}
TYPES = {'pdf': PDF, **OFFICE_TYPES, **TEXT_TYPES}


def _error(exc, *, param=None):
    return FileInputError(str(exc).replace('Image', 'File').replace('image', 'file'), param=param)


def file_fields(part, *, response_input):
    expected = 'input_file' if response_input else 'file'
    if part.get('type') != expected:
        raise FileInputError(f'Use `{expected}` for this endpoint file input.')
    value = part if response_input else part.get('file')
    if not isinstance(value, dict):
        raise FileInputError('File input requires a file object.')
    sources = [key for key in ('file_data', 'file_url', 'file_id') if value.get(key) is not None]
    if len(sources) != 1 or not isinstance(value[sources[0]], str) or not value[sources[0]]:
        raise FileInputError('Provide exactly one non-empty file_data, file_url or file_id.')
    if sources[0] == 'file_id' and len(value['file_id']) > 128:
        raise FileInputError('File ID exceeds the supported length.')
    if not response_input and sources[0] == 'file_url':
        raise FileInputError('Chat file inputs require inline PDF data; file URLs require Responses.')
    filename = value.get('filename')
    if filename is not None and (not isinstance(filename, str) or not filename or len(filename) > 255
            or '/' in filename or '\\' in filename or any(ord(c) < 32 or ord(c) == 127 for c in filename)):
        raise FileInputError('File filename must be a non-empty basename of at most 255 characters.')
    if response_input and value.get('detail', 'auto') not in ('auto', 'low', 'high'):
        raise FileInputError('File detail must be auto, low or high.')
    if sources[0] == 'file_url':
        try:
            url = validate_remote_url(value['file_url'])
        except ImageInputError as exc:
            raise _error(exc) from None
        if filename is None:
            candidate = unquote(PurePosixPath(url.path).name)
            # Never use a caller path/header as an outbound multipart filename.
            filename = candidate if len(candidate) <= 255 and PurePosixPath(candidate).suffix.lower().lstrip('.') in TYPES else None
    suffix = PurePosixPath(filename).suffix.lower().lstrip('.') if filename else ''
    if suffix and suffix not in TYPES:
        raise FileInputError('Unsupported file filename type.')
    return value, sources[0], filename


def file_bytes(data, number, *, filename=None, declared_mime=None, pdf_only=False):
    if not data or len(data) > MAX_FILE_BYTES:
        raise FileInputError('File input is empty or exceeds the 20 MB gateway limit.')
    suffix = PurePosixPath(filename).suffix.lower().lstrip('.') if filename else ''
    if suffix and suffix not in TYPES:
        raise FileInputError('Unsupported file type; use PDF, DOCX, XLSX, PPTX or supported UTF-8 text/code/CSV files.')
    if data.startswith(b'%PDF-'):
        detected = 'pdf'
    elif data.startswith((b'PK\x03\x04', b'PK\x05\x06')):
        detected = office_extension(data)
    else:
        try:
            text = data.decode('utf-8-sig')
            if '\x00' in text:
                raise ValueError()
        except (UnicodeDecodeError, ValueError):
            raise FileInputError('File content is not supported PDF, Office or UTF-8 text.') from None
        detected = suffix if suffix in TEXT_TYPES else next((ext for ext, kind in TEXT_TYPES.items() if kind == declared_mime), 'txt')
    if suffix and TYPES[suffix] != TYPES[detected]:
        raise FileInputError('File bytes do not match the filename type.')
    mime = TYPES[detected]
    if declared_mime not in (None, 'application/octet-stream', mime):
        # text/plain is also valid for the supported text/code extensions.
        if not (declared_mime == 'text/plain' and detected in TEXT_TYPES):
            raise FileInputError('File bytes do not match the declared MIME type.')
    if pdf_only and detected != 'pdf':
        raise FileInputError('Chat file inputs support PDF only; use Responses for other documents.')
    return {'name': f'file-{number}.{detected}', 'data': data, 'mime': mime, 'kind': 'file'}


def prepare_file(part, number, *, response_input, param):
    value, source, filename = file_fields(part, response_input=response_input)
    if source == 'file_id':
        return {'kind': 'file', 'name': f'file-{number}', 'file_id': value[source]}
    if source == 'file_url':
        return {'kind': 'file', 'name': f'file-{number}', 'url': value[source], 'param': param,
                'filename': filename, 'pdf_only': False}
    encoded, mime = value['file_data'], None
    if encoded.startswith('data:'):
        match = re.fullmatch(r'data:([A-Za-z0-9.+/-]+);base64,([A-Za-z0-9+/=\r\n]+)', encoded)
        if not match:
            raise FileInputError('File data must be base64 bytes or a base64 data URL.')
        mime, encoded = match.groups()
    if len(encoded) > (MAX_FILE_BYTES * 4 // 3) + 4:
        raise FileInputError('File data exceeds the 20 MB gateway limit.')
    try:
        data = base64.b64decode(encoded.replace('\r', '').replace('\n', ''), validate=True)
    except (ValueError, binascii.Error):
        raise FileInputError('Invalid base64 file data.') from None
    return file_bytes(data, number, filename=filename, declared_mime=mime, pdf_only=not response_input)


async def resolve_file(attachment, number, remaining_bytes, deadline, *, data=None):
    try:
        if data is None:
            data = await download_image(attachment['url'], remaining_bytes, deadline=deadline)
        return file_bytes(data, number, filename=attachment.get('filename'), pdf_only=attachment.get('pdf_only', False))
    except ImageInputError as exc:
        raise _error(exc, param=attachment['param']) from None


def snapshot_file(part, attachment, *, response_input):
    value = 'data:' + attachment['mime'] + ';base64,' + base64.b64encode(attachment['data']).decode('ascii')
    fields = dict(part if response_input else part['file'])
    if fields.get('file_url') is None:
        return part
    fields.pop('file_url', None)
    fields['file_data'] = value
    fields.setdefault('filename', attachment['name'])
    return fields if response_input else {**part, 'file': fields}
