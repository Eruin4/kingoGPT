"""Bounded multipart uploads using Starlette's parser and unconditional cleanup."""
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from python_multipart.exceptions import MultipartParseError

from kingogpt.file_inputs import MAX_FILE_BYTES


class UploadError(ValueError):
    def __init__(self, message, *, param='file', code='invalid_file'):
        super().__init__(message)
        self.param, self.code = param, code


class _CompleteParser(MultiPartParser):
    complete = False

    def on_end(self):
        self.complete = True
        super().on_end()

    async def parse(self):
        try:
            result = await super().parse()
            if not self.complete:
                raise MultiPartException('Incomplete multipart upload.')
            return result
        except BaseException:
            # Also covers old Starlette versions that only cleaned up a
            # MultiPartException, and incomplete boundaries/disconnects.
            for file in self._files_to_close_on_error:
                file.close()
            raise


async def read_upload(request):
    max_body = MAX_FILE_BYTES + 65536
    length = request.headers.get('content-length')
    if length is not None and (not length.isascii() or not length.isdigit() or len(length) > 12 or int(length) > max_body):
        raise UploadError('Upload body exceeds the gateway limit or has an invalid length.', code='file_size_exceeded')
    if not request.headers.get('content-type', '').lower().startswith('multipart/form-data;'):
        raise UploadError('File uploads require multipart/form-data.')

    async def bounded():
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_body:
                raise UploadError('Upload body exceeds the gateway limit.', code='file_size_exceeded')
            yield chunk

    parser = _CompleteParser(request.headers, bounded(), max_files=1, max_fields=3, max_part_size=1024)
    try:
        form = await parser.parse()
    except (MultiPartException, ValueError, MultipartParseError) as exc:
        if isinstance(exc, UploadError):
            raise
        raise UploadError('Malformed or excessive multipart upload.') from None
    try:
        items = form.multi_items()
        fields = dict(items)
        allowed = {'file', 'purpose', 'expires_after[anchor]', 'expires_after[seconds]'}
        if len(items) != len(fields) or set(fields) - allowed:
            raise UploadError('Upload fields must be unique supported fields.', param='body')
        if fields.get('purpose') != 'user_data':
            raise UploadError('Only purpose=user_data is supported by this inference gateway.', param='purpose', code='unsupported_parameter')
        uploaded = fields.get('file')
        if not isinstance(uploaded, UploadFile):
            raise UploadError('Provide one binary file field.')
        filename = uploaded.filename
        if (not isinstance(filename, str) or not filename or len(filename) > 255
                or any(c in filename for c in ('/', '\\')) or any(ord(c) < 32 or ord(c) == 127 for c in filename)):
            raise UploadError('Upload filename must be a basename of at most 255 characters.')
        anchor, seconds = fields.get('expires_after[anchor]'), fields.get('expires_after[seconds]')
        expiry = None
        if anchor is not None or seconds is not None:
            if (anchor != 'created_at' or not isinstance(seconds, str) or not seconds.isascii()
                    or not seconds.isdigit() or len(seconds) > 7 or not 3600 <= int(seconds) <= 2592000):
                raise UploadError('expires_after requires anchor=created_at and 3600..2592000 seconds.', param='expires_after')
            expiry = int(seconds)
        data = await uploaded.read(MAX_FILE_BYTES + 1)
        if not data or len(data) > MAX_FILE_BYTES:
            raise UploadError('File is empty or exceeds the 20 MB gateway limit.', code='file_size_exceeded')
        return filename, data, expiry
    finally:
        await form.close()
