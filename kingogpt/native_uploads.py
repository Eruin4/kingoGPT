"""Own native upload metadata only for one public request's generation chain."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy


_current = ContextVar('kingogpt_request_uploads', default=None)


class _Uploads:
    def __init__(self, owner):
        self.owner = owner
        self.clear()

    def clear(self):
        self.credential = None
        self.attachments = None
        self.files = None


def _attachments(images):
    # Exact multipart identity, including order and duplicate occurrences. No
    # persistent content hash, URL cache or cross-request file identifier.
    return tuple((image['name'], image['mime'], bytes(image['data'])) for image in images)


@contextmanager
def native_upload_scope(owner):
    uploads = _Uploads(owner)
    token = _current.set(uploads)
    try:
        yield
    finally:
        # Contexts inherited by a child task must also lose this request's files.
        uploads.clear()
        uploads.owner = None
        _current.reset(token)


def cached_uploads(owner, credential, images):
    uploads = _current.get()
    if (uploads is not None and uploads.owner is owner and uploads.files is not None
            and uploads.credential == credential and uploads.attachments == _attachments(images)):
        return deepcopy(uploads.files)
    return None


def remember_uploads(owner, credential, images, files):
    uploads = _current.get()
    if uploads is not None and uploads.owner is owner:
        uploads.credential = credential
        uploads.attachments = _attachments(images)
        uploads.files = deepcopy(files)


def invalidate_uploads(owner):
    uploads = _current.get()
    if uploads is not None and uploads.owner is owner:
        uploads.clear()
