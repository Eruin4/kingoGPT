"""Coordinate cache updates and browser ownership across local processes.

Sidecar files are stable: unlinking one would allow waiters to lock different
inodes. The OS releases ownership when the descriptor closes or a process exits.
"""
import asyncio
from contextlib import asynccontextmanager
import errno
import math
import os
from pathlib import Path
import time

from kingogpt.exceptions import TokenCacheCorruptError, TokenCaptureError
from kingogpt.shared import decode_jwt_payload, load_token_cache


def cache_path(path):
    path = Path(path).absolute()
    return path.parent.resolve() / path.name


def read_cache(path):
    try:
        return load_token_cache(path)
    except TokenCacheCorruptError:
        return {}


def renewed_cache(cache, rejected_token):
    token = cache.get("access_token")
    if not token or token == rejected_token:
        return False
    try:
        return decode_jwt_payload(token).get("exp", 0) > time.time() + 300
    except (TokenCacheCorruptError, TypeError, ValueError):
        return False


class FileLock:
    def __init__(self, path, timeout=300):
        self.path = cache_path(path)
        self.timeout = timeout
        self.fd = None
        self.pid = None
        self.held = False

    def _open(self):
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise TokenCaptureError("Authentication coordination timeout must be positive.")
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
            os.chmod(self.path, 0o600)
            if os.fstat(self.fd).st_size == 0:
                os.write(self.fd, b"\0")
        except OSError:
            self.close()
            raise TokenCaptureError("Authentication coordination file is unavailable.") from None

    def _try(self):
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise TokenCaptureError("Authentication coordination lock failed.") from None
        self.held, self.pid = True, os.getpid()
        return True

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
        self.fd, self.pid, self.held = None, None, False

    def __enter__(self):
        self._open()
        deadline = time.monotonic() + self.timeout
        try:
            while not self._try():
                if time.monotonic() >= deadline:
                    raise TokenCaptureError("Timed out waiting for authentication coordination.")
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()

    async def __aenter__(self):
        self._open()
        deadline = time.monotonic() + self.timeout
        try:
            while not self._try():
                if time.monotonic() >= deadline:
                    raise TokenCaptureError("Timed out waiting for authentication coordination.")
                await asyncio.sleep(min(0.05, max(0, deadline - time.monotonic())))
            return self
        except BaseException:
            self.close()
            raise

    async def __aexit__(self, *args):
        self.close()


def cache_lock(path, timeout=300):
    return FileLock(str(cache_path(path)) + ".lock", timeout)


def owns_cache_lock(guard, path):
    return (isinstance(guard, FileLock) and guard.held and guard.pid == os.getpid()
            and guard.path == cache_lock(path).path)


@asynccontextmanager
async def capture_cache_lock(path, timeout, guard=None):
    if guard is not None:
        if not owns_cache_lock(guard, path):
            raise TokenCaptureError("Invalid authentication coordination guard.")
        yield guard
    else:
        async with cache_lock(path, timeout) as acquired:
            yield acquired


def profile_lock(profile_dir, timeout):
    return FileLock(str(Path(profile_dir).resolve()) + ".capture.lock", timeout)
