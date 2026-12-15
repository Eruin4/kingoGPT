"""Bounded public-image downloads with DNS pinning and verified origin TLS."""
from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
import ssl
import threading
import time

import httpx
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Timeout
from urllib3.exceptions import HTTPError as UrllibHTTPError

from kingogpt.exceptions import ImageInputError

DOWNLOAD_SECONDS = 30
MAX_REDIRECTS = 3


def public_address(address):
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if not ip.is_global or ip.is_multicast or ip.is_reserved or '%' in address:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded and not public_address(str(embedded)):
            return False
        if ip.teredo and not all(public_address(str(part)) for part in ip.teredo):
            return False
        if ip in ipaddress.IPv6Network('64:ff9b::/96'):
            return public_address(str(ipaddress.IPv4Address(int(ip) & 0xffffffff)))
    return True


def validate_remote_url(value):
    if len(value) > 8192 or any(ord(char) < 33 or ord(char) == 127 for char in value):
        raise ImageInputError('Image URL is invalid or exceeds 8192 characters.')
    try:
        url = httpx.URL(value)
        if (url.scheme not in ('http', 'https') or not url.host or url.userinfo or '%' in url.host
                or url.host.rstrip('.').lower().endswith(('.invalid','.localhost'))
                or url.host.rstrip('.').lower() == 'localhost'):
            raise ValueError()
        if url.port is not None and not 1 <= url.port <= 65535:
            raise ValueError()
        try:
            ipaddress.ip_address(url.host)
        except ValueError:
            pass
        else:
            if not public_address(url.host):
                raise ValueError()
    except (ValueError, httpx.InvalidURL):
        raise ImageInputError('Image URL must be HTTP(S), without credentials, and target a public address.') from None
    return url.copy_with(fragment=None)


async def _resolve(url, deadline):
    try:
        answers = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(url.host, url.port or (443 if url.scheme == 'https' else 80),
                                                  type=socket.SOCK_STREAM),
            timeout=max(0, min(5, deadline - time.monotonic())),
        )
    except (OSError, asyncio.TimeoutError):
        raise ImageInputError('Image hostname could not be resolved within the download deadline.') from None
    addresses = list(dict.fromkeys(answer[4][0] for answer in answers))
    # Reject mixed public/private DNS answers instead of picking a convenient one.
    if not addresses or not all(public_address(address) for address in addresses):
        raise ImageInputError('Image hostname must resolve only to public addresses.')
    # Prefer IPv4 when available; the selected literal is the connection target.
    return next((address for address in addresses if ':' not in address), addresses[0])


class _OriginTLSAdapter(HTTPAdapter):
    """An IP connection still sends SNI and checks the origin's certificate."""

    def __init__(self, hostname, proxy_ssl_context=None):
        self.hostname = hostname
        self.proxy_ssl_context = proxy_ssl_context
        super().__init__(max_retries=0)

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        if self.hostname:
            kwargs.update(server_hostname=self.hostname, assert_hostname=self.hostname)
        super().init_poolmanager(connections, maxsize, block, **kwargs)

    def proxy_manager_for(self, proxy, **kwargs):
        if self.hostname:
            kwargs.update(server_hostname=self.hostname, assert_hostname=self.hostname)
        if proxy.lower().startswith('https://') and self.proxy_ssl_context is not None:
            kwargs['proxy_ssl_context'] = self.proxy_ssl_context
        return super().proxy_manager_for(proxy, **kwargs)


def _fetch_hop(url, address, max_bytes, deadline, stopped):
    """One request only; redirect validation belongs to the async caller."""
    if stopped.is_set() or time.monotonic() >= deadline:
        raise ImageInputError('Image download exceeded its deadline.')
    pinned = url.copy_with(host=address)
    # Select proxy/NO_PROXY against the original URL, before replacing its host.
    # Request.prepare avoids Session's .netrc/cookie authentication entirely.
    with requests.Session() as session:
        settings = session.merge_environment_settings(str(url), {}, True, None, None)
        if settings['verify'] is True:
            settings['verify'] = os.getenv('SSL_CERT_FILE') or os.getenv('SSL_CERT_DIR') or True
        context = None
        if url.scheme == 'https' or any(str(proxy).lower().startswith('https://') for proxy in settings['proxies'].values()):
            verify = settings['verify']
            context = ssl.create_default_context(
                cafile=verify if isinstance(verify, str) and not os.path.isdir(verify) else None,
                capath=verify if isinstance(verify, str) and os.path.isdir(verify) else None,
            )
        session.mount(url.scheme+'://', _OriginTLSAdapter(url.raw_host.decode('ascii') if url.scheme == 'https' else None, context))
        request = requests.Request('GET', str(pinned), headers={
            'Host':url.netloc.decode('ascii'), 'Accept':'image/png,image/jpeg,image/webp,image/gif',
            'Accept-Encoding':'identity', 'User-Agent':'KingoGPT-image-fetch/1',
        }).prepare()
        remaining = max(.01, deadline - time.monotonic())
        # Adapter.send keeps environment proxy/CA settings, without automatic
        # redirects, ambient credentials, cookies or model/API authorization.
        with session.get_adapter(request.url).send(
            request, timeout=Timeout(total=remaining, connect=min(5, remaining), read=min(5, remaining)),
            **settings,
        ) as response:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get('Location')
                if not location:
                    raise ImageInputError('Image redirect has no destination.')
                return None, str(url.join(location))
            if response.status_code != 200:
                raise ImageInputError(f'Image download failed (HTTP {response.status_code}).')
            if response.headers.get('Content-Encoding', 'identity').lower() not in ('', 'identity'):
                raise ImageInputError('Image server returned an unsupported content encoding.')
            length = response.headers.get('Content-Length')
            if length is not None:
                if len(length) > 12 or not length.isdigit() or int(length) > max_bytes:
                    raise ImageInputError('Image download exceeds the remaining gateway byte limit or has an invalid length.')
            data = bytearray()
            while True:
                if stopped.is_set() or time.monotonic() >= deadline:
                    raise ImageInputError('Image download exceeded its deadline.')
                # read1 returns available data, so slow trickles cannot hide the
                # overall deadline inside a read waiting to fill a large chunk.
                chunk = response.raw.read1(min(65536, max_bytes - len(data) + 1), decode_content=False)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ImageInputError('Image download exceeds the remaining gateway byte limit.')
            if length is not None and len(data) != int(length):
                raise ImageInputError('Image download ended before its declared length.')
            return bytes(data), None


def _consume_worker(task):
    if not task.cancelled():
        task.exception()


async def download_image(value, max_bytes, *, deadline=None, follow_redirects=True):
    deadline = deadline if deadline is not None else time.monotonic() + DOWNLOAD_SECONDS
    stopped = threading.Event()
    try:
        for hop in range(MAX_REDIRECTS + 1):
            if time.monotonic() >= deadline:
                raise ImageInputError('Image download exceeded its deadline.')
            url = validate_remote_url(value)
            address = await _resolve(url, deadline)
            worker = asyncio.create_task(asyncio.to_thread(_fetch_hop, url, address, max_bytes, deadline, stopped))
            worker.add_done_callback(_consume_worker)
            try:
                data, location = await asyncio.wait_for(asyncio.shield(worker), max(0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                raise ImageInputError('Image download exceeded its deadline.') from None
            if location is None:
                return data
            if not follow_redirects:
                raise ImageInputError('The download returned an unexpected redirect.')
            if hop == MAX_REDIRECTS:
                raise ImageInputError('Image download exceeded the redirect limit.')
            value = location
    except (requests.RequestException, UrllibHTTPError, OSError, ValueError, httpx.InvalidURL) as exc:
        if isinstance(exc, ImageInputError):
            raise
        # Exceptions may contain signed URLs, proxy credentials or response data.
        raise ImageInputError('Image could not be downloaded with the configured network and TLS settings.') from None
    finally:
        # In-flight reads have at most a five-second timeout; no later hop runs.
        stopped.set()
