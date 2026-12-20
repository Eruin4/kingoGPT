"""Remote image contracts, public-address policy and real TLS/proxy behavior."""
import asyncio
import io
import os
from pathlib import Path
import select
import shutil
import socket
import socketserver
import ssl
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import requests
from urllib3.util import connection as urllib_connection

from kingogpt.exceptions import ImageInputError
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.remote_images import download_image, public_address, validate_remote_url
from test_media import ImageProvider, URL, png


class RawBytes(io.BytesIO):
    def read1(self, size, decode_content=False):
        return super().read1(size)


def response(body=b'', status=200, headers=None):
    result=requests.Response()
    result.status_code=status
    result.headers.update(headers or {})
    result.raw=RawBytes(body)
    return result


class AddressTests(unittest.TestCase):
    def test_only_public_unicast_addresses_are_eligible(self):
        for value in ('127.0.0.1','0.0.0.0','10.0.0.1','100.64.0.1','169.254.169.254',
                      '192.168.1.1','224.0.0.1','::1','fe80::1','ff02::1','::ffff:127.0.0.1',
                      '64:ff9b::7f00:1','2002:7f00:1::','2606:4700::1%eth0'):
            self.assertFalse(public_address(value),value)
        for value in ('8.8.8.8','1.1.1.1','2606:4700:4700::1111'):
            self.assertTrue(public_address(value),value)

    def test_bad_url_forms_fail_before_network_access(self):
        for value in ('file:///etc/passwd','ftp://example.com/img','https://user:secret@example.com/img',
                      'http://localhost/img','http://127.0.0.1/img','http://[::1]/img',
                      'http://[fe80::1%25eth0]/img','https://example.invalid/img',
                      'https://example.com:99999/img','https://example.com/\r\nHeader:value'):
            with self.subTest(url=value),self.assertRaises(ImageInputError):validate_remote_url(value)


class DownloadTests(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_private_dns_and_legacy_loopback_numbers_are_not_fetched(self):
        loop=asyncio.get_running_loop()
        for host,addresses in (('image.example.com',['8.8.8.8','127.0.0.1']),('2130706433',['127.0.0.1'])):
            answers=[(socket.AF_INET,socket.SOCK_STREAM,6,'',(address,80)) for address in addresses]
            with patch.object(loop,'getaddrinfo',new=AsyncMock(return_value=answers)),patch('kingogpt.remote_images._fetch_hop') as fetch:
                with self.assertRaises(ImageInputError):await download_image('http://'+host+'/image',1000)
                fetch.assert_not_called()

    async def test_redirects_are_resolved_again_and_cannot_reach_private_hosts(self):
        loop=asyncio.get_running_loop()
        answers=lambda address:[(socket.AF_INET,socket.SOCK_STREAM,6,'',(address,443))]
        with patch.object(loop,'getaddrinfo',new=AsyncMock(side_effect=[answers('8.8.8.8'),answers('10.0.0.2')])), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(None,'https://private.example.com/image')) as fetch:
            with self.assertRaises(ImageInputError):await download_image('https://images.example.com/start',1000)
            self.assertEqual(fetch.call_count,1)
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(None,'http://169.254.169.254/metadata')) as fetch:
            with self.assertRaises(ImageInputError):await download_image('https://images.example.com/start',1000)
            self.assertEqual(fetch.call_count,1)

    async def test_redirects_can_be_disabled_for_verified_download_links(self):
        with (patch('kingogpt.remote_images._resolve', new=AsyncMock(return_value='8.8.8.8')) as resolve,
              patch('kingogpt.remote_images._fetch_hop', return_value=(None, 'https://images.example.com/other')) as fetch):
            with self.assertRaisesRegex(ImageInputError, 'unexpected redirect'):
                await download_image('https://images.example.com/signed', 1000, follow_redirects=False)
            resolve.assert_awaited_once()
            fetch.assert_called_once()

    async def test_relative_redirect_uses_original_authority_and_each_hop_is_bounded(self):
        seen=[]
        def send(adapter,request,**kwargs):
            seen.append((request.url,dict(request.headers)))
            return response(status=302,headers={'Location':'/image.png'}) if len(seen)==1 else response(png())
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch.object(requests.adapters.HTTPAdapter,'send',send):
            self.assertEqual(await download_image('https://images.example.com/start',1000),png())
        self.assertEqual(seen[1][0],'https://8.8.8.8/image.png')
        self.assertEqual(seen[1][1]['Host'],'images.example.com')
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(None,'https://images.example.com/again')) as fetch:
            with self.assertRaises(ImageInputError):await download_image('https://images.example.com/start',1000)
            self.assertEqual(fetch.call_count,4)

    async def test_size_and_encoding_are_checked_without_unbounded_body_reads(self):
        cases=[response(b'x'*33),response(b'x',headers={'Content-Length':'1000'}),
               response(b'x',headers={'Content-Length':'bad'}),response(b'x',headers={'Content-Length':'2'}),
               response(b'x',headers={'Content-Encoding':'gzip'})]
        for result in cases:
            with self.subTest(headers=dict(result.headers)),patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
                 patch.object(requests.adapters.HTTPAdapter,'send',return_value=result):
                with self.assertRaises(ImageInputError):await download_image('https://images.example.com/img',32)
                self.assertTrue(result.raw.closed)

    async def test_ambient_credentials_are_not_read_and_original_proxy_policy_is_kept(self):
        captured=[]
        def send(adapter,request,**kwargs):
            captured.append((request,kwargs))
            return response(png())
        environment={'HTTPS_PROXY':'http://proxy.example.com:8080','NO_PROXY':'8.8.8.8'}
        with patch.dict(os.environ,environment,clear=True),patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch.object(requests.adapters.HTTPAdapter,'send',send),patch('requests.sessions.get_netrc_auth') as netrc:
            self.assertEqual(await download_image('https://images.example.com/img?signed=fixture',1000),png())
            netrc.assert_not_called()
        request,kwargs=captured[0]
        self.assertNotIn('Authorization',request.headers)
        self.assertNotIn('Cookie',request.headers)
        self.assertEqual(kwargs['proxies']['https'],'http://proxy.example.com:8080')
        self.assertTrue(kwargs['verify'])

    async def test_cancellation_stops_the_worker_and_prevents_another_redirect(self):
        started=threading.Event()
        finished=threading.Event()
        def fetch(url,address,max_bytes,deadline,stopped):
            started.set()
            while not stopped.wait(.005):pass
            finished.set()
            return None,'https://images.example.com/next'
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')),patch('kingogpt.remote_images._fetch_hop',side_effect=fetch) as mocked:
            task=asyncio.create_task(download_image('https://images.example.com/start',1000))
            self.assertTrue(await asyncio.to_thread(started.wait,1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
            self.assertTrue(await asyncio.to_thread(finished.wait,1))
            self.assertEqual(mocked.call_count,1)

    async def test_network_error_does_not_expose_signed_urls_or_proxy_details(self):
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',side_effect=requests.ConnectionError('signed-private-fixture proxy-password')):
            with self.assertRaises(ImageInputError) as error:await download_image('https://images.example.com/img?secret=value',1000)
        self.assertNotIn('signed-private-fixture',str(error.exception))
        self.assertNotIn('proxy-password',str(error.exception))


class RemoteAPITests(unittest.TestCase):
    def test_both_endpoints_and_streams_download_once_before_inference(self):
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                provider=ImageProvider()
                image={'type':'image_url','image_url':{'url':'https://images.example.com/pixel.png'}}
                body={'model':'kingogpt','stream':stream,('messages' if endpoint=='chat/completions' else 'input'):[{'role':'user','content':[image]}]}
                with self.subTest(endpoint=endpoint,stream=stream),patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
                     patch('kingogpt.remote_images._fetch_hop',return_value=(png(),None)) as fetch, \
                     TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
                    result=client.post('/v1/'+endpoint,json=body)
                self.assertEqual(result.status_code,200,result.text)
                self.assertEqual(fetch.call_count,1)
                self.assertEqual(provider.calls[0][1][0]['data'],png())
                self.assertNotIn('https://images.example.com',provider.calls[0][0])

    def test_invalid_options_and_context_fail_without_downloads(self):
        image={'type':'image_url','image_url':{'url':'https://images.example.com/image'}}
        with patch('kingogpt.media.download_image') as download, TestClient(create_app(settings=ServerSettings(),provider=ImageProvider())) as client:
            for extra in ({'tool_choice':'invalid'},{'temperature':.7}):
                result=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':[image]}],**extra})
                self.assertEqual(result.status_code,400)
            result=client.post('/v1/chat/completions',json={'model':'kingogpt','messages':[{'role':'user','content':[image,{'type':'text','text':'x'*150_000}]}]})
            self.assertEqual(result.status_code,400)
            self.assertEqual(result.json()['error']['code'],'context_length_exceeded')
            download.assert_not_called()

    def test_bad_download_returns_http_error_before_opening_stream(self):
        provider=ImageProvider()
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(b'<html>not an image</html>',None)), \
             TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            result=client.post('/v1/responses',json={'model':'kingogpt','stream':True,'input':[{'role':'user','content':[{'type':'input_image','image_url':'https://images.example.com/not-image'}]}]})
        self.assertEqual(result.status_code,400,result.text)
        self.assertEqual(result.json()['error']['code'],'invalid_image_url')
        self.assertEqual(provider.calls,[])

    def test_stored_history_snapshots_remote_bytes_and_never_refetches_parent_url(self):
        provider=ImageProvider()
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(png(),None)) as fetch, \
             TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            first=client.post('/v1/responses',json={'model':'kingogpt','input':[{'role':'user','content':[{'type':'input_image','image_url':'https://images.example.com/expiring-url','detail':'high'}]}]}).json()
            saved=client.get(f'/v1/responses/{first["id"]}/input_items').json()['data'][0]['content'][0]
            self.assertEqual(saved['image_url'],URL)
            self.assertEqual(saved['detail'],'high')
            child=client.post('/v1/responses',json={'model':'kingogpt','previous_response_id':first['id'],'input':'Describe the same image again.'})
            self.assertEqual(child.status_code,200,child.text)
            self.assertEqual(fetch.call_count,1)
            self.assertEqual(provider.calls[1][1][0]['data'],png())

    def test_duplicate_urls_share_one_download_but_count_toward_total_image_bytes(self):
        provider=ImageProvider()
        parts=[{'type':'input_image','image_url':'https://images.example.com/pixel'}]*2
        body={'model':'kingogpt','input':[{'role':'user','content':parts}]}
        with patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(png(),None)) as fetch, \
             TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            result=client.post('/v1/responses',json=body)
            self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(fetch.call_count,1)
            self.assertEqual([image['name'] for image in provider.calls[0][1]],['image-1.png','image-2.png'])
        provider=ImageProvider()
        with patch('kingogpt.media.MAX_IMAGE_BYTES',len(png())+1), \
             patch('kingogpt.remote_images._resolve',new=AsyncMock(return_value='8.8.8.8')), \
             patch('kingogpt.remote_images._fetch_hop',return_value=(png(),None)), \
             TestClient(create_app(settings=ServerSettings(),provider=provider)) as client:
            result=client.post('/v1/responses',json=body)
            self.assertEqual(result.status_code,400,result.text)
            self.assertEqual(provider.calls,[])


class TLSServer(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True

    def get_request(self):
        stream,address=super().get_request()
        try:return self.context.wrap_socket(stream,server_side=True),address
        except Exception:
            stream.close()
            raise


class ImageHandler(socketserver.BaseRequestHandler):
    def handle(self):
        request=b''
        while b'\r\n\r\n' not in request:
            chunk=self.request.recv(4096)
            if not chunk:return
            request+=chunk
        self.server.requests.append(request)
        body=png()
        self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)


class ConnectHandler(socketserver.BaseRequestHandler):
    def handle(self):
        request=b''
        while b'\r\n\r\n' not in request:
            chunk=self.request.recv(4096)
            if not chunk:return
            request+=chunk
        self.server.connects.append(request.split(b'\r\n')[0])
        with socket.create_connection(('127.0.0.1',self.server.target_port),timeout=3) as target:
            self.request.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
            streams=[self.request,target]
            for _ in range(100):
                ready,_,_=select.select(streams,[],[],3)
                if not ready:return
                for source in ready:
                    data=source.recv(65536)
                    if not data:return
                    (target if source is self.request else self.request).sendall(data)


@unittest.skipUnless(shutil.which('openssl'),'openssl is required for the local TLS fixture')
class RealTLSTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        root=Path(cls.temp.name)
        cls.cert=root/'test-cert.pem'
        cls.key=root/'test-key.pem'
        subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=images.example.test',
                        '-addext','subjectAltName=DNS:images.example.test,DNS:proxy.example.test',
                        '-keyout',str(cls.key),'-out',str(cls.cert)],check=True,capture_output=True)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    async def check_connection(self,proxy_kind=None,no_proxy=None,wrong_hostname=False,target_scheme='https'):
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.cert,self.key)
        sni=[]
        context.set_servername_callback(lambda sock,name,ctx:sni.append(name))
        image_server=TLSServer(('127.0.0.1',0),ImageHandler)
        image_server.context=context
        image_server.requests=[]
        thread=threading.Thread(target=image_server.serve_forever,daemon=True)
        thread.start()
        proxy=None
        environment={'REQUESTS_CA_BUNDLE':str(self.cert)}
        if no_proxy:environment['NO_PROXY']=no_proxy
        if proxy_kind:
            server_class=TLSServer if proxy_kind=='https' else socketserver.ThreadingTCPServer
            proxy=server_class(('127.0.0.1',0),ConnectHandler if target_scheme=='https' else ImageHandler)
            proxy.daemon_threads=True
            proxy.target_port=image_server.server_address[1]
            proxy.connects=[]
            proxy.requests=[]
            proxy.context=context
            threading.Thread(target=proxy.serve_forever,daemon=True).start()
            environment[target_scheme.upper()+'_PROXY']=f'{proxy_kind}://proxy.example.test:{proxy.server_address[1]}'
        original_getaddrinfo=socket.getaddrinfo
        def dns(host,port,*args,**kwargs):
            if host in ('images.example.test','wrong.example.test'):
                return [(socket.AF_INET,socket.SOCK_STREAM,6,'',('8.8.8.8',port))]
            if host=='proxy.example.test':host='127.0.0.1'
            return original_getaddrinfo(host,port,*args,**kwargs)
        original_connect=urllib_connection.create_connection
        targets=[]
        def connect(address,*args,**kwargs):
            targets.append(address)
            if address[0]=='8.8.8.8':address=('127.0.0.1',address[1])
            return original_connect(address,*args,**kwargs)
        host='wrong.example.test' if wrong_hostname else 'images.example.test'
        url=f'{target_scheme}://{host}:{image_server.server_address[1]}/image.png'
        try:
            with patch.dict(os.environ,environment,clear=True),patch('socket.getaddrinfo',side_effect=dns), \
                 patch.object(urllib_connection,'create_connection',side_effect=connect):
                if wrong_hostname:
                    with self.assertRaises(ImageInputError):await download_image(url,1000)
                    self.assertEqual(image_server.requests,[])
                else:
                    self.assertEqual(await download_image(url,1000),png())
                    if target_scheme=='http' and proxy_kind:
                        self.assertIn('proxy.example.test',sni)
                        self.assertNotIn(host,sni)
                        self.assertTrue(proxy.requests[0].startswith(f'GET http://8.8.8.8:{image_server.server_address[1]}/image.png '.encode()))
                        self.assertIn(f'Host: {host}:{image_server.server_address[1]}'.encode(),proxy.requests[0])
                        return
                    self.assertIn(f'Host: {host}:{image_server.server_address[1]}'.encode(),image_server.requests[0])
                    self.assertIn(host,sni)
                    if proxy_kind and no_proxy!=host:
                        self.assertEqual(len(proxy.connects),1)
                        self.assertTrue(proxy.connects[0].startswith(f'CONNECT 8.8.8.8:{image_server.server_address[1]} HTTP/'.encode()))
                        if proxy_kind=='https':self.assertIn('proxy.example.test',sni)
                    else:
                        self.assertIn(('8.8.8.8',image_server.server_address[1]),targets)
                        if proxy:self.assertEqual(proxy.connects,[])
        finally:
            await asyncio.to_thread(image_server.shutdown)
            image_server.server_close()
            if proxy:
                await asyncio.to_thread(proxy.shutdown)
                proxy.server_close()

    async def test_direct_tls_uses_pinned_address_and_original_hostname(self):await self.check_connection()
    async def test_tls_rejects_wrong_certificate_hostname(self):await self.check_connection(wrong_hostname=True)
    async def test_http_proxy_keeps_tls_origin_and_cannot_be_bypassed_by_ip_no_proxy(self):await self.check_connection('http','8.8.8.8')
    async def test_https_proxy_checks_its_own_hostname_and_the_origin(self):await self.check_connection('https')
    async def test_no_proxy_is_evaluated_against_the_original_hostname(self):await self.check_connection('http','images.example.test')
    async def test_https_proxy_for_http_image_uses_proxy_tls_policy(self):await self.check_connection('https',target_scheme='http')
