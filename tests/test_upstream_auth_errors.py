"""Server credential refresh failures are service errors, not caller auth errors."""
import unittest
from fastapi.testclient import TestClient
from kingogpt.exceptions import TokenCaptureError,TokenExpiredError,TokenMissingError,TokenCacheCorruptError
from kingogpt.openai_server import ServerSettings,create_app


class AuthFailure:
    def __init__(self,error):self.error=error;self.calls=0
    def complete(self,prompt,instruction=None,on_chunk=None):
        self.calls+=1
        raise self.error('SECRET_LOGIN_DETAILS must not be exposed')


class UpstreamAuthErrorTests(unittest.TestCase):
    def test_http_and_stream_auth_failures_are_sanitized_and_not_resubmitted(self):
        for error in (TokenCaptureError,TokenExpiredError,TokenMissingError,TokenCacheCorruptError):
            for responses in (False,True):
                for stream in (False,True):
                    with self.subTest(error=error,responses=responses,stream=stream):
                        provider=AuthFailure(error)
                        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client:
                            body={'model':'kingogpt','stream':stream,**({'input':'hello'} if responses else {'messages':[{'role':'user','content':'hello'}]})}
                            result=client.post('/v1/responses' if responses else '/v1/chat/completions',json=body)
                            self.assertEqual(result.status_code,200 if stream else 503,result.text)
                            self.assertIn('upstream_authentication_error',result.text)
                            self.assertNotIn('SECRET_LOGIN_DETAILS',result.text)
                            self.assertNotIn('response.completed',result.text)
                            self.assertEqual(provider.calls,1)

    def test_auth_failure_does_not_append_conversation_or_leave_a_background_binding(self):
        provider=AuthFailure(TokenCaptureError)
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client:
            conversation=client.post('/v1/conversations',json={'items':[{'role':'user','content':'initial'}]}).json()
            before=client.get('/v1/conversations/'+conversation['id']+'/items').json()['data']
            result=client.post('/v1/responses',json={'model':'kingogpt','conversation':conversation['id'],'input':'not committed'})
            self.assertEqual(result.status_code,503,result.text)
            self.assertEqual(client.get('/v1/conversations/'+conversation['id']+'/items').json()['data'],before)
            app=client.app
            self.assertEqual(app.state.response_store._run(lambda db:db.execute('SELECT count(*) FROM response_conversations').fetchone()[0]),0)


if __name__=='__main__':unittest.main()
