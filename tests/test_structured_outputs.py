import json
import re
import unittest

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.output_format import schema_retry_excerpt, unwrap_transport_envelope, validate_output
from kingogpt.tool_protocol import ToolProtocolError


SCHEMA = {'type':'object','properties':{'result':{'type':'integer'},'literal':{'type':'string'}},
          'required':['result','literal'],'additionalProperties':False}
VALUE = {'result':42,'literal':'<!-- tools: preserve this literal -->'}


class Sequence:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.prompts.append(prompt)
        answer = next(self.answers)
        if on_chunk:
            on_chunk(answer)
        return answer


def body_for(endpoint, stream=False):
    body = {'model':'kingogpt','stream':stream}
    spec = {'name':'answer','schema':SCHEMA,'strict':True}
    if endpoint == 'chat/completions':
        body.update(messages=[{'role':'user','content':'Return 42 as JSON'}],
                    response_format={'type':'json_schema','json_schema':spec})
    else:
        body.update(input='Return 42 as JSON',text={'format':{'type':'json_schema',**spec}})
    return body


class StructuredOutputTests(unittest.TestCase):
    def test_numeric_overflow_retries_before_tool_arguments_are_sent(self):
        tool = {'type': 'function', 'name': 'estimate', 'parameters': {
            'type': 'object', 'properties': {'values': {'type': 'array', 'items': {'type': 'number'}}},
            'required': ['values'],
        }}
        body = {'model': 'kingogpt', 'input': 'Send the estimate.', 'store': False,
                'tools': [tool], 'tool_choice': 'required'}
        for parameters in ('{"values":[1e309]}', json.dumps('{"values":[-1e309]}')):
            with self.subTest(parameters=parameters):
                provider = Sequence([
                    '{"operation":"op_1","parameters":' + parameters + '}',
                    '{"operation":"op_1","parameters":{"values":[-1e308]}}',
                ])
                with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                    reply = client.post('/v1/responses', json=body)
                self.assertEqual(reply.status_code, 200, reply.text)
                self.assertEqual(json.loads(reply.json()['output'][0]['arguments']), {'values': [-1e308]})
                self.assertIn('unsupported numeric magnitude', provider.prompts[1])

    def test_chat_transport_rejects_numeric_overflow_before_unwrapping(self):
        spec = {'envelope_key': 'output_test'}
        for number in ('1e309', '-1e309', 'NaN'):
            with self.subTest(number=number), self.assertRaisesRegex(ToolProtocolError, 'unsupported numeric magnitude'):
                unwrap_transport_envelope('{"tools":[],"output_test":{"value":' + number + '}}', spec)
        answer = unwrap_transport_envelope('{"tools":[],"output_test":{"value":1e308}}', spec)
        self.assertEqual(json.loads(answer), {'value': 1e308})

    def test_unicode_repair_preserves_a_valid_supplementary_character(self):
        value = {'result': 42, 'literal': '서울 📚'}
        for malformed in ('{"result":42,"literal":"\\ud800"}',
                          '{"result":42,"literal":"\ud800"}'):
            with self.subTest(malformed=repr(malformed)):
                provider = Sequence([malformed, json.dumps(value)])
                with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                    reply = client.post('/v1/responses', json=body_for('responses'))
                self.assertEqual(reply.status_code, 200, reply.text)
                actual = json.loads(reply.json()['output'][0]['content'][0]['text'])
                self.assertEqual(actual, value)
                self.assertIn('unpaired Unicode surrogate', provider.prompts[1])
                provider.prompts[1].encode('utf-8')

    def test_duplicate_object_keys_trigger_repair_before_delivery(self):
        payloads = (
            '{"result":7,"result":42,"literal":"ambiguous"}',
            '{"result":42,"literal":"first","litera\\u006c":"second"}',
        )
        for upstream_mode in ('playground', 'chat'):
            for malformed in payloads:
                with self.subTest(mode=upstream_mode, malformed=malformed):
                    class Provider:
                        def __init__(self):
                            self.prompts = []

                        def complete(self, prompt, instruction=None, on_chunk=None):
                            self.prompts.append(prompt)
                            if len(self.prompts) == 2:
                                return json.dumps(VALUE)
                            if upstream_mode == 'chat':
                                key = re.search(r'"(output_[0-9a-f]{32})":', prompt)[1]
                                return '{"tools":[],"' + key + '":' + malformed + '}'
                            return malformed

                    provider = Provider()
                    with TestClient(create_app(settings=ServerSettings(upstream_mode=upstream_mode),
                                               provider=provider)) as client:
                        reply = client.post('/v1/responses', json=body_for('responses'))
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertEqual(json.loads(reply.json()['output'][0]['content'][0]['text']), VALUE)
                    self.assertEqual(len(provider.prompts), 2)
                    self.assertIn('duplicate object keys', provider.prompts[1])

    def test_duplicate_keys_in_stringified_function_arguments_trigger_repair(self):
        tool = {'type': 'function', 'function': {'name': 'lookup', 'parameters': {
            'type': 'object', 'properties': {'ticket': {'type': 'integer'}}, 'required': ['ticket'],
        }}}
        body = {'model': 'kingogpt', 'messages': [{'role': 'user', 'content': 'Look up ticket 42.'}],
                'tools': [tool], 'tool_choice': 'required'}
        provider = Sequence([
            json.dumps({'operation': 'op_1', 'parameters': '{"ticket":42,"ticket":7}'}),
            json.dumps({'operation': 'op_1', 'parameters': {'ticket': 42}}),
        ])
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            reply = client.post('/v1/chat/completions', json=body)
        self.assertEqual(reply.status_code, 200, reply.text)
        call = reply.json()['choices'][0]['message']['tool_calls'][0]
        self.assertEqual(json.loads(call['function']['arguments']), {'ticket': 42})
        self.assertIn('duplicate object keys', provider.prompts[1])

    def test_transport_framing_is_removed_for_both_endpoints_and_streams(self):
        class EnvelopeProvider:
            def complete(self,prompt,instruction=None,on_chunk=None):
                key=re.search(r'"(output_[0-9a-f]{32})":',prompt)[1]
                answer=json.dumps({'tools':[],key:VALUE})+'\n<!-- tools: none -->'
                if on_chunk:on_chunk(answer)
                return answer
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                with self.subTest(endpoint=endpoint,stream=stream), TestClient(create_app(settings=ServerSettings(upstream_mode='chat'),provider=EnvelopeProvider())) as client:
                    response=client.post('/v1/'+endpoint,json=body_for(endpoint,stream))
                    self.assertEqual(response.status_code,200,response.text)
                    if stream:
                        emitted=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
                        content=''.join(e['choices'][0]['delta'].get('content','') for e in emitted) if endpoint=='chat/completions' else ''.join(e['delta'] for e in emitted if e['type']=='response.output_text.delta')
                    else:
                        data=response.json()
                        content=data['choices'][0]['message']['content'] if endpoint=='chat/completions' else data['output'][0]['content'][0]['text']
                    self.assertEqual(json.loads(content),VALUE)

    def test_transport_decoder_preserves_user_tools_fields_and_rejects_malformed_wrappers(self):
        spec={'envelope_key':'output_synthetic_fixture'}
        value={'tools':['literal user data'],'output_other':{'text':'<!-- tools: none -->'}}
        raw=json.dumps({'tools':[],spec['envelope_key']:value})
        self.assertEqual(json.loads(unwrap_transport_envelope(raw,spec)),value)
        # A differently scoped key is caller data, not this request's framing.
        direct=json.dumps(value)
        self.assertEqual(unwrap_transport_envelope(direct,spec),direct)
        for wrapper in ({spec['envelope_key']:value}, {'tools':['execute'],spec['envelope_key']:value}, {'tools':[],spec['envelope_key']:'not an object'}, {'tools':[],spec['envelope_key']:value,'extra':True}):
            with self.assertRaises(ToolProtocolError):
                unwrap_transport_envelope(json.dumps(wrapper),spec)

    def test_whole_document_json_fences_are_unwrapped_without_changing_data(self):
        provider = Sequence(['```json\n' + json.dumps(VALUE) + '\n```\n<!-- tools: none -->'])
        with TestClient(create_app(settings=ServerSettings(upstream_mode='chat'), provider=provider)) as client:
            response = client.post('/v1/chat/completions',json=body_for('chat/completions'))
        self.assertEqual(response.status_code,200)
        self.assertEqual(json.loads(response.json()['choices'][0]['message']['content']),VALUE)
        self.assertEqual(len(provider.prompts),1)

    def test_retry_preserves_all_rows_of_a_pretty_printed_report(self):
        rows = [{'row': i, 'label': f'case {i}'} for i in range(180)]
        draft = {'rows': rows, 'result': '42'}
        corrected = {**draft, 'result': 42}
        raw = json.dumps(draft, indent=4)
        compact = json.dumps(draft, separators=(',', ':'))
        self.assertGreater(len(raw), 8000)
        self.assertLess(len(compact), 8000)
        body = body_for('responses')
        body['text']['format']['schema'] = {
            'type': 'object', 'properties': {'rows': {'type': 'array'}, 'result': {'type': 'integer'}},
            'required': ['rows', 'result'],
        }
        provider = Sequence([raw, json.dumps(corrected)])
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),
                                   provider=provider)) as client:
            response = client.post('/v1/responses', json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn('Previous response (quoted data): ' + json.dumps(compact), provider.prompts[1])

    def test_compact_schema_retry_preserves_literals_and_number_spelling(self):
        literal = json.dumps('  서울 \"line\"\n\\  ', ensure_ascii=True)
        original = '{' + ' ' * 300 + '"text": ' + literal + ', "number": 1.0200e+03}'
        compact = '{"text":' + literal + ',"number":1.0200e+03}'
        self.assertEqual(schema_retry_excerpt(original, len(compact)), compact)
        self.assertEqual(schema_retry_excerpt(original, len(compact) - 1),
                         original[:len(compact) - 1])
        self.assertEqual(schema_retry_excerpt(original, len(original)), original)

    def test_long_invalid_json_retry_quotes_nearby_draft_at_parser_offset(self):
        prefix = '{"literal":' + ' ' * 8100
        tail = '"서울☃" "result":42}'
        draft = prefix + tail
        provider = Sequence([draft, json.dumps(VALUE)])
        with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),
                                   provider=provider)) as client:
            reply = client.post('/v1/responses', json=body_for('responses'))
        self.assertEqual(reply.status_code, 200, reply.text)
        offset = draft.index('"result"')
        excerpt = draft[offset - 96:offset + 96]
        self.assertIn(f'at character {offset}. Nearby draft text (quoted): '
                      + json.dumps(excerpt, ensure_ascii=False), provider.prompts[1])

    def test_schema_error_distinguishes_literal_keys_and_nested_array_paths(self):
        for keys in [('a.b',), ('a', 'b'), ('0',), (0,)]:
            value = 'invalid'
            schema = {'type': 'integer'}
            for key in reversed(keys):
                if isinstance(key, int):
                    value, schema = [value], {'type': 'array', 'items': schema}
                else:
                    value, schema = {key: value}, {'type': 'object', 'properties': {key: schema}}
            with self.subTest(keys=keys), self.assertRaises(ToolProtocolError) as caught:
                validate_output({'content': json.dumps(value)}, {'schema': schema})
            self.assertIn(json.dumps(keys), str(caught.exception))

    def test_long_schema_retry_includes_bounded_failing_values(self):
        feedback = 'Value at the failing field (quoted JSON): '
        for invalid, padding, include in [('42', 8100, True), ('42', 0, False),
                                          ('x' * 257, 8100, False), (['42'], 8100, True),
                                          ({'value': 42}, 8100, True), (7.5, 8100, True),
                                          ([0] * 1000, 8100, False)]:
            with self.subTest(invalid=invalid, padding=padding):
                draft = ('{"literal":"keep",' + ' ' * padding +
                         '"result":' + json.dumps(invalid) + '}')
                provider = Sequence([draft, json.dumps(VALUE)])
                with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),
                                           provider=provider)) as client:
                    reply = client.post('/v1/responses', json=body_for('responses'))
                self.assertEqual(reply.status_code, 200, reply.text)
                retry = provider.prompts[1]
                self.assertEqual(feedback in retry, include)
                if include:
                    self.assertIn(feedback + json.dumps(invalid, separators=(',', ':')) + '\n', retry)
                    self.assertNotIn('"result"', draft[:8000])

    def test_schema_repair_and_data_preservation_for_both_endpoints_and_streams(self):
        for endpoint in ('chat/completions','responses'):
            for stream in (False,True):
                with self.subTest(endpoint=endpoint,stream=stream):
                    provider = Sequence(['not JSON',json.dumps({**VALUE,'result':'42'}),json.dumps(VALUE)])
                    with TestClient(create_app(settings=ServerSettings(antislop_mode='off'),provider=provider)) as client:
                        response = client.post('/v1/'+endpoint,json=body_for(endpoint,stream))
                    self.assertEqual(response.status_code,200,response.text)
                    self.assertEqual(len(provider.prompts),3)
                    if not stream:
                        data=response.json()
                        text=(data['choices'][0]['message']['content'] if endpoint=='chat/completions'
                              else data['output'][0]['content'][0]['text'])
                    else:
                        events=[json.loads(line[6:]) for line in response.text.splitlines()
                                if line.startswith('data: ') and line!='data: [DONE]']
                        if endpoint=='chat/completions':
                            text=''.join(e['choices'][0]['delta'].get('content','') for e in events)
                        else:
                            text=''.join(e['delta'] for e in events if e['type']=='response.output_text.delta')
                    self.assertEqual(json.loads(text),VALUE)

    def test_json_mode_rejects_non_object_and_never_returns_invalid_success(self):
        for stream in (False,True):
            provider=Sequence(['[]','null','{"bad":NaN}'])
            with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                response=client.post('/v1/chat/completions',json={
                    'model':'kingogpt','stream':stream,'messages':[{'role':'user','content':'JSON please'}],
                    'response_format':{'type':'json_object'}})
            self.assertEqual(response.status_code,200 if stream else 502)
            self.assertIn('invalid_model_output',response.text)
            self.assertNotIn('NaN',response.text)

    def test_invalid_and_external_schemas_fail_before_inference(self):
        for schema in ({'type':'array'}, {'type':'object','properties':{'a':{'$ref':'https://example.invalid/private'}}}):
            provider=Sequence([]);body=body_for('chat/completions')
            body['response_format']['json_schema']['schema']=schema
            with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
                response=client.post('/v1/chat/completions',json=body)
            self.assertEqual(response.status_code,400)
            self.assertEqual(provider.prompts,[])

    def test_structured_final_answers_and_tool_arguments_are_separate(self):
        tool={'type':'function','function':{'name':'lookup','parameters':{'type':'object','properties':{}}}}
        provider=Sequence(['{"operation":"op_1","parameters":{}}',
                           json.dumps({'operation':'finish','answer':json.dumps(VALUE)})])
        body=body_for('chat/completions');body['tools']=[tool]
        with TestClient(create_app(settings=ServerSettings(), provider=provider)) as client:
            first=client.post('/v1/chat/completions',json=body)
            self.assertEqual(first.json()['choices'][0]['finish_reason'],'tool_calls')
            second=client.post('/v1/chat/completions',json=body)
            self.assertEqual(json.loads(second.json()['choices'][0]['message']['content']),VALUE)
