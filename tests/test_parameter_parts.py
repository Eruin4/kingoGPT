"""Private function-string encoding must preserve ordinary public arguments."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from kingogpt.custom_tools import MAX_CUSTOM_INPUT_BYTES
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.tool_protocol import (
    ToolProtocolError, decode_parameter_text_parts, parse_decision,
    MAX_PARAMETER_TEXT_FIELDS, MAX_PARAMETER_TEXT_PATH,
)
from test_custom_tools import Provider, events

RAW=' e\u0301😀 \\t|\t|\\n|\n"quote" 서울\r\n  '
PARTS=[' e\u0301😀 ',{'codepoint':92},'t|',{'codepoint':9},'|',{'codepoint':92},'n|',
       {'codepoint':10},'"quote" 서울',{'codepoint':13},{'codepoint':10},'  ']


def descriptor(path,parts=PARTS):
    return {'path':path,'parts':parts}


def function(name='writer',schema=None,**options):
    return {'type':'function','function':{'name':name,'parameters':schema or {'type':'object'},**options}}


def decision(arguments=None,descriptors=None,**options):
    return json.dumps({'operation':'op_1','parameters':{'marker':None} if arguments is None else arguments,
        'parameter_text_parts':[descriptor(['marker'])] if descriptors is None else descriptors,**options},ensure_ascii=False)


class ParameterPartsTests(unittest.TestCase):
    def test_exact_unicode_controls_nesting_arrays_and_other_values(self):
        arguments={'marker':None,'nested':{'segments':[None,'unchanged']},'nonce':'actual','count':42,'enabled':False}
        original=copy.deepcopy(arguments)
        actual=decode_parameter_text_parts(arguments,[descriptor(['marker']),descriptor(['nested','segments',0],[''])])
        self.assertEqual(actual,{**arguments,'marker':RAW,'nested':{'segments':['','unchanged']}})
        self.assertEqual(arguments,original)

    def test_invalid_descriptors_paths_indices_and_placeholders_fail(self):
        arguments={'marker':None,'array':[None],'filled':'already','nested':{'value':None}}
        bad=[None,{},[],[{}],[{'path':['marker'],'parts':[],'extra':0}],
            [descriptor([])],[descriptor('marker')],[descriptor([True])],[descriptor(['array',False])],
            [descriptor(['array',0.0])],[descriptor(['array','0'])],[descriptor(['array',-1])],
            [descriptor(['array',1])],[descriptor(['absent'])],[descriptor(['filled'])],
            [descriptor(['marker','child'])],[descriptor(['nested'])],[descriptor(['marker'],None)],
            [descriptor(['marker'],[{'codepoint':True}])],[descriptor(['marker'],['\ud800'])],
            [descriptor(['marker']),descriptor(['marker'])],
            [descriptor(['marker']),descriptor(['absent'])],
            [descriptor(['nested','value']),descriptor(['nested'])],
            [descriptor(['x']*(MAX_PARAMETER_TEXT_PATH+1))],
            [descriptor(['marker'])]*(MAX_PARAMETER_TEXT_FIELDS+1)]
        for descriptors in bad:
            with self.subTest(descriptors=repr(descriptors)[:120]), self.assertRaises(ToolProtocolError):
                decode_parameter_text_parts(arguments,descriptors)
            self.assertEqual(arguments,{'marker':None,'array':[None],'filled':'already','nested':{'value':None}})

    def test_empty_and_reserved_looking_keys_are_literal_json_keys(self):
        arguments={'':None,'__proto__':None,'parameter_text_parts':None,'a/b~c':None}
        actual=decode_parameter_text_parts(arguments,[descriptor([key],[key]) for key in arguments])
        self.assertEqual(actual,{key:key for key in arguments})

    def test_aggregate_utf8_bytes_and_parts_are_bounded(self):
        arguments={'a':None,'b':None}
        actual=decode_parameter_text_parts(arguments,[descriptor(['a'],['é'*(MAX_CUSTOM_INPUT_BYTES//2)])])
        self.assertEqual(len(actual['a'].encode()),MAX_CUSTOM_INPUT_BYTES)
        for descriptors in (
            [descriptor(['a'],['é'*(MAX_CUSTOM_INPUT_BYTES//2)]),descriptor(['b'],['x'])],
            [descriptor(['a'],['']*(MAX_CUSTOM_INPUT_BYTES//2+1)),descriptor(['b'],['']*(MAX_CUSTOM_INPUT_BYTES//2+1))],
        ):
            with self.assertRaises(ToolProtocolError):decode_parameter_text_parts(arguments,descriptors)
        self.assertEqual(arguments,{'a':None,'b':None})

    def test_every_private_decision_form_decodes_before_original_schema(self):
        schema={'type':'object','properties':{'marker':{'type':'string','const':RAW}},'required':['marker'],'additionalProperties':False}
        args={'marker':None};parts=[descriptor(['marker'])]
        forms=[{'operation':'op_1','parameters':args,'parameter_text_parts':parts},
            {'operations':[{'operation':'op_1','parameters':args,'parameter_text_parts':parts}]},
            {'type':'function','name':'writer','arguments':json.dumps(args),'parameter_text_parts':parts},
            {'tool_calls':[{'type':'function','function':{'name':'writer','arguments':args},'parameter_text_parts':parts}]},
            {'tool_calls':[{'type':'function','function':{'name':'writer','arguments':args,'parameter_text_parts':parts}}]}]
        for form in forms:
            with self.subTest(form=form):
                call=parse_decision(json.dumps(form),[function(schema=schema)])['tool_calls'][0]
                self.assertEqual(json.loads(call['function']['arguments']),{'marker':RAW})
                self.assertNotIn('parameter_text_parts',call['function'])

    def test_outer_call_parts_are_not_dropped_and_duplicate_locations_are_rejected(self):
        nullable={'type':'object','properties':{'marker':{'type':['string','null']}}}
        call={'type':'function','function':{'name':'writer','arguments':{'marker':None}},
              'parameter_text_parts':[descriptor(['marker'])]}
        result=parse_decision(json.dumps({'tool_calls':[call]}),[function(schema=nullable)])
        self.assertEqual(json.loads(result['tool_calls'][0]['function']['arguments'])['marker'],RAW)
        call['function']['parameter_text_parts']=call['parameter_text_parts']
        with self.assertRaises(ToolProtocolError):
            parse_decision(json.dumps({'tool_calls':[call]}),[function(schema=nullable)])
        custom={'tool_calls':[{'custom':{'name':'raw'},'input_parts':[{'codepoint':92},'t']}]}
        result=parse_decision(json.dumps(custom),[{'type':'custom','custom':{'name':'raw'}}])
        self.assertEqual(result['tool_calls'][0]['custom']['input'],'\\t')

    def test_full_schema_local_references_and_constraints_still_apply(self):
        schema={'type':'object','$defs':{'literal':{'type':'string','const':RAW}},
            'properties':{'marker':{'$ref':'#/$defs/literal'}},'required':['marker'],'additionalProperties':False}
        tools=[function(schema=schema)]
        parse_decision(decision(),tools)
        for raw in (decision(descriptors=[descriptor(['marker'],['wrong'])]),decision({'marker':None,'extra':1})):
            with self.assertRaises(ToolProtocolError):parse_decision(raw,tools)

    def test_namespace_async_and_mixed_custom_calls_remain_distinct(self):
        tools=[{**function(**{'async':True}),'namespace':'writer'},
               {'type':'custom','custom':{'name':'raw'}}]
        raw=json.dumps({'operations':[
            {'operation':'op_1','parameters':{'marker':None},'parameter_text_parts':[descriptor(['marker'])]},
            {'operation':'op_2','input_parts':[{'codepoint':92},'n']} ]})
        first,second=parse_decision(raw,tools)['tool_calls']
        self.assertEqual(first['namespace'],'writer');self.assertIs(first['async'],True)
        self.assertEqual(json.loads(first['function']['arguments'])['marker'],RAW)
        self.assertEqual(second['type'],'custom');self.assertEqual(second['custom']['input'],'\\n')
        with self.assertRaises(ToolProtocolError):
            parse_decision(json.dumps({'operation':'op_2','input':'x','parameter_text_parts':[]}),tools)

    def test_search_parameters_use_same_encoding_without_new_names_or_execution(self):
        tools=[{'type':'tool_search','tool_search':{'name':'tool_search','parameters':{
            'type':'object','properties':{'query':{'type':'string'}},'required':['query'],'additionalProperties':False}}}]
        call=parse_decision(decision({'query':None},[descriptor(['query'],['find 서울'])]),tools)['tool_calls'][0]
        self.assertEqual(call['type'],'tool_search')
        self.assertEqual(json.loads(call['tool_search']['arguments']),{'query':'find 서울'})

    def test_legacy_parameters_and_legitimate_same_named_property_are_unchanged(self):
        arguments={'marker':RAW,'parameter_text_parts':'ordinary caller field','nullable':None}
        call=parse_decision(json.dumps({'operation':'op_1','parameters':arguments}),[function()])['tool_calls'][0]
        self.assertEqual(json.loads(call['function']['arguments']),arguments)

    def test_unpaired_unicode_surrogate_is_rejected_in_decisions_and_stringified_arguments(self):
        for arguments in ({'items': ['\ud800']}, {'\udfff': 'value'}):
            for parameters in (arguments, json.dumps(arguments)):
                with self.subTest(arguments=arguments, stringified=isinstance(parameters, str)):
                    raw = json.dumps({'operation': 'op_1', 'parameters': parameters})
                    with self.assertRaisesRegex(ToolProtocolError, 'unpaired Unicode surrogate'):
                        parse_decision(raw, [function()])

    def test_invalid_path_error_omits_caller_values(self):
        with self.assertRaises(ToolProtocolError) as caught:
            decode_parameter_text_parts({'PRIVATE-KEY':42},[descriptor(['PRIVATE-KEY'],['PRIVATE-VALUE'])])
        self.assertNotIn('PRIVATE',str(caught.exception))


class ParameterPartsAPITests(unittest.TestCase):
    def setUp(self):
        self.provider=Provider();self.provider.answers=[decision()]
        self.settings=ServerSettings(response_store_path=':memory:',tool_attempts=2)
        self.client=self.enterContext(TestClient(create_app(settings=self.settings,provider=self.provider)))

    def post(self,**options):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'Call writer with exact data.',
            'tools':[{'type':'function','name':'writer','parameters':{'type':'object'}}],**options})

    def test_public_stream_storage_and_continuation_contain_only_decoded_arguments(self):
        response=self.post(stream=True);self.assertEqual(response.status_code,200,response.text)
        self.assertNotIn('parameter_text_parts',response.text)
        first=events(response)[-1]['response'];call=first['output'][0]
        self.assertEqual(json.loads(call['arguments']),{'marker':RAW})
        stored=self.client.get('/v1/responses/'+first['id']).json()
        self.assertEqual(stored['output'],first['output'])
        self.provider.answers=['actual result received']
        child=self.post(previous_response_id=first['id'],tools=[],input=[
            {'type':'function_call_output','call_id':call['call_id'],'output':'caller result'}])
        self.assertEqual(child.status_code,200,child.text)
        history=self.client.get('/v1/responses/'+child.json()['id']+'/input_items',params={'order':'asc'}).json()['data']
        self.assertEqual(json.loads(next(i for i in history if i['type']=='function_call')['arguments']),{'marker':RAW})
        self.assertNotIn('parameter_text_parts',json.dumps(history))

    def test_chat_arguments_are_ordinary_json_and_no_code_is_executed(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'must-not-exist'
            code=f'from pathlib import Path\nPath({str(target)!r}).touch()\n'
            self.provider.answers=[decision(descriptors=[descriptor(['marker'],[code])])]
            response=self.client.post('/v1/chat/completions',json={'model':'kingogpt','tools':[function()],
                'messages':[{'role':'user','content':'Send caller code.'}]})
            self.assertEqual(response.status_code,200,response.text)
            call=response.json()['choices'][0]['message']['tool_calls'][0]
            self.assertEqual(json.loads(call['function']['arguments']),{'marker':code})
            self.assertFalse(target.exists())

    def test_invalid_metadata_is_not_published_and_repairs_keep_original_limit(self):
        self.provider.answers=[decision({'marker':'ambiguous'}),decision()]
        response=self.post(stream=True)
        self.assertEqual(events(response)[-1]['response']['output'][0]['type'],'function_call')
        self.assertEqual(len(self.provider.calls),2)
        self.provider.calls.clear();self.provider.answers=[decision({'marker':'PRIVATE-INVALID'})]
        response=self.post(stream=True)
        self.assertEqual(events(response)[-1]['type'],'error')
        self.assertEqual(len(self.provider.calls),2)
        self.assertNotIn('response.output_item.added',response.text)
        self.assertNotIn('PRIVATE-INVALID',response.text)

    def test_caller_history_is_not_interpreted_as_private_model_encoding(self):
        self.provider.answers=['done']
        response=self.post(tools=[],input=[
            {'type':'function_call','call_id':'call_old','name':'writer','arguments':'{"marker":null}'},
            {'type':'function_call_output','call_id':'call_old','output':'existing caller result'},
            {'role':'user','content':'Continue.'}])
        self.assertEqual(response.status_code,200,response.text)
        history=self.client.get('/v1/responses/'+response.json()['id']+'/input_items',params={'order':'asc'}).json()['data']
        self.assertIs(json.loads(next(i for i in history if i['type']=='function_call')['arguments'])['marker'],None)
