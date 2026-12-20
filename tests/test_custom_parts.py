"""The private model codec must preserve public raw tool inputs exactly."""
import json
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from kingogpt.custom_tools import (
    CustomToolError, MAX_CUSTOM_INPUT_BYTES, MAX_REPAIR_PREFIX_CODEPOINTS, decode_custom_parts,
    normalize_custom_format, validate_custom_input,
)
from kingogpt.openai_server import ServerSettings, create_app
from kingogpt.tool_protocol import ToolProtocolError, parse_decision
from test_custom_tools import Provider, custom, events


def encoded(parts, **fields):
    return json.dumps({'operation':'op_1', 'input_parts':parts, **fields}, ensure_ascii=False)


def grammar(definition):
    return {'format':normalize_custom_format({'type':'grammar', 'syntax':'regex', 'definition':definition})}


class CustomPartsCodecTests(unittest.TestCase):
    def test_exact_controls_literal_backslashes_and_unicode_without_normalization(self):
        parts = [' e\u0301서울😀', {'codepoint':9}, {'codepoint':92}, 't',
                 {'codepoint':10}, {'codepoint':13}, {'codepoint':0}, {'codepoint':0x10ffff}, ' ']
        self.assertEqual(decode_custom_parts(parts), ' e\u0301서울😀\t\\t\n\r\0\U0010ffff ')
        self.assertEqual(decode_custom_parts([]), '')

    def test_malformed_parts_and_non_scalars_are_rejected(self):
        bad = [None, 'text', {}, [None], [9], [True], [[]], [{'codepoint':True}],
               [{'codepoint':9.0}], [{'codepoint':'9'}], [{'codepoint':-1}],
               [{'codepoint':0x110000}], [{'codepoint':0xd800}], [{'codepoint':0xdfff}],
               [{'codepoint':9,'extra':0}], [{'unknown':9}], ['\ud800']]
        for parts in bad:
            with self.subTest(parts=repr(parts)), self.assertRaises(CustomToolError):
                decode_custom_parts(parts)

    def test_utf8_byte_and_part_count_bounds(self):
        self.assertEqual(len(decode_custom_parts(['é'*(MAX_CUSTOM_INPUT_BYTES//2)]).encode()), MAX_CUSTOM_INPUT_BYTES)
        for parts in (['é'*(MAX_CUSTOM_INPUT_BYTES//2), 'x'], ['']*(MAX_CUSTOM_INPUT_BYTES+1)):
            with self.assertRaises(CustomToolError):
                decode_custom_parts(parts)

    def test_all_private_decision_forms_decode_and_legacy_input_remains_exact(self):
        parts = [{'codepoint':92}, 't', {'codepoint':9}, '서울', {'codepoint':10}]
        expected = '\\t\t서울\n'
        tools = [{'type':'custom','custom':{'name':'writer'}}]
        forms = [
            {'operation':'op_1','input_parts':parts},
            {'operations':[{'operation':'op_1','input_parts':parts}]},
            {'type':'custom','name':'writer','input_parts':parts},
            {'tool_calls':[{'type':'custom','custom':{'name':'writer','input_parts':parts}}]},
            {'operation':'op_1','input':expected},
        ]
        for form in forms:
            with self.subTest(form=form):
                call=parse_decision(json.dumps(form),tools)['tool_calls'][0]
                self.assertEqual(call['custom'],{'name':'writer','input':expected})
                self.assertNotIn('input_parts',json.dumps(call))

    def test_namespace_async_and_mixed_function_batch_keep_their_contracts(self):
        tools=[{'type':'custom','namespace':'writer','custom':{'name':'raw','async':True}},
               {'type':'function','function':{'name':'sum','parameters':{'type':'object'}}}]
        raw=json.dumps({'operations':[{'operation':'op_1','input_parts':[{'codepoint':92},'n']},
                                      {'operation':'op_2','parameters':{'value':42}}]})
        calls=parse_decision(raw,tools)['tool_calls']
        self.assertEqual(calls[0]['custom']['input'],'\\n')
        self.assertEqual(calls[0]['namespace'],'writer')
        self.assertIs(calls[0]['async'],True)
        self.assertEqual(json.loads(calls[1]['function']['arguments']),{'value':42})

    def test_ambiguous_encoding_and_function_or_search_parts_are_rejected(self):
        tools=[{'type':'custom','custom':{'name':'writer'}}]
        for extra in ({'input':None},{'input':''},{'input':'x'}):
            with self.subTest(extra=extra), self.assertRaises(ToolProtocolError):
                parse_decision(encoded(['x'],**extra),tools)
        for tool in ({'type':'function','function':{'name':'writer','parameters':{'type':'object'}}},
                     {'type':'tool_search','tool_search':{'name':'tool_search','parameters':{'type':'object'}}}):
            with self.subTest(tool=tool), self.assertRaises(ToolProtocolError):
                parse_decision(encoded(['x'],parameters={}),[tool])

    def test_full_unchanged_grammar_is_required_after_decode(self):
        spec={'name':'writer',**grammar(re.escape('\\t\t서울\n'))}
        tool={'type':'custom','custom':spec}
        self.assertEqual(parse_decision(encoded([{'codepoint':92},'t',{'codepoint':9},'서울',{'codepoint':10}]),[tool])['tool_calls'][0]['custom']['input'],'\\t\t서울\n')
        with self.assertRaises(ToolProtocolError):
            parse_decision(encoded([{'codepoint':9},'t',{'codepoint':9},'서울',{'codepoint':10}]),[tool])

    def test_private_feedback_uses_utf8_offsets_and_bounded_next_bytes(self):
        for text, definition, offset, received, allowed, end in (
            ('서울x','서울-42',6,120,[45],False),
            ('abcd','abc',3,100,[],True),
            ('ab','abc',2,None,[99],False),
            ('x','[0-9]',0,120,None,False),
        ):
            with self.subTest(text=text), self.assertRaises(CustomToolError) as caught:
                validate_custom_input(text,grammar(definition))
            self.assertEqual(caught.exception.repair_context,{'utf8_byte_offset':offset,
                'received_byte':received,'allowed_next_bytes':allowed,'end_allowed':end,
                'candidate_prefix_codepoints':[ord(c) for c in text.encode()[:offset].decode()],
                'candidate_prefix_utf8_bytes':offset,'candidate_prefix_complete':True})
            self.assertEqual(str(caught.exception),'Custom tool input does not satisfy its complete grammar.')

    def test_optional_feedback_failure_cannot_bypass_validation(self):
        with patch('kingogpt.custom_tools._repair_context',return_value=None):
            with self.assertRaises(CustomToolError) as caught:
                validate_custom_input('bad',grammar('SECRET'))
            self.assertIsNone(caught.exception.repair_context)
            self.assertNotIn('SECRET',str(caught.exception))

    def test_feedback_never_turns_a_partial_utf8_scalar_into_a_codepoint(self):
        for actual, expected in [('êz','éz'),('😁b','😀b')]:
            with self.subTest(actual=actual), self.assertRaises(CustomToolError) as caught:
                validate_custom_input(actual,grammar(re.escape(expected)))
            context=caught.exception.repair_context
            self.assertGreater(context['utf8_byte_offset'],0)
            self.assertEqual(context['candidate_prefix_codepoints'],[])
            self.assertEqual(context['candidate_prefix_utf8_bytes'],0)
            self.assertIs(context['candidate_prefix_complete'],False)

    def test_feedback_sample_is_bounded_and_contains_only_model_generated_prefix(self):
        actual='서울'*200+'?'
        with self.assertRaises(CustomToolError) as caught:
            validate_custom_input(actual,grammar(re.escape('서울'*200+'!')))
        context=caught.exception.repair_context
        self.assertEqual(len(context['candidate_prefix_codepoints']),MAX_REPAIR_PREFIX_CODEPOINTS)
        sample=''.join(map(chr,context['candidate_prefix_codepoints']))
        self.assertEqual(sample,actual[:MAX_REPAIR_PREFIX_CODEPOINTS])
        self.assertEqual(context['candidate_prefix_utf8_bytes'],len(sample.encode()))
        self.assertLess(context['candidate_prefix_utf8_bytes'],context['utf8_byte_offset'])
        self.assertIs(context['candidate_prefix_complete'],False)
        self.assertNotIn(ord('!'),context['candidate_prefix_codepoints'])

    def test_prefix_feedback_does_not_synthesize_or_normalize_any_input(self):
        actual='e\u0301\\t?'
        with self.assertRaises(CustomToolError) as caught:
            validate_custom_input(actual,grammar(re.escape('e\u0301\\t!')))
        context=caught.exception.repair_context
        self.assertEqual(context['candidate_prefix_codepoints'],[ord(c) for c in actual[:-1]])
        self.assertEqual(context['candidate_prefix_utf8_bytes'],len(actual[:-1].encode()))
        self.assertIs(context['candidate_prefix_complete'],True)
        self.assertEqual(actual,'e\u0301\\t?')


class CustomPartsAPITests(unittest.TestCase):
    def setUp(self):
        self.provider=Provider()
        self.client=self.enterContext(TestClient(create_app(provider=self.provider,
            settings=ServerSettings(response_store_path=':memory:',tool_attempts=2))))

    def post(self, **options):
        return self.client.post('/v1/responses',json={'model':'kingogpt','input':'send exact text',
            'tools':[custom()],**options})

    def test_raw_public_stream_storage_and_continuation_do_not_expose_parts(self):
        raw='\\t\t서울\n<!-- literal -->\n'
        self.provider.answers=[encoded([{'codepoint':92},'t',{'codepoint':9},'서울',{'codepoint':10},'<!-- literal -->',{'codepoint':10}])]
        response=self.post(stream=True)
        self.assertEqual(response.status_code,200,response.text)
        self.assertNotIn('input_parts',response.text)
        payload=events(response)[-1]['response']
        call=payload['output'][0]
        self.assertEqual(call['input'],raw)
        self.assertEqual(self.client.get('/v1/responses/'+payload['id']).json()['output'][0]['input'],raw)
        self.provider.answers=['done']
        child=self.post(tools=[],previous_response_id=payload['id'],input=[
            {'type':'custom_tool_call_output','call_id':call['call_id'],'output':'actual result'}])
        self.assertEqual(child.status_code,200,child.text)
        history=self.client.get('/v1/responses/'+child.json()['id']+'/input_items',params={'order':'asc'}).json()['data']
        self.assertEqual(next(item for item in history if item['type']=='custom_tool_call')['input'],raw)
        self.assertNotIn('input_parts',json.dumps(history))

    def test_bounded_repair_corrects_encoding_without_weakening_grammar(self):
        self.provider.answers=[encoded([{'codepoint':9},'t']),encoded([{'codepoint':92},'t'])]
        response=self.post(tools=[custom(format=grammar(re.escape('\\t'))['format'])])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['input'],'\\t')
        self.assertEqual(len(self.provider.calls),2)
        self.assertIn('"allowed_next_bytes": [92]',self.provider.calls[1][0])
        self.assertIn('UTF-8 bytes, not Unicode codepoints',self.provider.calls[1][0])

    def test_prefix_feedback_does_not_override_caller_intent_or_complete_missing_data(self):
        # Both prefixes fit the grammar; only the second follows the user's intent.
        self.provider.answers=[encoded(['AB?']),encoded(['CD42'])]
        response=self.post(input='Send CD42.',tools=[custom(format=grammar('(AB|CD)[0-9]{2}')['format'])])
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['output'][0]['input'],'CD42')
        retry=self.provider.calls[1][0]
        self.assertIn('"candidate_prefix_codepoints": [65, 66]',retry)
        self.assertIn('Grammar validity alone does not establish caller intent',retry)
        self.assertIn('Return the whole decision and whole input',retry)

    def test_final_invalid_encoding_never_publishes_calls_or_private_feedback(self):
        self.provider.answers=[encoded([{'codepoint':9}])]
        response=self.post(stream=True,tools=[custom(format=grammar('PRIVATE-CALLER-TEXT')['format'])])
        self.assertEqual(events(response)[-1]['type'],'error')
        self.assertEqual(len(self.provider.calls),2)
        self.assertNotIn('PRIVATE-CALLER-TEXT',json.dumps(events(response)[-1]))
        for private in ('allowed_next_bytes','candidate_prefix_codepoints','input_parts','output_item.added'):
            self.assertNotIn(private,response.text)

    def test_private_encoding_is_not_accepted_in_public_call_history(self):
        response=self.post(input=[{'type':'custom_tool_call','call_id':'call_x',
            'name':'writer','input_parts':['x']}])
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.provider.calls,[])

    def test_decoded_code_remains_caller_owned_and_chat_uses_public_string(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'must-not-exist'
            source=f'from pathlib import Path\nPath({str(target)!r}).touch()\n'
            self.provider.answers=[encoded(source.splitlines(keepends=True))]
            response=self.client.post('/v1/chat/completions',json={'model':'kingogpt',
                'messages':[{'role':'user','content':'send code'}],
                'tools':[{'type':'custom','custom':{'name':'writer'}}]})
            self.assertEqual(response.status_code,200,response.text)
            call=response.json()['choices'][0]['message']['tool_calls'][0]
            self.assertEqual(call['custom'],{'name':'writer','input':source})
            self.assertNotIn('input_parts',json.dumps(call))
            self.assertFalse(target.exists())

