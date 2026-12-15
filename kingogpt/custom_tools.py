"""Caller-owned text tools and bounded, whole-input grammar validation.

LLGuidance is used only as a parser, with a byte alphabet. These byte IDs are
unrelated to the native model tokenizer and are never reported as usage.
"""
from functools import lru_cache

from llguidance import LLMatcher, LLParserLimits, LLTokenizer, TokenizerWrapper

MAX_GRAMMAR_BYTES = 16_384
MAX_CUSTOM_INPUT_BYTES = 262_144
MAX_REPAIR_PREFIX_CODEPOINTS = 256


class CustomToolError(ValueError):
    def __init__(self,message,*,repair_context=None):
        super().__init__(message)
        # Private inference feedback only; never part of the public/log message.
        self.repair_context=repair_context


def tool_spec(tool):
    return tool.get(tool.get('type', 'function'), {})


def _utf8(value):
    try:
        return value.encode('utf-8')
    except UnicodeEncodeError:
        raise CustomToolError('Custom tool text must contain valid Unicode.') from None


class _Bytes:
    eos_token_id = 256
    bos_token_id = None
    tokens = [bytes([value]) for value in range(256)] + [b'<|eos|>']
    special_token_ids = [256]

    def __call__(self, value):
        return list(value if isinstance(value, bytes) else value.encode('utf-8'))


@lru_cache(maxsize=1)
def _alphabet():
    return LLTokenizer(TokenizerWrapper(_Bytes()), slices=[])


def _limits():
    return LLParserLimits(max_items_in_row=1024, initial_lexer_fuel=200_000,
        step_lexer_fuel=50_000, step_max_items=20_000, max_lexer_states=4096,
        max_grammar_size=10_000, verbose_errors=False)


@lru_cache(maxsize=32)
def _grammar(syntax, definition):
    grammar = getattr(LLMatcher, 'grammar_from_' + syntax)(definition)
    is_error, _messages = LLMatcher.validate_grammar_with_warnings(grammar, limits=_limits())
    if is_error:
        # Compiler diagnostics can contain caller literals and parser state.
        raise CustomToolError('Invalid or overly complex custom tool grammar.')
    return grammar


def normalize_custom_format(value, *, chat=False):
    if value is None:
        return {'type':'text'}
    if not isinstance(value, dict):
        raise CustomToolError('Custom tool format must be an object.')
    if value.get('type') == 'text' and set(value) == {'type'}:
        return dict(value)
    if value.get('type') != 'grammar':
        raise CustomToolError('Custom tool format must be text or grammar.')
    if chat:
        if (set(value) != {'type', 'grammar'} or not isinstance(value.get('grammar'), dict)
                or set(value['grammar']) != {'syntax','definition'}):
            raise CustomToolError('Chat custom grammar requires a grammar object.')
        value = {'type':'grammar', **value['grammar']}
    if set(value) != {'type','syntax','definition'} or value['syntax'] not in ('lark','regex'):
        raise CustomToolError('Custom grammar requires syntax lark or regex and a definition.')
    definition = value['definition']
    if not isinstance(definition, str) or not definition or len(_utf8(definition)) > MAX_GRAMMAR_BYTES:
        raise CustomToolError('Custom grammar must be a non-empty string of at most 16384 UTF-8 bytes.')
    _grammar(value['syntax'], definition)
    return dict(value)


def validate_custom_input(value, spec):
    if not isinstance(value, str):
        raise CustomToolError('Custom tool input must be a string.')
    data = _utf8(value)
    if len(data) > MAX_CUSTOM_INPUT_BYTES:
        raise CustomToolError('Custom tool input exceeds 262144 UTF-8 bytes.')
    format = spec.get('format') or {'type':'text'}
    if format['type'] == 'grammar':
        matcher = LLMatcher(_alphabet(), _grammar(format['syntax'], format['definition']),
                            log_level=0, limits=_limits())
        if not matcher.consume_tokens(list(data)) or matcher.is_error() or not matcher.is_accepting():
            raise CustomToolError('Custom tool input does not satisfy its complete grammar.',
                repair_context=_repair_context(data,format))
    return value


def decode_custom_parts(parts):
    """Losslessly decode only model-provided text and Unicode scalar parts."""
    if not isinstance(parts,list) or len(parts)>MAX_CUSTOM_INPUT_BYTES:
        raise CustomToolError('Custom input_parts must be a bounded array of text or codepoint parts.')
    output=[];size=0
    for part in parts:
        if isinstance(part,str):text=part
        elif (isinstance(part,dict) and set(part)=={'codepoint'} and type(part['codepoint']) is int
                and 0<=part['codepoint']<=0x10ffff and not 0xd800<=part['codepoint']<=0xdfff):
            text=chr(part['codepoint'])
        else:
            raise CustomToolError('Custom input_parts require strings or single Unicode scalar codepoint objects.')
        size+=len(_utf8(text))
        if size>MAX_CUSTOM_INPUT_BYTES:
            raise CustomToolError('Custom tool input exceeds 262144 UTF-8 bytes.')
        output.append(text)
    return ''.join(output)


def _repair_context(data,format):
    """Bounded parser feedback; no inferred input or grammar diagnostic text."""
    try:
        matcher=LLMatcher(_alphabet(),_grammar(format['syntax'],format['definition']),log_level=0,limits=_limits())
        prefix=matcher.validate_tokens(list(data))
        if matcher.is_error() or not 0<=prefix<=len(data) or not matcher.consume_tokens(list(data[:prefix])):
            return None
        mask=matcher.compute_bitmask()
        if matcher.is_error():return None
        allowed=[i for i in range(257) if mask[i//8]&(1<<(i%8))]
        # A byte match may end inside a Unicode scalar. Only reproduce complete
        # characters actually generated by the model; never infer missing bytes.
        text=data[:prefix].decode('utf-8',errors='ignore')[:MAX_REPAIR_PREFIX_CODEPOINTS]
        prefix_bytes=len(text.encode('utf-8'))
        return {'utf8_byte_offset':prefix,'received_byte':data[prefix] if prefix<len(data) else None,
            'allowed_next_bytes':[i for i in allowed if i<256] if len(allowed)<=8 else None,
            'end_allowed':256 in allowed,
            'candidate_prefix_codepoints':[ord(char) for char in text],
            'candidate_prefix_utf8_bytes':prefix_bytes,
            'candidate_prefix_complete':prefix_bytes==prefix}
    except Exception:
        # Optional diagnostics must never turn an invalid input into success or
        # replace its original validation failure with a parser-internal error.
        return None
