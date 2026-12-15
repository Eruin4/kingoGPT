"""Validated JSON output for an upstream without constrained decoding."""
import json
import re

from jsonschema import Draft202012Validator
from referencing import Registry

from kingogpt.tool_protocol import (
    DuplicateJSONKeyError, ToolProtocolError, require_json_unicode, serialize_model_json, unique_json_object,
    validate_schema,
)


class OutputSchemaError(ToolProtocolError):
    def __init__(self, message, instance):
        super().__init__(message)
        self.instance = instance

    def retry_feedback(self):
        """Include a small failing JSON value without traversing unbounded containers."""
        remaining_nodes = 256

        def fits(value, depth):
            nonlocal remaining_nodes
            remaining_nodes -= 1
            if remaining_nodes < 0 or depth > 8:
                return False
            if isinstance(value, str):
                return len(value) <= 256
            if isinstance(value, list):
                return all(fits(item, depth + 1) for item in value)
            if isinstance(value, dict):
                return all(fits(key, depth + 1) and fits(item, depth + 1)
                           for key, item in value.items())
            return True

        if not fits(self.instance, 0):
            return ''
        try:
            encoded = json.dumps(self.instance, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        except ValueError:
            return ''
        if not isinstance(self.instance, str) and len(encoded) > 256:
            return ''
        return '\nValue at the failing field (quoted JSON): ' + encoded


def schema_retry_excerpt(raw, limit):
    """Compact a parsed, schema-invalid draft only if its entire text then fits."""
    prefix = raw[:limit]
    if len(raw) <= limit:
        return prefix
    compact = []
    in_string = escaped = False
    for char in raw:
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in ' \t\n\r':
            continue
        compact.append(char)
        if len(compact) > limit:
            return prefix
    return ''.join(compact)


class OutputSyntaxError(ToolProtocolError):
    def __init__(self, error):
        super().__init__('Final answer must contain valid JSON without prose or code fences.')
        self.detail = error.msg
        self.position = error.pos
        self.excerpt = error.doc[max(0, error.pos - 96):error.pos + 96]

    def retry_feedback(self):
        return (f'\n{self.detail} at character {self.position}. Nearby draft text (quoted): '
                + json.dumps(self.excerpt, ensure_ascii=False))


class OutputFormatError(ValueError):
    def __init__(self, message, param):
        super().__init__(message)
        self.param = param


def normalize_format(body):
    param = 'response_format'
    value = body.get(param)
    text = body.get('text')
    if text is not None:
        if not isinstance(text, dict) or set(text) - {'format'}:
            raise OutputFormatError('Only text.format is supported.', 'text')
        if value is not None:
            raise OutputFormatError('Specify only one output format.', param)
        param = 'text'
        value = text.get('format')
    if value is None or value == {'type':'text'}:
        return None
    if not isinstance(value, dict):
        raise OutputFormatError('Output format must be an object.', param)
    if value == {'type':'json_object'}:
        return {'type':'json_object', 'schema':{'type':'object'}}
    if value.get('type') != 'json_schema':
        raise OutputFormatError('Unsupported output format type.', param)
    spec = value.get('json_schema') if param == 'response_format' else value
    if not isinstance(spec, dict) or not isinstance(spec.get('schema'), dict):
        raise OutputFormatError('json_schema requires a schema object.', param)
    if spec['schema'].get('type') != 'object':
        raise OutputFormatError('The root JSON schema must have type object.', param)
    name = spec.get('name')
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise OutputFormatError('json_schema requires a valid name of at most 64 characters.', param)
    if spec.get('strict') is not None and not isinstance(spec['strict'], bool):
        raise OutputFormatError('strict must be a boolean.', param)
    try:
        validate_schema(spec['schema'])
    except Exception:
        raise OutputFormatError('Invalid JSON schema; only local references are supported.', param) from None
    return {'type':'json_schema', 'schema':spec['schema']}


def format_instruction(spec, *, tools=False):
    if spec is None:
        return ''
    key = spec.get('envelope_key')
    if key:
        schema = {'type':'object', 'properties':{
            'tools':{'type':'array','maxItems':0}, key:spec['schema']},
            'required':['tools',key], 'additionalProperties':False}
        return ('\nAPI TRANSPORT FORMAT: Return only one JSON object matching this transport schema: '
                + json.dumps(schema, ensure_ascii=False)
                + '. The tools field must be an empty array; the other field contains the complete user answer as a JSON object. '
                'This wrapper requests no built-in chat tool. Do not add prose or fences. Preserve literal string values exactly.')
    target = 'Every decision answer string, including an independent answer alongside async calls, must contain' if tools else 'Return only'
    return ('\nOUTPUT FORMAT: ' + target + ' a valid JSON object matching this JSON schema: '
            + json.dumps(spec['schema'], ensure_ascii=False)
            + '. No markdown fences or surrounding prose. Preserve literal string values exactly.'
            + (' Function-call decisions still use the operation protocol.' if tools else ''))


def validate_output(message, spec):
    if spec is None or (message.get('tool_calls') and message.get('content') is None):
        return
    def reject_constant(_value):
        raise ValueError('Non-finite JSON number')
    try:
        value = json.loads(message.get('content') or '', parse_constant=reject_constant,
                           object_pairs_hook=unique_json_object)
    except json.JSONDecodeError as error:
        raise OutputSyntaxError(error) from None
    except DuplicateJSONKeyError:
        raise
    except ValueError:
        raise ToolProtocolError('Final answer must contain valid JSON without prose or code fences.') from None
    require_json_unicode(value)
    try:
        error = next(Draft202012Validator(spec['schema'], registry=Registry()).iter_errors(value), None)
    except Exception:
        raise ToolProtocolError('Could not validate final answer against its JSON schema.') from None
    if error:
        path = json.dumps(list(error.absolute_path), ensure_ascii=False)
        raise OutputSchemaError(f'JSON output: {path} violates {error.validator}.', error.instance)


def unwrap_json_fence(text):
    """Remove one whole-document presentation fence, preserving JSON values."""
    match = re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*', text)
    return match[1] if match else text


def unwrap_transport_envelope(text, spec):
    """Remove only this request's transport wrapper, preserving user JSON data."""
    key = spec.get('envelope_key') if spec else None
    if key is None:
        return text
    try:
        value = json.loads(unwrap_json_fence(text), object_pairs_hook=unique_json_object)
    except DuplicateJSONKeyError:
        raise
    except ValueError:
        return text  # Normal validation supplies the bounded repair/error path.
    if not isinstance(value, dict) or key not in value:
        return text  # A direct schema-compliant object is also a valid answer.
    if set(value) != {'tools',key} or value['tools'] != [] or not isinstance(value[key],dict):
        raise ToolProtocolError('Invalid structured-output transport envelope.')
    return serialize_model_json(value[key], separators=(',', ':'))
