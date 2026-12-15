"""Project deprecated Chat function fields onto the existing caller-tool protocol.

Only wire compatibility lives here. Functions remain caller-owned operations.
"""
import re


class LegacyChatError(ValueError):
    def __init__(self, message, param):
        super().__init__(message)
        self.param = param


def _name(value, param):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value) is None:
        raise LegacyChatError('Function names require 1..64 letters, digits, underscores or dashes.', param)
    return value


def normalize(body):
    """Return a separate internal request and whether output uses function_call."""
    legacy = 'functions' in body or 'function_call' in body
    result = dict(body)
    if legacy:
        if body.get('tools') is not None or body.get('tool_choice') is not None:
            raise LegacyChatError('Use functions/function_call or tools/tool_choice in one request.', 'functions' if 'functions' in body else 'function_call')
        functions = body.get('functions', [])
        if not isinstance(functions, list):
            raise LegacyChatError('`functions` must be an array.', 'functions')
        tools = []
        names = set()
        for index, function in enumerate(functions):
            param = f'functions.{index}'
            if not isinstance(function, dict):
                raise LegacyChatError('Function definition must be an object.', param)
            name = _name(function.get('name'), param+'.name')
            if name in names:
                raise LegacyChatError('Duplicate function name.', param+'.name')
            names.add(name)
            if 'description' in function and not isinstance(function['description'], str):
                raise LegacyChatError('Function description must be text.', param+'.description')
            # The deprecated contract defines omission as an empty parameter
            # list, rather than an unconstrained arbitrary argument object.
            definition = {**function, 'parameters':function.get('parameters',
                {'type':'object', 'properties':{}, 'additionalProperties':False})}
            tools.append({'type':'function', 'function':definition})
        choice = body.get('function_call', 'auto' if functions else 'none')
        if choice not in ('auto', 'none'):
            if not isinstance(choice, dict) or set(choice) != {'name'}:
                raise LegacyChatError('Function choice must be auto, none or a named function.', 'function_call')
            name = _name(choice['name'], 'function_call.name')
            if name not in names:
                raise LegacyChatError('Selected function was not declared.', 'function_call.name')
            choice = {'type':'function', 'function':{'name':name}}
        result.update(tools=tools, tool_choice=choice, parallel_tool_calls=False)

    messages = body.get('messages')
    if not isinstance(messages, list):
        return result, legacy  # The common message validator reports this.
    used_ids = {call['id'] for m in messages if isinstance(m,dict) and isinstance(m.get('tool_calls'),list)
                for call in m['tool_calls'] if isinstance(call,dict) and isinstance(call.get('id'),str)}
    converted = []
    pending = None
    for index, message in enumerate(messages):
        param = f'messages.{index}'
        if isinstance(message, dict) and message.get('role') == 'function':
            if pending is None:
                raise LegacyChatError('Function result needs a preceding unresolved assistant function call.', param+'.name')
            name = _name(message.get('name'), param+'.name')
            if name != pending[0]:
                raise LegacyChatError('Function result name must match the preceding assistant call.', param+'.name')
            if 'content' not in message or (message['content'] is not None and not isinstance(message['content'],str)):
                raise LegacyChatError('Function content must be text or null.', param+'.content')
            converted.append({**message, 'role':'tool', 'tool_call_id':pending[1], 'content':message['content'] or ''})
            pending = None
            continue
        if pending is not None:
            raise LegacyChatError('Assistant function call needs its matching function result before another message.', param)
        call = message.get('function_call') if isinstance(message,dict) else None
        if call is None:
            converted.append(message)
            continue
        if message.get('role') != 'assistant' or not isinstance(call,dict):
            raise LegacyChatError('`function_call` requires an assistant function object.', param+'.function_call')
        if message.get('tool_calls') is not None:
            raise LegacyChatError('Assistant message cannot combine function_call and tool_calls.', param+'.function_call')
        name = _name(call.get('name'), param+'.function_call.name')
        if not isinstance(call.get('arguments'),str):
            raise LegacyChatError('Function arguments must be a JSON string.', param+'.function_call.arguments')
        # Private deterministic IDs only connect this legacy history pair.
        # Avoid every caller-supplied modern ID, including later history entries.
        ident = f'call_legacy_{index}'
        while ident in used_ids:
            ident += '_'
        used_ids.add(ident)
        pending = name, ident, param+'.function_call'
        converted.append({k:v for k,v in message.items() if k != 'function_call'} | {
            'tool_calls':[{'id':ident,'type':'function','function':dict(call)}]})
    if pending is not None:
        raise LegacyChatError('Assistant function call needs a matching function result.', pending[2])
    result['messages'] = converted
    return result, legacy


def source_param(param):
    """Keep validation errors in the caller's deprecated field vocabulary."""
    param = re.sub(r'^tools\.(\d+)\.function(?:\.|$)', r'functions.\1.', param)
    param = re.sub(r'^tools\.(\d+)(?=\.|$)', r'functions.\1', param)
    return param.replace('tool_choice.function', 'function_call').replace('tool_choice','function_call')


def project(message):
    calls = message.get('tool_calls') or []
    if not calls:
        return message
    if len(calls) != 1 or calls[0]['type'] != 'function':
        raise ValueError('Validated legacy output requires one function call.')
    return {k:v for k,v in message.items() if k != 'tool_calls'} | {'function_call':dict(calls[0]['function'])}
