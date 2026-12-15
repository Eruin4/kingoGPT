"""Client-owned discovery data; no registry lookup or caller execution here."""
import json

from kingogpt.tool_protocol import validate_schema


class ToolSearchError(ValueError):
    def __init__(self, message, param, code='invalid_request_error'):
        super().__init__(message)
        self.param, self.code = param, code


def validate_additional_tools_item(item, param):
    if set(item) - {'id', 'type', 'role', 'tools', 'status'}:
        raise ToolSearchError('Unsupported additional_tools item field.', param)
    if item.get('role') != 'developer':
        raise ToolSearchError('Additional tools require the developer role.', param+'.role')
    if not isinstance(item.get('tools'), list):
        raise ToolSearchError('Additional tools require a tools array.', param+'.tools')
    if item.get('status') not in (None, 'completed'):
        raise ToolSearchError('Additional tools must be completed input items.', param+'.status')
    try:
        json.dumps(item, ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError):
        raise ToolSearchError('Additional tools must contain valid JSON and Unicode.', param) from None


def search_definition(tool, param):
    if set(tool) - {'type','execution','description','parameters'}:
        raise ToolSearchError('Unsupported tool search definition field.',param)
    try:
        json.dumps(tool,ensure_ascii=False,allow_nan=False).encode('utf-8')
    except (TypeError,ValueError,UnicodeError):
        raise ToolSearchError('Tool search definitions must contain valid JSON and Unicode.',param) from None
    execution='server' if tool.get('execution') is None else tool['execution']
    if execution not in ('client','server'):
        raise ToolSearchError('Tool search execution must be client or server.',param+'.execution')
    if tool.get('description') is not None and not isinstance(tool['description'],str):
        raise ToolSearchError('Tool search description must be a string.',param+'.description')
    schema = tool.get('parameters')
    if execution=='server' and schema is not None:
        raise ToolSearchError('Hosted search uses its declared paths, not client search parameters.',param+'.parameters','unsupported_parameter')
    if schema is None:
        schema = {}
    try:
        validate_schema(schema)
    except Exception:
        raise ToolSearchError('Invalid tool search parameters schema (only local references are supported).',param+'.parameters') from None
    return {'type':'tool_search','_source_param':param,'_search_execution':execution,'tool_search':{
        'name':'tool_search','description':tool.get('description') or 'Discover the caller tools needed for this task.',
        'parameters':schema}}


def validate_search_item(item, param):
    kind = item['type']
    fields = {'id','type','execution','call_id','status', 'arguments' if kind=='tool_search_call' else 'tools'}
    if set(item) - fields:
        raise ToolSearchError('Unsupported tool search item field.',param)
    execution=item.get('execution','client')
    if execution not in ('client','server'):
        raise ToolSearchError('Tool search execution must be client or server.',param+'.execution')
    item['execution'] = execution
    if execution=='server' and item.get('call_id') is not None:
        raise ToolSearchError('Hosted tool search uses a null call_id.',param+'.call_id')
    if execution=='client' and (not isinstance(item.get('call_id'),str) or not item['call_id'].strip()):
        raise ToolSearchError('Client tool search requires a non-empty call_id.',param+'.call_id')
    if item.get('status') not in (None,'completed'):
        raise ToolSearchError('Only completed tool search items may be supplied as history.',param+'.status')
    item['status'] = 'completed'
    if kind == 'tool_search_call':
        if not isinstance(item.get('arguments'),dict):
            raise ToolSearchError('Tool search arguments must be an object.',param+'.arguments')
        if execution=='server':
            args=item['arguments'];paths=args.get('paths')
            if (set(args)!={'paths'} or not isinstance(paths,list) or not paths
                    or any(not isinstance(p,str) or not p.strip() for p in paths) or len(set(paths))!=len(paths)):
                raise ToolSearchError('Hosted search arguments require distinct nonempty paths.',param+'.arguments')
    elif not isinstance(item.get('tools'),list):
        raise ToolSearchError('Tool search output requires a tools array.',param+'.tools')
    try:
        json.dumps(item,ensure_ascii=False,allow_nan=False).encode('utf-8')
    except (TypeError,ValueError,UnicodeError):
        raise ToolSearchError('Tool search data must contain valid JSON and Unicode.',param) from None


def record_identity(tool):
    return tool['type'], tool.get('namespace'), tool[tool['type']]['name']


def _schema_identity(value):
    # Python equality conflates JSON booleans and numbers (True == 1).
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',', ':'),allow_nan=False)


def loaded_catalog(declared, loaded, *, include_deferred=False):
    """Identical rediscovery is idempotent; conflicting schemas never overwrite."""
    records = {}
    for tool in declared:
        key = record_identity(tool)
        if key in records:
            raise ToolSearchError('Duplicate callable definition.',tool['_source_param'])
        records[key] = tool
    for tool in loaded:
        key = record_identity(tool)
        previous = records.get(key)
        if previous is not None:
            if _schema_identity(previous[previous['type']]) != _schema_identity(tool[tool['type']]):
                raise ToolSearchError('Loaded tool conflicts with an earlier callable schema.',tool['_source_param'])
            if previous.get('_namespace_description') != tool.get('_namespace_description'):
                raise ToolSearchError('Loaded namespace description conflicts with an earlier definition.',tool['_source_param'])
        records[key] = {**tool,'_deferred':False}
    searchable = {}
    for tool in records.values():
        if not tool.get('_deferred'):
            continue
        namespace = tool.get('namespace')
        if namespace is not None and not tool.get('_deferred_root'):
            searchable[('namespace',namespace)] = {
                'type':'namespace','name':namespace,'description':tool.get('_namespace_description')}
        else:
            spec = tool[tool['type']]
            searchable[(tool['type'],spec['name'])] = {
                'type':tool['type'],'name':spec['name'],'description':spec.get('description')}
    return [{**tool,'_searchable':list(searchable.values())} if tool['type']=='tool_search' else tool
            for tool in records.values() if include_deferred or not tool.get('_deferred')]
