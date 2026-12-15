"""Pure selection of caller-declared schemas; no caller operation execution."""
from copy import deepcopy
import json

from kingogpt.tool_search import ToolSearchError, record_identity


def surfaces(catalog):
    result={}
    kinds={}
    for tool in catalog:
        if not tool.get('_deferred'):
            continue
        root=tool.get('_deferred_root',False)
        name=tool[tool['type']]['name'] if root else tool.get('namespace')
        kind='root' if root else 'namespace'
        if not isinstance(name,str) or not name:
            raise ToolSearchError('Deferred tools require an explicit search surface.',tool['_source_param'])
        if name in kinds and kinds[name]!=kind:
            raise ToolSearchError('A root tool and namespace cannot share a hosted search path.',tool['_source_param'])
        kinds[name]=kind
        result.setdefault(name,[]).append(tool)
    return result


def parameters(catalog):
    names=list(surfaces(catalog))
    return {'type':'object','properties':{'paths':{'type':'array','items':{'type':'string','enum':names},
        'minItems':1,'maxItems':len(names),'uniqueItems':True}},'required':['paths'],'additionalProperties':False}


def select(catalog, paths):
    available=surfaces(catalog)
    if (not isinstance(paths,list) or not paths or any(not isinstance(p,str) or p not in available for p in paths)
            or len(paths)!=len(set(paths))):
        raise ToolSearchError('Hosted search must load distinct currently deferred paths.','tools',code='tool_call_failed')
    selected=[];public=[]
    for path in paths:
        members=available[path]
        selected.extend(members)
        definitions=[deepcopy(tool['_public_definition']) for tool in members]
        if members[0].get('_deferred_root'):
            public.extend(definitions)
        else:
            public.append({'type':'namespace','name':path,'description':members[0]['_namespace_description'],
                           'tools':definitions})
    identities={record_identity(tool) for tool in selected}
    updated=[{**tool,'_deferred':False} if record_identity(tool) in identities else tool for tool in catalog]
    return updated,public


def validate_pairs(items):
    pending=None
    for index,item in enumerate(items):
        server=item.get('type') in ('tool_search_call','tool_search_output') and item.get('execution')=='server'
        if pending is not None and (not server or item['type']!='tool_search_output'):
            raise ToolSearchError('Hosted search calls require their next actual search output.',f'input.{index}')
        if not server:
            continue
        if item['type']=='tool_search_call':
            pending=item['arguments']['paths']
        else:
            if pending is None:
                raise ToolSearchError('Hosted search output requires an earlier paired search call.',f'input.{index}')
            if any(not isinstance(tool,dict) or tool.get('name') not in pending for tool in item['tools']):
                raise ToolSearchError('Hosted search output must match its requested paths.',f'input.{index}.tools')
            pending=None
    if pending is not None:
        raise ToolSearchError('Hosted search call is missing its actual search output.','input')


def transcript(call, output):
    return [
        {'role':'assistant','content':'Hosted tool discovery: '+json.dumps(call['arguments'],ensure_ascii=False)},
        {'role':'developer','_additional_tools':True,'content':
            'Hosted search loaded these caller definitions at this point: '+json.dumps(output['tools'],ensure_ascii=False)},
    ]
