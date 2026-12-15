"""Validate caller tool selection before media, inference or durable queuing."""
from kingogpt.custom_tools import tool_spec


class ToolChoiceError(ValueError):
    def __init__(self, message, param='tool_choice'):
        super().__init__(message)
        self.param = param


def _selector(value, *, responses, param):
    if not isinstance(value,dict) or value.get('type') not in ('function','custom'):
        raise ToolChoiceError('Only function and custom tool selectors are supported.',param)
    kind=value['type']
    if responses:
        if set(value) != {'type','name'}:
            raise ToolChoiceError('Responses tool selectors require type and name.',param)
        spec=value
    else:
        if set(value) != {'type',kind} or not isinstance(value.get(kind),dict) or set(value[kind]) != {'name'}:
            raise ToolChoiceError('Chat tool selectors require a named function or custom object.',param)
        spec=value[kind]
    if not isinstance(spec.get('name'),str) or not spec['name']:
        raise ToolChoiceError('Tool selectors require a non-empty name.',param+'.name' if responses else param+'.'+kind+'.name')
    return kind,spec['name']


def select_tools(tools, value, *, responses=False):
    """Return callable definitions and the effective internal choice mode.

    The original request remains the source for public response metadata.
    Named choices stay dictionaries so validation can require exactly one call;
    allowed sets normalize to their auto/required mode after subset selection.
    """
    if value in (None,'auto','none','required'):
        if value=='none':
            return [],value
        if value=='required' and not tools:
            raise ToolChoiceError('Required tool choice needs at least one callable tool.')
        return tools,value
    if not isinstance(value,dict):
        raise ToolChoiceError('Unsupported tool choice.')
    # Public named selectors have no namespace field in the SDK contract.
    # Match root callables only; never silently choose a same-named group.
    catalog={(tool['type'],tool_spec(tool)['name']):tool for tool in tools if tool.get('namespace') is None}
    if value.get('type')=='allowed_tools':
        if responses:
            if set(value) != {'type','mode','tools'}:
                raise ToolChoiceError('Responses allowed_tools requires mode and tools.')
            allowed=value
            base='tool_choice'
        else:
            if set(value) != {'type','allowed_tools'} or not isinstance(value.get('allowed_tools'),dict):
                raise ToolChoiceError('Chat allowed_tools requires an allowed_tools object.')
            allowed=value['allowed_tools']
            if set(allowed) != {'mode','tools'}:
                raise ToolChoiceError('Allowed tools require mode and tools.','tool_choice.allowed_tools')
            base='tool_choice.allowed_tools'
        mode=allowed.get('mode')
        if mode not in ('auto','required'):
            raise ToolChoiceError('Allowed tool mode must be auto or required.',base+'.mode')
        if not isinstance(allowed.get('tools'),list):
            raise ToolChoiceError('Allowed tools must be an array.',base+'.tools')
        identities=set()
        for index,selector in enumerate(allowed['tools']):
            param=base+f'.tools.{index}'
            identity=_selector(selector,responses=responses,param=param)
            if identity not in catalog:
                raise ToolChoiceError('Allowed tool was not declared with the same name and type.',param)
            identities.add(identity)
        selected=[tool for identity,tool in catalog.items() if identity in identities]
        if mode=='required' and not selected:
            raise ToolChoiceError('Required allowed_tools needs at least one callable tool.',base+'.tools')
        return selected,mode
    identity=_selector(value,responses=responses,param='tool_choice')
    if identity not in catalog:
        raise ToolChoiceError('Selected tool was not declared with the same name and type.')
    return [catalog[identity]],value
