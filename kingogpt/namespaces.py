"""Eager Responses namespaces: group identity, never a second executor."""


class NamespaceError(ValueError):
    def __init__(self, message, param):
        super().__init__(message)
        self.param = param


def flatten_response_tools(tools):
    """Copy public definitions into private callable records with exact scope.

    The public request remains unchanged for response metadata and storage.
    Namespace members are function/custom definitions, not recursive groups.
    Deferred loading and programmatic callers are checked by the usual converter.
    """
    result = []
    groups = set()
    for index, tool in enumerate(tools):
        param = f'tools.{index}'
        if not isinstance(tool, dict):
            raise NamespaceError('Tool definitions must be objects.', param)
        if tool.get('type') != 'namespace':
            if 'namespace' in tool:
                raise NamespaceError('Declare grouped tools inside a namespace definition.', param+'.namespace')
            result.append((dict(tool), None, None, param))
            continue
        if set(tool) - {'type', 'name', 'description', 'tools'}:
            raise NamespaceError('Unsupported namespace definition field.', param)
        name = tool.get('name')
        if not isinstance(name, str) or not name.strip():
            raise NamespaceError('Namespace requires a non-empty name.', param+'.name')
        if name in groups:
            raise NamespaceError('Duplicate namespace name.', param+'.name')
        groups.add(name)
        if not isinstance(tool.get('description'), str):
            raise NamespaceError('Namespace requires a description string.', param+'.description')
        if not isinstance(tool.get('tools'), list):
            raise NamespaceError('Namespace tools must be an array.', param+'.tools')
        names = set()
        for child_index, child in enumerate(tool['tools']):
            child_param = param+f'.tools.{child_index}'
            if not isinstance(child, dict) or child.get('type') not in ('function', 'custom'):
                raise NamespaceError('Namespace members must be function or custom tools.', child_param)
            if 'namespace' in child:
                raise NamespaceError('A namespace member cannot override its group.', child_param+'.namespace')
            child_name = child.get('name')
            if not isinstance(child_name, str) or not child_name:
                raise NamespaceError('Tool requires a non-empty name.', child_param+'.name')
            if child_name in names:
                raise NamespaceError('Duplicate tool name within namespace.', child_param+'.name')
            names.add(child_name)
            result.append((dict(child), name, tool['description'], child_param))
    return result
