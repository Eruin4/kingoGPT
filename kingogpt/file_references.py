"""Materialize caller-scoped upload references before native media processing."""
import asyncio
import base64

from kingogpt.exceptions import FileInputError, ImageInputError
from kingogpt.file_inputs import file_bytes
from kingogpt.file_store import FileNotFound
from kingogpt.media import image_bytes


class FileReferenceError(FileInputError):
    pass


async def materialize_files(items, file_store, owner, *, response_input, remaining_bytes):
    cache, encoded = {}, {}
    changed = False
    result = []
    for index, item in enumerate(items):
        field = 'output' if response_input and item.get('type') in ('function_call_output','custom_tool_call_output') else 'content'
        content = item.get(field)
        if not isinstance(content, list):
            result.append(item)
            continue
        parts = []
        for part_index, part in enumerate(content):
            kind = part.get('type')
            fields = part.get('file') if kind == 'file' else part
            if kind not in ('file', 'input_file', 'input_image') or not isinstance(fields, dict) or fields.get('file_id') is None:
                parts.append(part)
                continue
            param = f'{"input" if response_input else "messages"}.{index}.{field}.{part_index}'
            file_id = fields['file_id']
            try:
                if file_id not in cache:
                    cache[file_id] = await asyncio.to_thread(file_store.get, owner, file_id, content=True)
                metadata, data = cache[file_id]
            except FileNotFound:
                raise FileReferenceError('File was not found or has expired.', param=param) from None
            remaining_bytes -= len(data)
            if remaining_bytes < 0:
                raise FileInputError('Total attachment bytes exceed the 20 MB gateway limit.', param=param)
            if (file_id, kind) not in encoded:
                try:
                    attachment = image_bytes(data, 1) if kind == 'input_image' else file_bytes(data, 1, filename=metadata['filename'], pdf_only=not response_input)
                except ImageInputError as exc:
                    raise FileInputError(str(exc), param=param) from None
                encoded[file_id, kind] = 'data:' + attachment['mime'] + ';base64,' + base64.b64encode(data).decode('ascii')
            copy = dict(fields)
            copy.pop('file_id', None)
            if kind == 'input_image':
                copy['image_url'] = encoded[file_id, kind]
            else:
                copy['file_data'] = encoded[file_id, kind]
                if copy.get('filename') is None:
                    copy['filename'] = metadata['filename']
            parts.append({**part, 'file': copy} if kind == 'file' else copy)
            changed = True
        result.append({**item, field: parts})
    return result, changed
