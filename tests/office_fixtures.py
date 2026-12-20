"""Small OOXML containers for validation/transport tests, not native inference."""
from io import BytesIO
import zipfile

from kingogpt.office_files import CONTENT_NAMESPACE, MAIN_PARTS


def office_bytes(extension='docx', *, extra=(), metadata=None, main_data=b'<document/>'):
    part, mime = MAIN_PARTS[extension]
    metadata = metadata if metadata is not None else (
        f'<Types xmlns="{CONTENT_NAMESPACE}"><Override PartName="/{part}" ContentType="{mime}"/></Types>').encode()
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as package:
        package.writestr('[Content_Types].xml', metadata)
        package.writestr('_rels/.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>')
        package.writestr(part, main_data)
        for name, value in extra:
            package.writestr(name, value)
    return stream.getvalue()
