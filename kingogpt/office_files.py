"""Bounded OOXML package identification; document content stays opaque here."""
from io import BytesIO
import struct
from xml.etree import ElementTree
import zipfile
import zlib

from kingogpt.exceptions import FileInputError

DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
XLSX = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
PPTX = 'application/vnd.openxmlformats-officedocument.presentationml.presentation'
OFFICE_TYPES = {'docx': DOCX, 'xlsx': XLSX, 'pptx': PPTX}
MAIN_PARTS = {'docx': ('word/document.xml', DOCX + '.main+xml'),
              'xlsx': ('xl/workbook.xml', XLSX + '.main+xml'),
              'pptx': ('ppt/presentation.xml', PPTX + '.main+xml')}
CONTENT_TYPES = '[Content_Types].xml'
CONTENT_NAMESPACE = 'http://schemas.openxmlformats.org/package/2006/content-types'
MAX_DIRECTORY_BYTES = 4_000_000
MAX_ENTRIES = 16_384
MAX_CONTENT_TYPES_BYTES = 65_536


class _NoDTDTreeBuilder(ElementTree.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise FileInputError('Document type declarations are not supported in Office metadata.')


def _bounded_directory(data):
    # ZipFile reads the central directory eagerly. Bound it before opening the
    # archive, including its ZIP64 alternative, rather than after allocation.
    position = len(data)
    lower = max(0, len(data) - 22 - 65_535)
    while True:
        position = data.rfind(b'PK\x05\x06', lower, position)
        if position < 0:
            raise FileInputError('Invalid Office ZIP directory.')
        if position + 22 <= len(data):
            _, disk, directory_disk, count, total_count, size, offset, comment = struct.unpack_from('<4sHHHHIIH', data, position)
            if position + 22 + comment == len(data):
                break
    if (disk or directory_disk or count != total_count or total_count == 0xffff
            or size == 0xffffffff or offset == 0xffffffff
            or data[max(0, position - 20):position - 16] == b'PK\x06\x07'):
        raise FileInputError('Split and ZIP64 Office packages are not supported.')
    if total_count > MAX_ENTRIES or size > MAX_DIRECTORY_BYTES:
        raise FileInputError('Office package directory exceeds gateway limits.')


def office_extension(data):
    """Read only bounded package metadata, never extract or parse document bodies."""
    _bounded_directory(data)
    try:
        with zipfile.ZipFile(BytesIO(data)) as package:
            entries = package.infolist()
            if len(entries) > MAX_ENTRIES:
                raise FileInputError('Office package directory exceeds gateway limits.')
            names = [entry.filename for entry in entries]
            matches = [(extension, part, mime) for extension, (part, mime) in MAIN_PARTS.items() if part in names]
            if len(matches) != 1 or CONTENT_TYPES not in names or '_rels/.rels' not in names:
                raise FileInputError('File is not a supported Office document package.')
            extension, main_part, main_mime = matches[0]
            for name in (CONTENT_TYPES, '_rels/.rels', main_part):
                if names.count(name) != 1:
                    raise FileInputError('Office package has ambiguous core parts.')
            if any(entry.flag_bits & 1 or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                   or entry.filename.rsplit('/', 1)[-1].lower() == 'vbaproject.bin' for entry in entries):
                raise FileInputError('Encrypted, macro-enabled or unsupported-compression Office packages are not supported.')
            metadata = package.getinfo(CONTENT_TYPES)
            if metadata.file_size > MAX_CONTENT_TYPES_BYTES:
                raise FileInputError('Office content-type metadata exceeds gateway limits.')
            with package.open(metadata) as stream:
                content = stream.read(MAX_CONTENT_TYPES_BYTES + 1)
            if len(content) > MAX_CONTENT_TYPES_BYTES:
                raise FileInputError('Unsupported Office content-type metadata.')
            tree = ElementTree.fromstring(content, parser=ElementTree.XMLParser(target=_NoDTDTreeBuilder()))
            overrides = [part.get('ContentType') for part in tree
                         if part.tag == '{' + CONTENT_NAMESPACE + '}Override' and part.get('PartName') == '/' + main_part]
            if tree.tag != '{' + CONTENT_NAMESPACE + '}Types' or overrides != [main_mime]:
                raise FileInputError('Unsupported or inconsistent Office document content type.')
            return extension
    except FileInputError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, RuntimeError,
            NotImplementedError, EOFError, struct.error, zlib.error, ElementTree.ParseError):
        raise FileInputError('Invalid Office document package.') from None
