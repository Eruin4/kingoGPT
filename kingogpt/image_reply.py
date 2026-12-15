"""A final-answer boundary for native image-analysis replies, never an executor."""
from dataclasses import dataclass, field
import re
import uuid

from kingogpt.tool_protocol import ToolProtocolError


_NATIVE_CODE = re.compile(r'\s*```python[ \t]*\r?\n[\s\S]*?\r?\n```[ \t]*(?:\r?\n|$)')

STATIC_INSTRUCTION = (
    ' API TRANSPORT: The final API TRANSPORT FRAME block at the end of the query specifies the literal delimiter tags for this request. '
    'Put the complete original answer or operation JSON inside exactly one pair of those tags. '
    'ANSWER in that block is a placeholder for the actual caller-visible response, not part of the answer. '
    'Do not JSON-quote or otherwise re-encode the answer. '
    'The first answer character must immediately follow the opening tag and the closing tag must immediately follow the last answer character. '
    'Add no indentation or newlines at either boundary. Preserve literal leading/trailing whitespace inside the tags. '
    'Do not include the delimiter tags as part of the answer itself. '
    'Use the native built-in tool only to inspect supplied images, never to execute caller application functions. '
    'Do not print code or analysis; emit only the final framed answer.'
)


@dataclass(frozen=True)
class ImageReplyFrame:
    key: str = field(default_factory=lambda: 'final_' + uuid.uuid4().hex)

    @property
    def opening(self):
        return '<' + self.key + '>'

    @property
    def closing(self):
        return '</' + self.key + '>'

    def instruction(self):
        return STATIC_INSTRUCTION

    def request_suffix(self):
        return ('\n\nAPI TRANSPORT FRAME (per-request answer boundary; not caller content):\n'
                + self.opening + 'ANSWER' + self.closing + '\nEND API TRANSPORT FRAME')

    def append_context(self, prompt, context):
        """Keep repair feedback before the exact transport block we supplied."""
        suffix = self.request_suffix()
        if not prompt.endswith(suffix):
            raise ToolProtocolError('Missing the prepared media transport block.')
        return prompt[:-len(suffix)] + context + suffix

    def unwrap(self, raw):
        # Native code-interpreter calls are rendered as leading Python fences.
        # Consume only that prelude. Never find arbitrary JSON or edit payload
        # text: caller code fences and tags inside the final frame are data.
        position = 0
        for _ in range(128):
            match = _NATIVE_CODE.match(raw, position)
            if match is None:
                break
            position = match.end()
        else:
            raise ToolProtocolError('Too many native image-analysis code blocks.')
        framed = raw[position:].strip()
        if (not framed.startswith(self.opening) or not framed.endswith(self.closing)
                or framed.count(self.opening) != 1 or framed.count(self.closing) != 1):
            raise ToolProtocolError('Expected exactly one complete image final-answer frame without surrounding prose.')
        return framed[len(self.opening):-len(self.closing)]
