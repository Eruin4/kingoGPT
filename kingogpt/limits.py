"""Limits observed on the KingoGPT web API, measured as JavaScript strings."""
from kingogpt.exceptions import ContextLengthError

QUERY_TEXT_LIMIT = 150_000
# The upstream reports no tokenizer counts. Usage and output budgets share this
# estimate. Keep it at four: Hermes' compressor estimates with the same ratio, and a
# different ratio makes its post-compression estimate disagree with reported usage,
# so it compacts again on every turn.
CHARACTERS_PER_TOKEN = 4


def utf16_length(text: str) -> int:
    return len(text.encode('utf-16-le')) // 2


def validate_query(prompt: str) -> None:
    length = utf16_length(prompt)
    if length > QUERY_TEXT_LIMIT:
        raise ContextLengthError(
            f'Maximum context length is {QUERY_TEXT_LIMIT} UTF-16 units; '
            f'the rendered request contains {length}. Reduce the conversation or tool catalog.'
        )
