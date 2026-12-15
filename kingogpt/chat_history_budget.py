"""Fit an opted-in Chat request by shortening its older textual tool results."""

from kingogpt.limits import utf16_length


_PREVIEW_SIDE = 750
_OMITTED = '\n[Middle of older tool result omitted to fit the context window.]\n'


def _preview(encoded, budget):
    """Use UTF-16 units and discard a partial surrogate at either cut."""
    head, rest = divmod(budget - len(_OMITTED), 2)
    tail = head + rest
    return (encoded[:head * 2].decode('utf-16-le', errors='ignore') + _OMITTED
            + encoded[-tail * 2:].decode('utf-16-le', errors='ignore'))


def fit_tool_results(messages, render, prompt, limit):
    """Return a fitted rendering, preserving the newest tool batch and call links."""
    size = utf16_length(prompt)
    if size <= limit:
        return prompt

    # Keep everything from the most recent tool invocation onwards, including
    # all results from a parallel batch. Older media and typed parts stay whole.
    latest = next((index for index in range(len(messages) - 1, -1, -1)
                   if messages[index].get('tool_calls')), 0)
    shortened = list(messages)
    pending = False
    minimum = 2 * _PREVIEW_SIDE + len(_OMITTED)
    for index, message in enumerate(messages[:latest]):
        content = message.get('content')
        if message['role'] != 'tool' or not isinstance(content, str):
            continue
        encoded = content.encode('utf-16-le')
        original_units = len(encoded) // 2
        if original_units <= minimum:
            continue
        # Keep as much as fits in the last excerpt. Allow space for the
        # additional protocol text, then verify with the actual rendering.
        budget = max(minimum, original_units - (size - limit) - 512)
        preview = _preview(encoded, budget)
        shortened[index] = {**message, 'content': preview, '_compacted_result': True}
        size -= original_units - utf16_length(preview)
        pending = True
        if size <= limit:
            # Literal frames and the compacted-result marker change the overhead.
            fitted = render(shortened)
            size = utf16_length(fitted)
            if size <= limit:
                return fitted
            if budget > minimum:
                shortened[index]['content'] = _preview(encoded, max(minimum, budget - (size - limit) - 128))
                fitted = render(shortened)
                size = utf16_length(fitted)
                if size <= limit:
                    return fitted
            pending = False

    if pending:
        fitted = render(shortened)
        if utf16_length(fitted) <= limit:
            return fitted
    # Let the usual validator report the original request if the preserved
    # content still does not fit, or there was nothing eligible to shorten.
    return prompt
