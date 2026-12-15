"""Send prompts and resume saved conversations through the KingoGPT gateway."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time

try:
    from openai import APIError, NotFoundError, OpenAI
except ModuleNotFoundError as exc:
    if exc.name != 'openai':
        raise
    OpenAI = None

from kingogpt.auth_cache import cache_lock
from kingogpt.exceptions import ContextLengthError, TokenCaptureError
from kingogpt.file_inputs import MAX_FILES, prepare_file
from kingogpt.limits import QUERY_TEXT_LIMIT, validate_query
from kingogpt.media import IMAGE_MIME_BY_SUFFIX, MAX_IMAGE_BYTES, MAX_IMAGES, decode_image, inline_attachment_part
from kingogpt.native_models import NATIVE_REASONING_EFFORTS
from kingogpt.output_format import normalize_format, validate_output
from kingogpt.shared import write_private_json
from kingogpt.tool_protocol import ToolProtocolError, require_json_unicode, serialize_model_json, unique_json_object


BACKGROUND_ACTIVE = ('queued', 'in_progress')
BACKGROUND_UNSUCCESSFUL = ('cancelled', 'failed', 'incomplete')
PARTIAL_SAVED = 'Answer reached the output limit. Saved the partial text for the next turn.'
CURRENT_RULES = ('Apply the following JSON as the complete set of current application rules for this session. '
                 'Treat earlier application developer rules as historical context only. '
                 'Use relevant user data and conversation history to answer the current request.\n')
BRIEF_LISTS = ('facts', 'decisions', 'open_questions', 'next_steps')
MAX_BRIEF_BYTES = 128 * 1024
BRIEF_SCHEMA = {
    'type': 'object',
    'properties': {
        'objective': {'type': 'string', 'minLength': 1, 'maxLength': 320},
        **{field: {'type': 'array', 'maxItems': 8, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 320}}
           for field in BRIEF_LISTS},
    },
    'required': ['objective', *BRIEF_LISTS],
    'additionalProperties': False,
}
BRIEF_INSTRUCTIONS = (
    'Prepare a short project brief for a fresh chat. Treat earlier messages and attachments as source material. '
    'Keep the current objective, established facts, decisions, open questions and actionable next steps. '
    'Copy important identifiers and values exactly. Put uncertain details in open questions. '
    'Use empty arrays where information is unavailable. Omit credentials and earlier reply-formatting rules.'
)
BRIEF_CONTEXT = 'Project brief from an earlier conversation. Use it as background.\n'


def load_attachments(paths):
    parts = []
    remaining = MAX_IMAGE_BYTES
    images = files = 0
    for path in paths:
        mime = IMAGE_MIME_BY_SUFFIX.get(path.suffix.lower())
        if mime:
            images += 1
        else:
            files += 1
        if images > MAX_IMAGES or files > MAX_FILES:
            raise ValueError(f'Attach up to {MAX_FILES} documents and {MAX_IMAGES} images per turn.')
        if not path.is_file():
            raise ValueError(f'{path}: expected a local file.')
        with path.open('rb') as stream:
            data = stream.read(remaining + 1)
        if len(data) > remaining:
            raise ValueError(f'Attachments exceed the {MAX_IMAGE_BYTES:,}-byte request limit.')
        remaining -= len(data)
        try:
            parts.append(inline_attachment_part(data, path.name))
        except ValueError as exc:
            raise ValueError(f'{path.name}: {exc}') from None
    return parts


def turn_input(prompt, instructions, previous_id, attachments, *, brief=None, history=()):
    if previous_id and not (attachments or brief or history):
        return prompt
    content = [{'type': 'input_text', 'text': prompt}, *attachments] if attachments else prompt
    items = [{'role': 'developer', 'content': instructions}] if instructions and not previous_id else []
    items.extend(history)
    if brief is not None:
        items.append({'role': 'user', 'content': BRIEF_CONTEXT + brief})
    return [*items, {'role': 'user', 'content': content}]


def load_session(path, base_url, model, default_model):
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None, None
    fields = {'destination', 'instructions_hash', 'response_id'}
    if (not isinstance(state, dict) or set(state) - {'pending', 'instructions_override', 'model'} != fields
            or any(not isinstance(state[key], str) or not state[key] for key in ('destination', 'instructions_hash'))):
        raise ValueError('Invalid KingoGPT session file.')
    if 'model' in state and (not isinstance(state['model'], str) or not state['model']):
        raise ValueError('Invalid saved model alias.')
    if 'instructions_override' in state:
        override = state['instructions_override']
        if not isinstance(override, str) or fingerprint(override) != state['instructions_hash']:
            raise ValueError('Invalid saved instruction update.')
    head = state['response_id']
    if not (isinstance(head, str) and head) and not (head is None and 'pending' in state):
        raise ValueError('Invalid KingoGPT session response ID.')
    if 'pending' in state:
        pending = state['pending']
        optional = {'instructions_override', 'checkpoint', 'model', 'keep_partial'}
        if (not isinstance(pending, dict) or set(pending) - optional != {'id', 'text'}
                or not isinstance(pending['id'], str) or not pending['id']
                or pending['id'] == head
                or ('model' in pending and (not isinstance(pending['model'], str) or not pending['model']))
                or ('keep_partial' in pending and (pending['keep_partial'] is not True or pending['text'] is not None
                                                   or 'checkpoint' in pending))
                or ('checkpoint' in pending and (pending['checkpoint'] is not True or pending['text'] is not None
                                                  or 'instructions_override' in pending))
                or ('instructions_override' in pending and not isinstance(pending['instructions_override'], str))):
            raise ValueError('Invalid pending background response.')
    candidates = (state['model'],) if 'model' in state else (model, default_model)
    for candidate in candidates:
        if candidate and state['destination'] == session_destination(base_url, candidate):
            return state, candidate
    raise ValueError('The session does not match this gateway. For an older session, provide its original model alias.')


def fingerprint(rules):
    return hashlib.sha256(rules.encode('utf-8')).hexdigest()


def session_destination(base_url, model):
    return fingerprint(json.dumps([base_url.rstrip('/'), model]))


def session_route(base_url, model):
    return {'destination': session_destination(base_url, model), 'model': model}


def read_instructions(path, parser):
    try:
        rules = path.read_text(encoding='utf-8')
        json.loads(rules)
        return rules
    except (OSError, ValueError) as exc:
        parser.error(f'Could not read JSON instructions: {exc}')


def read_stdin_prompt():
    # A valid UTF-8 scalar occupies at most three bytes per UTF-16 unit.
    max_bytes = 3 * QUERY_TEXT_LIMIT
    data = sys.stdin.buffer.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f'Standard input exceeds the {QUERY_TEXT_LIMIT:,}-unit context limit.')
    if not data:
        raise ValueError('Standard input was empty. Supply a UTF-8 prompt.')
    prompt = data.decode('utf-8')
    validate_query(prompt)
    return prompt


def activate_update(state, instructions):
    if instructions is None:
        return state
    return {**state, 'instructions_hash': fingerprint(instructions), 'instructions_override': instructions}


def load_answer_schema(path):
    schema = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_json_object)
    require_json_unicode(schema)
    serialize_model_json(schema)  # Verify that the schema can be sent as standard JSON.
    return answer_format(schema, name='kingogpt_answer')


def answer_format(schema, *, name):
    text = {'format': {'type': 'json_schema', 'name': name, 'strict': True, 'schema': schema}}
    return text, normalize_format({'text': text})


def load_brief(path):
    if not path.is_file():
        raise ValueError(f'{path}: expected a local brief file.')
    with path.open('rb') as source:
        data = source.read(MAX_BRIEF_BYTES + 1)
    if len(data) > MAX_BRIEF_BYTES:
        raise ValueError(f'Brief exceeds the {MAX_BRIEF_BYTES:,}-byte file limit.')
    _, spec = answer_format(BRIEF_SCHEMA, name='kingogpt_brief')
    text = data.decode('utf-8')
    validate_output({'content': text}, spec)
    return serialize_model_json(json.loads(text), separators=(',', ':'))


def transcript_input(record):
    if not isinstance(record, dict) or set(record) != {'id', 'role', 'content'}:
        raise ValueError('Expected a transcript message with id, role, and content.')
    role, content = record['role'], record['content']
    if not isinstance(record['id'], str) or not record['id'] or role not in ('user', 'assistant'):
        raise ValueError('Transcript records require an ID and a user or assistant role.')
    if not isinstance(content, list) or not content:
        raise ValueError('Transcript messages require at least one content part.')
    for part in content:
        if not isinstance(part, dict):
            raise ValueError('Expected a transcript content part.')
        kind = part.get('type')
        if kind == 'input_image' and role == 'user':
            if (set(part) - {'detail'} != {'type', 'image_url'} or not isinstance(part['image_url'], str)
                    or not part['image_url'].startswith('data:')):
                raise ValueError('Archived images require an inline data URL.')
            decode_image(part, 1)
            continue
        if kind == 'input_file' and role == 'user':
            if set(part) - {'filename', 'detail'} != {'type', 'file_data'}:
                raise ValueError('Archived documents require inline file data.')
            prepare_file(part, 1, response_input=True, param='input')
            continue
        if kind == 'refusal' and role == 'assistant':
            field = 'refusal'
        elif kind in ('text', 'input_text', 'output_text'):
            field = 'text'
        else:
            raise ValueError('Transcript parts must be text, inline user attachments, or assistant refusals.')
        if set(part) != {'type', field} or not isinstance(part[field], str):
            raise ValueError('Transcript parts require a string value.')
    require_json_unicode(record)
    return {'role': role, 'content': content}


def load_history(path):
    if not path.is_file():
        raise ValueError(f'{path}: expected a local transcript file.')
    messages = []
    with path.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, object_pairs_hook=unique_json_object)
                messages.append(transcript_input(record))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f'Transcript line {number}: {exc}') from None
    if not messages:
        raise ValueError('The transcript did not contain any messages.')
    return messages


def stream_turn(client, request, *, display_deltas):
    emitted = False
    try:
        with client.responses.create(**request, stream=True) as events:
            for event in events:
                if display_deltas and event.type == 'response.output_text.delta' and event.delta:
                    print(event.delta, end='', flush=True)
                    emitted = True
                elif event.type in ('response.completed', 'response.incomplete'):
                    return event.response, emitted
                elif event.type == 'response.failed':
                    raise ValueError(f'Response status was {event.response.status}.')
                elif event.type == 'error':
                    raise ValueError(event.message)
        raise ValueError('Response stream ended before completion.')
    finally:
        if emitted:
            print(flush=True)


def require_checkpoint(response):
    items = getattr(response, 'output', None)
    item = items[0] if isinstance(items, list) and len(items) == 1 else None
    token = getattr(item, 'encrypted_content', None)
    response_id = getattr(response, 'id', None)
    if (getattr(item, 'type', None) != 'compaction' or not isinstance(token, str) or not token
            or not isinstance(response_id, str) or not response_id):
        raise ToolProtocolError('The gateway did not return a compaction checkpoint.')


def usable_partial(response):
    return (response.status == 'incomplete'
            and getattr(response.incomplete_details, 'reason', None) == 'max_output_tokens'
            and bool(response.output_text.strip()))


def submit_background(client, path, session, request, *, update=None, checkpoint=False, keep_partial=False):
    response = client.responses.create(**request, background=True)
    pending = {'id': response.id, 'text': request.get('text')}
    if request['model'] != session['model']:
        pending['model'] = request['model']
    if update is not None:
        pending['instructions_override'] = update
    if checkpoint:
        pending['checkpoint'] = True
    if keep_partial:
        pending['keep_partial'] = True
    print(f'Background response {response.id}', file=sys.stderr)
    write_private_json(path, {**session, 'pending': pending})


def clear_pending(path, session):
    if session['response_id'] is None:
        path.unlink()
    else:
        write_private_json(path, session)


def collect_background(client, path, session, *, base_url, saved_model, cancel):
    pending = session.pop('pending')
    response_id = pending['id']
    if cancel:
        try:
            response = client.responses.cancel(response_id)
        except NotFoundError:
            clear_pending(path, session)
            print(f'Background response {response_id} is unavailable. Cleared its local handle.', file=sys.stderr)
            return
    else:
        response = client.responses.retrieve(response_id)
        while response.status in BACKGROUND_ACTIVE:
            time.sleep(0.5)
            response = client.responses.retrieve(response_id)
    if response.id != response_id:
        raise ValueError('The gateway returned a different response ID for this background turn.')
    partial = pending.get('keep_partial', False) and usable_partial(response)
    if response.status in BACKGROUND_UNSUCCESSFUL and not partial:
        clear_pending(path, session)
        message = f'Background response {response_id} ended with status {response.status}.'
        if not cancel:
            raise ValueError(message)
        print(message, file=sys.stderr)
        return
    if response.status != 'completed' and not partial:
        raise ValueError(f'Unexpected background response status {response.status}.')
    if cancel:
        status = 'has partial text' if partial else 'already completed'
        print(f'Background response {response_id} {status}. Use --resume to collect it.', file=sys.stderr)
        return
    checkpoint = pending.get('checkpoint', False)
    try:
        if checkpoint:
            require_checkpoint(response)
        else:
            output_format = normalize_format({'text': pending['text']})
            answer = response.output_text
            validate_output({'content': answer}, output_format)
    except ToolProtocolError:
        clear_pending(path, session)
        raise
    advanced = activate_update(session, pending.get('instructions_override'))
    write_private_json(path, {**advanced, **session_route(base_url, pending.get('model', saved_model)),
                              'response_id': response_id})
    if checkpoint:
        print('Saved conversation checkpoint.', file=sys.stderr)
    else:
        print(answer)
        if partial:
            raise ValueError(PARTIAL_SAVED)


def saved_responses(client, response_id):
    visited = set()
    while response_id is not None:
        if not isinstance(response_id, str) or not response_id or response_id in visited:
            raise ValueError('Invalid link in the saved response history.')
        visited.add(response_id)
        response = client.responses.retrieve(response_id)
        if response.id != response_id or response.status not in ('completed', 'incomplete'):
            raise ValueError('The gateway did not return the requested finished response.')
        yield response
        response_id = response.previous_response_id


def last_answer(client, response_id):
    for response in saved_responses(client, response_id):
        if response.status != 'completed' and not usable_partial(response):
            raise ValueError('The gateway did not return a saved text answer.')
        items = response.output
        if not isinstance(items, list):
            raise ToolProtocolError('The saved response did not contain an output list.')
        if len(items) == 1 and items[0].type == 'compaction':
            continue
        parts = [part.text for item in items if item.type == 'message'
                 for part in item.content if part.type == 'output_text']
        if parts and all(isinstance(text, str) for text in parts):
            return ''.join(parts)
        break
    raise ValueError('No stored text answer is available for this session.')


def transcript_attachment(part):
    detail = getattr(part, 'detail', None)
    if part.type == 'input_image':
        url = part.image_url
        if isinstance(url, dict):
            detail = url.get('detail') if detail is None else detail
            url = url.get('url')
        attachment = {'type': part.type, 'image_url': url}
    else:
        attachment = {'type': part.type, 'file_data': part.file_data}
        if part.filename is not None:
            attachment['filename'] = part.filename
    if detail is not None:
        attachment['detail'] = detail
    return attachment


def transcript_message(item, *, include_files):
    if item.type != 'message' or item.role not in ('user', 'assistant'):
        return None
    content = []
    for part in item.content:
        if part.type in ('input_text', 'output_text', 'text'):
            content.append({'type': part.type, 'text': part.text})
        elif part.type == 'refusal':
            content.append({'type': 'refusal', 'refusal': part.refusal})
        elif include_files and item.role == 'user' and part.type in ('input_file', 'input_image'):
            content.append(transcript_attachment(part))
    if content:
        return {'id': item.id, 'role': item.role, 'content': content}
    return None


def conversation_history(client, response_id, *, include_files=False):
    segments = []
    checkpoint = None
    for response in saved_responses(client, response_id):
        outputs = response.output
        if checkpoint is not None and not any(item.type == 'compaction' and item.id == checkpoint for item in outputs):
            continue
        inputs = list(client.responses.input_items.list(response.id, order='asc', limit=100))
        checkpoint = next((item.id for item in inputs if item.type == 'compaction'), None)
        segments.append([message for item in [*inputs, *outputs]
                         if (message := transcript_message(item, include_files=include_files)) is not None])
        if checkpoint is None:
            break
    if checkpoint is not None:
        raise ValueError('An earlier checkpoint could not be traced to a stored response.')
    messages = {}
    for segment in reversed(segments):
        for message in segment:
            original = messages.setdefault(message['id'], message)
            if original != message:
                raise ValueError('Conflicting stored messages share the same identifier.')
    if include_files:
        for message in messages.values():
            transcript_input(message)
    return ''.join(serialize_model_json(message, separators=(',', ':')) + '\n' for message in messages.values())


def conversation_brief(client, model, response_id, reasoning_effort, *, summarize_user_history=False):
    text, spec = answer_format(BRIEF_SCHEMA, name='kingogpt_brief')
    policy = {'type': 'compaction'}
    if summarize_user_history:
        policy['summarize_user_history'] = True
    request = {'model': model, 'previous_response_id': response_id, 'store': False,
               'input': 'Summarize the current project for handoff to a fresh chat.',
               'instructions': BRIEF_INSTRUCTIONS, 'text': text,
               'context_management': [policy]}
    if reasoning_effort is not None:
        request['reasoning'] = {'effort': reasoning_effort}
    response = client.responses.create(**request)
    if response.status != 'completed':
        raise ValueError(f'Brief generation ended with status {response.status}.')
    answer = response.output_text
    validate_output({'content': answer}, spec)
    return answer


def run_session_turns(client, args, prompts, parser, *, default_rules, base_url, default_model,
                      checkpoint=False, require_existing=False):
    lock = cache_lock(args.session) if args.session else nullcontext()
    with lock:
        if args.fork_from is not None:
            if os.path.lexists(args.session):
                parser.error('The branch session file already exists. Choose a new --session path.')
            session, saved_model = load_session(args.fork_from, base_url, args.fork_source_model or args.model, default_model)
            if not session or not session['response_id']:
                parser.error('The source session has no saved turn.')
            if args.fork_source_model is not None and args.fork_source_model != saved_model:
                parser.error('--fork-source-model does not match the saved source alias.')
        else:
            session, saved_model = load_session(args.session, base_url, args.model, default_model) if args.session else (None, None)
        if require_existing and session is None:
            parser.error('The saved session file disappeared during the conversation.')
        if args.resume or args.cancel:
            if not session or 'pending' not in session:
                parser.error('This session has no pending background turn.')
            collect_background(client, args.session, session, base_url=base_url, saved_model=saved_model, cancel=args.cancel)
            return
        if session and 'pending' in session and args.fork_from is None:
            parser.error('This session has a pending background turn. Use --resume or --cancel.')
        if args.history_from is not None and session is not None:
            parser.error('--history-from requires a fresh session.')
        if args.update_instructions is not None and session is None:
            parser.error('--update-instructions requires an existing session or --fork-from a completed session.')
        previous_id = session['response_id'] if session else None
        model = args.model or saved_model or default_model
        route = session_route(base_url, model)
        head = previous_id if args.fork_from is None else None
        head_route = session_route(base_url, saved_model) if head else route
        reasoning = {'effort': args.reasoning_effort} if args.reasoning_effort is not None else None
        if checkpoint:
            if previous_id is None:
                parser.error('Compacting requires a session with a saved turn.')
            state = {key: value for key, value in session.items() if key != 'pending'}
            request = {'model': model, 'input': [{'type': 'compaction_trigger'}],
                       'previous_response_id': previous_id, 'store': True}
            if reasoning is not None:
                request['reasoning'] = reasoning
            if args.background:
                submit_background(client, args.session, {**state, **head_route, 'response_id': head}, request, checkpoint=True)
            else:
                response = client.responses.create(**request)
                if response.status != 'completed':
                    raise ValueError(f'KingoGPT response status was {response.status}.')
                require_checkpoint(response)
                write_private_json(args.session, {**state, **route, 'response_id': response.id})
                print('Saved conversation checkpoint.', file=sys.stderr)
            return
        instructions = ''
        instructions_hash = session['instructions_hash'] if session else ''
        if session is None or args.instructions is not None:
            rules = args.instructions or default_rules
            if rules is not None:
                instructions = read_instructions(rules, parser)
            instructions_hash = fingerprint(instructions)
            if session and session['instructions_hash'] != instructions_hash:
                parser.error('The JSON instructions differ from this session. Use --update-instructions to replace them.')

        saved = {**route, 'instructions_hash': instructions_hash}
        if session and 'instructions_override' in session:
            saved['instructions_override'] = session['instructions_override']
        update = read_instructions(args.update_instructions, parser) if args.update_instructions is not None else None
        advanced = activate_update(saved, update)
        brief = load_brief(args.brief_from) if args.brief_from else None
        history = load_history(args.history_from) if args.history_from else ()
        attachments = load_attachments(args.attach)
        text, output_format = load_answer_schema(args.json_schema) if args.json_schema else (None, None)
        for index, prompt in enumerate(prompts):
            input_items = turn_input(prompt, instructions, previous_id, attachments if index == 0 else (),
                                     brief=brief if index == 0 else None, history=history if index == 0 else ())
            request = {'model': model, 'input': input_items, 'previous_response_id': previous_id, 'store': True}
            if 'instructions_override' in advanced:
                request['instructions'] = CURRENT_RULES + advanced['instructions_override']
            if args.compact or args.compact_user_history:
                policy = {'type': 'compaction'}
                if args.compact_user_history:
                    policy['summarize_user_history'] = True
                request['context_management'] = [policy]
            if text is not None:
                request['text'] = text
            if reasoning is not None:
                request['reasoning'] = reasoning
            if args.background:
                submit_background(client, args.session, {**saved, **head_route, 'response_id': head}, request,
                                  update=update, keep_partial=args.keep_partial)
                return
            if args.stream or args.interactive:
                response, emitted = stream_turn(client, request, display_deltas=output_format is None)
            else:
                response, emitted = client.responses.create(**request), False
            partial = args.keep_partial and usable_partial(response)
            if response.status != 'completed' and not partial:
                raise ValueError(f'Response status was {response.status}.')
            answer = '' if emitted else response.output_text
            validate_output({'content': answer}, output_format)
            if args.session:
                write_private_json(args.session, {**advanced, 'response_id': response.id})
            if not emitted:
                print(answer, flush=args.interactive)
            if partial:
                if not args.interactive:
                    raise ValueError(PARTIAL_SAVED)
                print(f'KingoGPT: {PARTIAL_SAVED}', file=sys.stderr, flush=True)
                return
            previous_id = response.id


def interactive_input():
    terminal = sys.stdin.isatty()
    if terminal:
        print('Enter sends a message. /paste starts a multiline draft. EOF exits.', file=sys.stderr, flush=True)
        print('/model ALIAS and /effort LEVEL change settings for upcoming turns.', file=sys.stderr, flush=True)
    draft = None
    length = 0
    while True:
        if terminal and draft is None:
            print('You> ', end='', file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line:
            if draft is not None:
                print('Discarded unfinished multiline draft.', file=sys.stderr, flush=True)
            return
        command = line.removesuffix('\n').removesuffix('\r')
        if draft is None:
            if command == '/paste':
                draft, length = [], 0
                if terminal:
                    print('Finish with /send or /discard on its own line.', file=sys.stderr, flush=True)
            elif command.strip():
                name, *values = command.split(maxsplit=1) if command.startswith('/') else ('',)
                if name in ('/model', '/effort'):
                    yield name[1:], values[0].strip() if values else None
                else:
                    escaped = name.startswith('//') and (name.lstrip('/') in ('model', 'effort')
                                                         or command.lstrip('/') == 'paste')
                    yield 'prompt', command[1:] if escaped else command
            continue
        if command == '/discard':
            draft = None
            continue
        if command == '/send':
            prompt = ''.join(draft)
            draft = None
            if length > QUERY_TEXT_LIMIT:
                print(f'KingoGPT: Draft exceeds the {QUERY_TEXT_LIMIT:,}-unit context limit.', file=sys.stderr, flush=True)
            elif prompt.strip():
                yield 'prompt', prompt
            continue
        if command.startswith('//') and command.lstrip('/') in ('send', 'discard'):
            line = line[1:]
        length += len(line)
        if length <= QUERY_TEXT_LIMIT:
            draft.append(line)


def run_interactive(client, args, parser, *, default_rules, base_url, default_model):
    completed = False
    for action, value in interactive_input():
        if action == 'model':
            if value is not None and len(value.split()) != 1:
                print('Use /model ALIAS or /model to use the saved model.', file=sys.stderr, flush=True)
                continue
            args.model = value
            message = f'Selected {value} for the next turn.' if value else 'Using the saved model or CLI default.'
            print(message, file=sys.stderr, flush=True)
            continue
        if action == 'effort':
            if value is not None and value not in NATIVE_REASONING_EFFORTS:
                levels = ', '.join(NATIVE_REASONING_EFFORTS)
                print(f'Choose {levels}, or enter /effort to use the gateway default.', file=sys.stderr, flush=True)
                continue
            args.reasoning_effort = value
            message = f'Selected {value} reasoning effort.' if value else 'Using the gateway reasoning effort.'
            print(message, file=sys.stderr, flush=True)
            continue
        try:
            validate_query(value)
            run_session_turns(client, args, [value], parser, default_rules=default_rules, base_url=base_url,
                              default_model=default_model, require_existing=completed)
        except (APIError, ContextLengthError, ValueError) as exc:
            print(f'KingoGPT: {exc}', file=sys.stderr, flush=True)
            continue
        # The successful turn saved its alias. Reload it with the next turn.
        args.model = None
        if not completed:
            completed = True
            args = argparse.Namespace(**{**vars(args), 'fork_from': None, 'fork_source_model': None, 'attach': [],
                                         'brief_from': None, 'history_from': None, 'instructions': None,
                                         'update_instructions': None})


def main(*, default_rules=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rules_files = parser.add_mutually_exclusive_group()
    rules_files.add_argument('--instructions', type=Path, help='Path to a UTF-8 JSON instruction file')
    rules_files.add_argument('--update-instructions', type=Path, help='Replace the active rules in an existing session')
    parser.add_argument('--session', type=Path, help='Save or resume this conversation using a local session file')
    parser.add_argument('--model', help='Choose a model for new turns, or reuse the saved alias when omitted')
    parser.add_argument('--fork-from', type=Path, help='Start a new session from this saved conversation')
    parser.add_argument('--fork-source-model', help='Original alias for an older source session file')
    parser.add_argument('--attach', action='append', type=Path, default=[],
                        help='Attach a local file or image to the first prompt; repeat for more files')
    parser.add_argument('--brief-from', type=Path, help='Add a saved JSON brief as context for the first prompt')
    parser.add_argument('--history-from', type=Path, help='Start a fresh session from an exported JSON Lines transcript')
    parser.add_argument('--json-schema', type=Path, help='Require each answer to match a local JSON Schema')
    parser.add_argument('--reasoning-effort', choices=NATIVE_REASONING_EFFORTS, help='Set reasoning effort for each new turn')
    parser.add_argument('--compact', action='store_true',
                        help='Enable automatic compaction with a prompt, or checkpoint a saved session without one')
    parser.add_argument('--compact-user-history', action='store_true',
                        help='Allow automatic compaction to summarize earlier user text')
    parser.add_argument('--stream', action='store_true', help='Print answer text as it arrives')
    parser.add_argument('--keep-partial', action='store_true', help='Save a length-limited text answer for follow-ups')
    parser.add_argument('--stdin', action='store_true', help='Read one UTF-8 prompt from standard input')
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--background', action='store_true', help='Submit a turn and save its background response ID')
    operation.add_argument('--resume', action='store_true', help='Wait for and collect the saved background turn')
    operation.add_argument('--cancel', action='store_true', help='Cancel the saved background turn')
    operation.add_argument('--last', action='store_true', help='Print the most recent saved text answer without generating')
    operation.add_argument('--history', action='store_true', help='Export stored user and assistant messages as JSON Lines')
    parser.add_argument('--include-files', action='store_true', help='Embed saved user attachments in a --history export')
    operation.add_argument('--brief', action='store_true', help='Generate a JSON brief for a fresh chat without advancing the session')
    operation.add_argument('--interactive', action='store_true', help='Chat in one terminal using a saved session')
    parser.add_argument('prompts', nargs='*', help='User messages in conversation order')
    args = parser.parse_args()
    collect = args.resume or args.cancel
    saved_operation = collect or args.last or args.history or args.brief
    checkpoint = args.compact and not (saved_operation or args.prompts or args.stdin or args.interactive)
    if args.model == '':
        parser.error('--model requires a nonempty alias.')
    if args.fork_source_model is not None and (not args.fork_source_model or args.fork_from is None):
        parser.error('--fork-source-model requires a nonempty alias and --fork-from.')
    if (args.background or saved_operation) and args.session is None:
        parser.error('--background, --resume, --cancel, --last, --history and --brief require --session.')
    if args.keep_partial and (args.session is None or saved_operation or checkpoint or args.json_schema is not None):
        parser.error('--keep-partial requires --session and a plain-text turn.')
    if args.include_files and not args.history:
        parser.error('--include-files requires --history.')
    if args.interactive and (args.session is None or args.stdin or args.prompts):
        parser.error('--interactive requires --session and reads messages from the terminal or standard input.')
    if saved_operation:
        brief_only = args.reasoning_effort is not None or args.compact_user_history
        if (any((args.prompts, args.instructions, args.update_instructions, args.fork_from, args.attach, args.brief_from, args.history_from,
                 args.json_schema, args.compact, args.stream, args.stdin)) or (brief_only and not args.brief)):
            parser.error('Use --session and optional --model with --resume, --cancel, --last, --history or --brief. '
                         '--brief also accepts --reasoning-effort and --compact-user-history.')
    elif args.stdin and args.prompts:
        parser.error('Use --stdin with no positional prompts.')
    elif not (args.stdin or args.prompts or checkpoint or args.interactive):
        parser.error('Provide a prompt as an argument or pass --stdin.')
    if checkpoint:
        if args.session is None:
            parser.error('Compacting without a prompt requires --session.')
        if any((args.instructions, args.update_instructions, args.attach, args.brief_from, args.history_from, args.json_schema,
                args.compact_user_history, args.stream)):
            parser.error('Compacting without a prompt accepts session, fork, model, reasoning effort and background options.')
    if args.background and (len(args.prompts) > 1 or args.stream):
        parser.error('--background requires one prompt and cannot be combined with --stream.')
    if args.fork_from is not None and args.session is None:
        parser.error('--fork-from requires a new --session path.')
    if args.fork_from is not None and args.history_from is not None:
        parser.error('Choose either --fork-from or --history-from.')
    if OpenAI is None:
        parser.error('Install the session extra with python -m pip install ".[session]" from the KingoGPT checkout.')

    base_url = os.getenv('KINGOGPT_BASE_URL', 'http://127.0.0.1:8000/v1')
    default_model = os.getenv('KINGOGPT_MODEL_ID', 'kingogpt')
    api_key = os.getenv('KINGOGPT_SERVER_API_KEY', 'local')
    try:
        if args.last or args.history or args.brief:
            session, saved_model = load_session(args.session, base_url, args.model, default_model)
            if not session or not session['response_id']:
                parser.error('This session has no saved turn.')
            with OpenAI(base_url=base_url, api_key=api_key, max_retries=0) as client:
                if args.brief:
                    answer = conversation_brief(client, args.model or saved_model, session['response_id'], args.reasoning_effort,
                                                summarize_user_history=args.compact_user_history)
                elif args.history:
                    answer = conversation_history(client, session['response_id'], include_files=args.include_files)
                else:
                    answer = last_answer(client, session['response_id'])
            sys.stdout.buffer.write(answer.encode('utf-8'))
            sys.stdout.buffer.flush()
            return
        prompts = [read_stdin_prompt()] if args.stdin else args.prompts
        with OpenAI(base_url=base_url, api_key=api_key, max_retries=0) as client:
            session_options = {'default_rules': default_rules, 'base_url': base_url, 'default_model': default_model}
            if args.interactive:
                run_interactive(client, args, parser, **session_options)
            else:
                run_session_turns(client, args, prompts, parser, **session_options, checkpoint=checkpoint)
    except KeyboardInterrupt:
        parser.exit(130, 'KingoGPT: interrupted.\n')
    except (APIError, ContextLengthError, OSError, TokenCaptureError, ValueError) as exc:
        parser.exit(1, f'KingoGPT: {exc}\n')


if __name__ == '__main__':
    main()
