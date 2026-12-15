"""Durable caller-scoped conversation items; no inference or application executor."""
from __future__ import annotations

import copy
import json
import time
import uuid

MAX_CONVERSATION_ITEMS = 10_000
MAX_CONVERSATION_BYTES = 64_000_000
MAX_ITEM_BYTES = 32_000_000


class ConversationError(ValueError):
    def __init__(self, message, *, param='conversation', status=400, code='invalid_request_error'):
        super().__init__(message)
        self.param, self.status, self.code = param, status, code


class ConversationNotFound(ConversationError):
    def __init__(self):
        super().__init__('Conversation was not found.',status=404,code='conversation_not_found')


class ConversationConflict(ConversationError):
    def __init__(self):
        super().__init__('Conversation changed during this operation; retry from its current state.',status=409,code='conversation_conflict')


def _json(value):
    try:
        encoded = json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        encoded.encode('utf-8')
        return encoded
    except (TypeError,ValueError,UnicodeError):
        raise ConversationError('Conversation data must contain valid JSON and Unicode.',param='items') from None


def validate_metadata(value):
    if not isinstance(value,dict) or len(value)>16:
        raise ConversationError('Metadata must be an object with at most 16 entries.',param='metadata')
    if any(not isinstance(k,str) or len(k)>64 or not isinstance(v,str) or len(v)>512 for k,v in value.items()):
        raise ConversationError('Metadata keys and values must be strings within their length limits.',param='metadata')
    _json(value)


def _is_reference(item):
    return isinstance(item,dict) and (item.get('type')=='item_reference' or (
        'id' in item and set(item)<={'id','type'} and item.get('type') is None))


class ConversationStore:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def _read(db, owner, identity):
        row = db.execute('SELECT created_at,metadata,revision FROM conversations WHERE id=? AND owner=?',(identity,owner)).fetchone()
        if row is None:
            raise ConversationNotFound()
        return {'id':identity,'object':'conversation','created_at':row[0],'metadata':json.loads(row[1])},row[2]

    @classmethod
    def _revision(cls, db, owner, identity, expected):
        conversation,revision = cls._read(db,owner,identity)
        if revision != expected:
            raise ConversationConflict()
        return conversation

    @staticmethod
    def _items(db, owner, identity):
        return [json.loads(row[0]) for row in db.execute('''SELECT i.payload FROM conversation_links l
            JOIN conversation_items i ON i.owner=l.owner AND i.id=l.item_id
            WHERE l.conversation_id=? AND l.owner=? ORDER BY l.position''',(identity,owner))]

    @staticmethod
    def _append(db, owner, identity, items):
        if not items:
            return
        rows = db.execute('''SELECT l.item_id,length(CAST(i.payload AS BLOB)),l.position FROM conversation_links l
            JOIN conversation_items i ON i.owner=l.owner AND i.id=l.item_id
            WHERE l.conversation_id=? AND l.owner=?''',(identity,owner)).fetchall()
        seen = {row[0] for row in rows}
        position = max((row[2] for row in rows),default=-1)+1
        encoded = []
        size = sum(row[1] for row in rows)
        for source in items:
            item = copy.deepcopy(source)
            if item.get('status') is None:
                item['status'] = 'completed'
            if item['status'] not in ('in_progress','completed','incomplete'):
                raise ConversationError('Invalid conversation item status.',param='items')
            if item.get('type')=='message':
                for part in item.get('content',[]):
                    if isinstance(part,dict) and part.get('type')=='input_image':part.setdefault('detail','auto')
                    if isinstance(part,dict) and part.get('type')=='output_text':part.setdefault('annotations',[])
            identifier = item.get('id')
            if not isinstance(identifier,str) or not identifier:
                raise ConversationError('Conversation items require non-empty IDs.',param='items')
            if identifier in seen:
                raise ConversationError('An item ID cannot occur twice in a conversation.',param='items')
            seen.add(identifier)
            payload = _json(item)
            item_bytes = len(payload.encode('utf-8'))
            size += item_bytes
            if item_bytes>MAX_ITEM_BYTES or size>MAX_CONVERSATION_BYTES or len(seen)>MAX_CONVERSATION_ITEMS:
                raise ConversationError('Conversation exceeds its item or storage size limit.',param='items',status=413,code='conversation_too_large')
            existing = db.execute('SELECT payload FROM conversation_items WHERE owner=? AND id=?',(owner,identifier)).fetchone()
            if existing and json.loads(existing[0]) != item:
                raise ConversationError('An existing item ID cannot be replaced with different content.',param='items')
            encoded.append((identifier,payload,position));position += 1
        # Validate the entire batch before any item/membership mutation.
        for identifier,payload,position in encoded:
            db.execute('INSERT OR IGNORE INTO conversation_items(owner,id,payload) VALUES(?,?,?)',(owner,identifier,payload))
            db.execute('INSERT INTO conversation_links(conversation_id,owner,item_id,position) VALUES(?,?,?,?)',(identity,owner,identifier,position))
        db.execute('UPDATE conversations SET revision=revision+1 WHERE id=? AND owner=?',(identity,owner))

    def create(self, owner, metadata, items):
        validate_metadata(metadata)
        identity = 'conv_'+uuid.uuid4().hex
        def create(db):
            db.execute('INSERT INTO conversations(id,owner,created_at,metadata,revision) VALUES(?,?,?,?,0)',(identity,owner,int(time.time()),_json(metadata)))
            self._append(db,owner,identity,items)
            return self._read(db,owner,identity)[0]
        return self.store._run(create)

    def snapshot(self, owner, identity, *, include_checkpoint=False):
        def read(db):
            conversation,revision = self._read(db,owner,identity)
            snapshot = {'conversation':conversation,'revision':revision,'items':self._items(db,owner,identity)}
            if include_checkpoint:
                row = db.execute('SELECT input_count,item FROM conversation_checkpoints WHERE conversation_id=?',
                                 (identity,)).fetchone()
                if row and 0 <= row[0] <= len(snapshot['items']):
                    snapshot['checkpoint'] = (row[0], json.loads(row[1]))
            return snapshot
        return self.store._run(read)

    def get(self, owner, identity):
        return self.store._run(lambda db:self._read(db,owner,identity)[0])

    def update(self, owner, identity, metadata):
        if metadata is not None:
            validate_metadata(metadata)
        def update(db):
            conversation,_ = self._read(db,owner,identity)
            merged = {} if metadata is None else {**conversation['metadata'],**metadata}
            merged = {key:value for key,value in merged.items() if value!=''}
            validate_metadata(merged)
            db.execute('UPDATE conversations SET metadata=? WHERE id=? AND owner=?',(_json(merged),identity,owner))
            return self._read(db,owner,identity)[0]
        return self.store._run(update)

    def delete(self, owner, identity):
        def delete(db):
            self._read(db,owner,identity)
            # The API explicitly retains items when their conversation is deleted.
            # Membership cascades; owner-scoped items remain referenceable.
            db.execute('DELETE FROM conversations WHERE id=? AND owner=?',(identity,owner))
            return {'id':identity,'object':'conversation.deleted','deleted':True}
        return self.store._run(delete)

    def append(self, owner, identity, revision, items):
        def append(db):
            self._revision(db,owner,identity,revision)
            self._append(db,owner,identity,items)
            return copy.deepcopy(items)
        return self.store._run(append)

    def get_item(self, owner, identity, item_id):
        def read(db):
            self._read(db,owner,identity)
            row = db.execute('''SELECT i.payload FROM conversation_links l JOIN conversation_items i
                ON i.owner=l.owner AND i.id=l.item_id WHERE l.conversation_id=? AND l.owner=? AND l.item_id=?''',(identity,owner,item_id)).fetchone()
            if row is None:
                raise ConversationError('Conversation item was not found.',param='item_id',status=404,code='item_not_found')
            return json.loads(row[0])
        return self.store._run(read)

    def delete_item(self, owner, identity, item_id):
        def delete(db):
            conversation,_ = self._read(db,owner,identity)
            count = db.execute('DELETE FROM conversation_links WHERE conversation_id=? AND owner=? AND item_id=?',(identity,owner,item_id)).rowcount
            if not count:
                raise ConversationError('Conversation item was not found.',param='item_id',status=404,code='item_not_found')
            if not db.execute('SELECT 1 FROM conversation_links WHERE owner=? AND item_id=? LIMIT 1',(owner,item_id)).fetchone():
                db.execute('DELETE FROM conversation_items WHERE owner=? AND id=?',(owner,item_id))
            db.execute('DELETE FROM conversation_checkpoints WHERE conversation_id=?', (identity,))
            db.execute('UPDATE conversations SET revision=revision+1 WHERE id=? AND owner=?',(identity,owner))
            return conversation
        return self.store._run(delete)

    def resolve(self, owner, items):
        if not isinstance(items,list) or not any(_is_reference(item) for item in items):
            return items
        def resolve(db):
            result = []
            for index,item in enumerate(items):
                if not _is_reference(item):
                    result.append(item);continue
                if set(item)-{'type','id'} or not isinstance(item.get('id'),str) or not item['id']:
                    raise ConversationError('Item references require only type and a non-empty ID.',param=f'input.{index}')
                try:
                    item['id'].encode('utf-8')
                except UnicodeError:
                    raise ConversationError('Referenced item ID must contain valid Unicode.',param=f'input.{index}.id') from None
                row = db.execute('SELECT payload FROM conversation_items WHERE owner=? AND id=?',(owner,item['id'])).fetchone()
                if row is None:
                    # Existing completed response outputs are also addressable.
                    row = db.execute('''SELECT j.value FROM responses r,json_each(r.payload,'$.output') j
                        WHERE r.owner=? AND json_extract(r.payload,'$.status') IN ('completed','incomplete')
                        AND json_extract(j.value,'$.id')=? LIMIT 1''',(owner,item['id'])).fetchone()
                if row is None:
                    raise ConversationError('Referenced item was not found.',param=f'input.{index}.id',status=404,code='item_not_found')
                result.append(json.loads(row[0]))
            return result
        return self.store._run(resolve)

    def commit(self, owner, context, response, inputs):
        def commit(db):
            self._revision(db,owner,context['id'],context['revision'])
            self._append_response(db, owner, context['id'], context['base_count'], inputs, response['output'])
            if response['store']:
                self.store._put(db,owner,response,inputs)
        self.store._run(commit)

    @classmethod
    def _append_response(cls, db, owner, identity, base_count, inputs, output):
        if output and output[0]['type'] == 'compaction':
            checkpoint, *output = output
            db.execute('''INSERT INTO conversation_checkpoints(conversation_id,input_count,item) VALUES(?,?,?)
                          ON CONFLICT(conversation_id) DO UPDATE SET input_count=excluded.input_count,item=excluded.item''',
                       (identity, len(inputs), _json(checkpoint)))
        cls._append(db, owner, identity, inputs[base_count:] + output)

    @classmethod
    def bind_background(cls, db, owner, response_id, context):
        if context is None:
            return
        cls._revision(db,owner,context['id'],context['revision'])
        db.execute('INSERT INTO response_conversations(response_id,owner,conversation_id,revision,base_count) VALUES(?,?,?,?,?)',
                   (response_id,owner,context['id'],context['revision'],context['base_count']))

    @classmethod
    def complete_background(cls, db, owner, response_id, response):
        row = db.execute('SELECT conversation_id,revision,base_count FROM response_conversations WHERE response_id=? AND owner=?',(response_id,owner)).fetchone()
        if row is None:
            return
        cls._revision(db,owner,row[0],row[1])
        inputs = json.loads(db.execute('SELECT input_items FROM responses WHERE id=? AND owner=?',(response_id,owner)).fetchone()[0])
        cls._append_response(db, owner, row[0], row[2], inputs, response['output'])

    @staticmethod
    def finish_background(db, response_id):
        db.execute('DELETE FROM response_conversations WHERE response_id=?',(response_id,))
