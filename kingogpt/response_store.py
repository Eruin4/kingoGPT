"""Local Responses API state, independent of inference and client tool execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import threading
import time


class ResponseNotFound(LookupError):
    pass


class ResponseStoreError(RuntimeError):
    pass


class ResponseStore:
    """Persist immutable response snapshots with an expiry and caller namespace.

    Input items exclude request-level instructions. They include the effective
    linked history, so deleting an ancestor does not invalidate its descendants.
    The database is opened lazily: store=False never needs a writable filesystem.
    """

    def __init__(self, path: str | Path = ":memory:", *, ttl_seconds: int = 30 * 86400):
        self.path = str(path)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._db = None

    def _connect(self):
        if self._db is None:
            if self.path != ":memory:":
                path = Path(self.path)
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    pass
                else:
                    os.close(fd)
            db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
            try:
                # Deleted/expired payload bytes must not remain in free pages.
                db.execute("PRAGMA secure_delete=ON")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("""CREATE TABLE IF NOT EXISTS responses (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    expires_at REAL NOT NULL, payload TEXT NOT NULL,
                    input_items TEXT NOT NULL
                )""")
                db.execute("CREATE INDEX IF NOT EXISTS responses_expiry ON responses(expires_at)")
                db.execute("CREATE INDEX IF NOT EXISTS responses_owner ON responses(owner)")
                db.execute('''CREATE TABLE IF NOT EXISTS files (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    created_at INTEGER NOT NULL, expires_at INTEGER,
                    filename TEXT NOT NULL, purpose TEXT NOT NULL,
                    data BLOB NOT NULL
                )''')
                db.execute('CREATE INDEX IF NOT EXISTS files_owner_created ON files(owner,created_at)')
                db.execute('CREATE INDEX IF NOT EXISTS files_expiry ON files(expires_at)')
                db.execute('''CREATE TABLE IF NOT EXISTS response_background (
                    response_id TEXT PRIMARY KEY REFERENCES responses(id) ON DELETE CASCADE,
                    instance TEXT NOT NULL, lease_until REAL NOT NULL,
                    streamed INTEGER NOT NULL, next_sequence INTEGER NOT NULL DEFAULT 0,
                    event_bytes INTEGER NOT NULL DEFAULT 0
                )''')
                db.execute('''CREATE TABLE IF NOT EXISTS response_events (
                    response_id TEXT NOT NULL REFERENCES responses(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL, event TEXT NOT NULL,
                    PRIMARY KEY(response_id,sequence)
                )''')
                db.execute('''CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at INTEGER NOT NULL,
                    metadata TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0
                )''')
                db.execute('CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(owner)')
                db.execute('''CREATE TABLE IF NOT EXISTS conversation_items (
                    owner TEXT NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(owner,id)
                )''')
                db.execute('''CREATE TABLE IF NOT EXISTS conversation_links (
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    owner TEXT NOT NULL, item_id TEXT NOT NULL, position INTEGER NOT NULL,
                    PRIMARY KEY(conversation_id,item_id),
                    FOREIGN KEY(owner,item_id) REFERENCES conversation_items(owner,id) ON DELETE CASCADE
                )''')
                db.execute('''CREATE TABLE IF NOT EXISTS conversation_checkpoints (
                    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                    input_count INTEGER NOT NULL, item TEXT NOT NULL
                )''')
                db.execute('CREATE INDEX IF NOT EXISTS conversation_links_position ON conversation_links(conversation_id,position)')
                db.execute('CREATE INDEX IF NOT EXISTS conversation_links_item ON conversation_links(owner,item_id)')
                db.execute('''CREATE TABLE IF NOT EXISTS response_conversations (
                    response_id TEXT PRIMARY KEY REFERENCES responses(id) ON DELETE CASCADE,
                    owner TEXT NOT NULL, conversation_id TEXT NOT NULL,
                    revision INTEGER NOT NULL, base_count INTEGER NOT NULL
                )''')
                db.commit()
            except Exception:
                db.close()
                raise
            self._db = db
        return self._db

    def _run(self, operation):
        with self._lock:
            try:
                db = self._connect()
                with db:
                    db.execute("DELETE FROM responses WHERE expires_at <= ?", (time.time(),))
                    db.execute('DELETE FROM files WHERE expires_at <= ?', (time.time(),))
                    return operation(db)
            except (OSError, sqlite3.Error):
                # Filesystem names, SQL text and stored data are not API errors.
                raise ResponseStoreError("Response storage is unavailable.") from None

    def _put(self, db, owner, response, input_items):
        payload = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
        inputs = json.dumps(input_items, ensure_ascii=False, separators=(",", ":"))
        db.execute("INSERT INTO responses(id,owner,expires_at,payload,input_items) VALUES(?,?,?,?,?)",
                   (response["id"],owner,time.time()+self.ttl_seconds,payload,inputs))

    def put(self, owner, response, input_items):
        self._run(lambda db:self._put(db,owner,response,input_items))

    def get(self, owner, response_id, *, include_inputs=True):
        def read(db):
            return db.execute(
                "SELECT payload," + ("input_items" if include_inputs else "'[]'") + " FROM responses WHERE id=? AND owner=?",
                (response_id, owner),
            ).fetchone()
        row = self._run(read)
        if row is None:
            raise ResponseNotFound()
        return {"response": json.loads(row[0]), "input_items": json.loads(row[1])}

    def get_tool_results(self, owner, references):
        """Read original inputs addressed by authenticated checkpoint references."""
        def read(db):
            return db.execute("""
                SELECT result.value FROM json_each(?) AS ref
                JOIN responses AS r ON r.owner=? AND r.id=json_extract(ref.value,'$[0]')
                JOIN json_each(r.input_items) AS result ON result.type='object'
                  AND json_extract(result.value,'$.id')=json_extract(ref.value,'$[1]')
                  AND json_extract(result.value,'$.call_id')=json_extract(ref.value,'$[2]')
                  AND json_extract(result.value,'$.type')=json_extract(ref.value,'$[3]')
                WHERE json_extract(r.payload,'$.store')=1
                  AND json_extract(r.payload,'$.status') IN ('completed','incomplete')
            """, (json.dumps(references), owner)).fetchall()
        return [json.loads(row[0]) for row in self._run(read)]

    def delete(self, owner, response_id):
        count = self._run(lambda db: db.execute(
            "DELETE FROM responses WHERE id=? AND owner=?", (response_id, owner),
        ).rowcount)
        if not count:
            raise ResponseNotFound()

    def update_metadata(self, owner, response_id, metadata):
        def update(db):
            row = db.execute('SELECT payload FROM responses WHERE id=? AND owner=?',
                             (response_id, owner)).fetchone()
            if row is None:
                raise ResponseNotFound()
            payload = json.loads(row[0])
            payload['metadata'] = metadata or {}
            db.execute('UPDATE responses SET payload=? WHERE id=? AND owner=?',
                       (json.dumps(payload,ensure_ascii=False,separators=(',',':')),response_id,owner))
            return payload
        return self._run(update)

    def list_records(self, owner, *, limit=20, order='asc', after=None, model=None, metadata=None):
        """Page one API namespace without loading every stored payload.

        The API validates limit/order. Cursor lookup is owner-scoped, while
        rowid gives stable insertion order for equal-second timestamps.
        """
        def read(db):
            clauses, values = ['owner=?'], [owner]
            timestamp="COALESCE(json_extract(payload,'$.created'),json_extract(payload,'$.created_at'))"
            if after is not None:
                cursor = db.execute('SELECT rowid,'+timestamp+' FROM responses WHERE owner=? AND id=?',
                                    (owner,after)).fetchone()
                if cursor is None:
                    raise ResponseNotFound()
                clauses.append('('+timestamp+',rowid) '+('>' if order=='asc' else '<')+' (?,?)')
                values.extend((cursor[1],cursor[0]))
            if model is not None:
                clauses.append("json_extract(payload,'$.model')=?")
                values.append(model)
            for key,value in (metadata or {}).items():
                clauses.append("EXISTS (SELECT 1 FROM json_each(payload,'$.metadata') WHERE key=? AND value=?)")
                values.extend((key,value))
            rows=db.execute('SELECT payload FROM responses WHERE '+' AND '.join(clauses)
                +' ORDER BY '+timestamp+' '+('ASC' if order=='asc' else 'DESC')
                +',rowid '+('ASC' if order=='asc' else 'DESC')+' LIMIT ?',(*values,limit+1)).fetchall()
            return [json.loads(row[0]) for row in rows[:limit]],len(rows)>limit
        return self._run(read)

    def has_state(self):
        """A failed lookup must not create a previously unused database."""
        with self._lock:
            return self._db is not None or (self.path != ':memory:' and Path(self.path).exists())

    def prune(self):
        # Avoid creating state solely because a stateless server is running.
        with self._lock:
            unused = self._db is None and (self.path == ":memory:" or not Path(self.path).exists())
        if unused:
            return
        self._run(lambda _db: None)

    def close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
