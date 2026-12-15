"""Reusable opaque file objects in the gateway's existing private SQLite store."""
import time
import uuid

from kingogpt.response_store import ResponseStoreError


class FileNotFound(LookupError):
    pass


class FileStoreError(ResponseStoreError):
    pass


def _metadata(row):
    file_id, created, expires, filename, purpose, size = row[:6]
    return {'id': file_id, 'object': 'file', 'bytes': size, 'created_at': created,
            'expires_at': expires, 'filename': filename, 'purpose': purpose, 'status': 'processed'}


class FileStore:
    def __init__(self, storage):
        self.storage = storage

    def _run(self, operation):
        try:
            return self.storage._run(operation)
        except ResponseStoreError:
            raise FileStoreError('File storage is unavailable.') from None

    def put(self, owner, filename, data, *, expires_seconds=None):
        file_id = 'file-' + uuid.uuid4().hex
        created = int(time.time())
        expires = None if expires_seconds is None else created + expires_seconds
        self._run(lambda db: db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?)',
                  (file_id, owner, created, expires, filename, 'user_data', data)))
        return _metadata((file_id, created, expires, filename, 'user_data', len(data)))

    def get(self, owner, file_id, *, content=False):
        if not self.storage.has_state():
            raise FileNotFound()
        columns = 'id,created_at,expires_at,filename,purpose,length(data)' + (',data' if content else '')
        row = self._run(lambda db: db.execute('SELECT ' + columns + ' FROM files WHERE id=? AND owner=?',
                                            (file_id, owner)).fetchone())
        if row is None:
            raise FileNotFound()
        metadata = _metadata(row)
        return (metadata, row[6]) if content else metadata

    def delete(self, owner, file_id):
        if not self.storage.has_state():
            raise FileNotFound()
        count = self._run(lambda db: db.execute('DELETE FROM files WHERE id=? AND owner=?', (file_id, owner)).rowcount)
        if not count:
            raise FileNotFound()

    def list(self, owner, *, limit=10000, order='desc', after=None, purpose=None):
        if not self.storage.has_state():
            if after is not None:
                raise FileNotFound()
            return [], False
        def read(db):
            clauses, values = ['owner=?'], [owner]
            if after is not None:
                cursor = db.execute('SELECT created_at,rowid FROM files WHERE id=? AND owner=?', (after, owner)).fetchone()
                if cursor is None:
                    raise FileNotFound()
                clauses.append('(created_at,rowid)' + ('>' if order == 'asc' else '<') + '(?,?)')
                values.extend(cursor)
            if purpose is not None:
                clauses.append('purpose=?')
                values.append(purpose)
            direction = 'ASC' if order == 'asc' else 'DESC'
            rows = db.execute('SELECT id,created_at,expires_at,filename,purpose,length(data) FROM files WHERE '
                              + ' AND '.join(clauses) + f' ORDER BY created_at {direction},rowid {direction} LIMIT ?',
                              (*values, limit + 1)).fetchall()
            return [_metadata(row) for row in rows[:limit]], len(rows) > limit
        return self._run(read)
