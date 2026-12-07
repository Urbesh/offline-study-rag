import json
import sqlite3
import stat
from pathlib import Path
from uuid import uuid4


class Library:
    def __init__(self, backend):
        self.backend = Path(backend)
        self.directory = self.backend / "sessions"
        self.directory.mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.directory / "library.sqlite3", timeout=15)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, history TEXT DEFAULT '[]')")
            self.db.execute("INSERT INTO sessions(id, name) SELECT 'default', 'Default Session' WHERE NOT EXISTS (SELECT 1 FROM sessions)")

    def names(self):
        return dict(self.db.execute("SELECT id, name FROM sessions ORDER BY rowid"))

    def save_name(self, name, sid=None):
        name = name.strip()
        if not name:
            raise ValueError("Enter a session name.")
        with self.db:
            if sid is None:
                sid = uuid4().hex
                self.db.execute("INSERT INTO sessions(id,name) VALUES (?,?)", (sid, name))
            else:
                self.db.execute("UPDATE sessions SET name=? WHERE id=?", (name, sid))
        return sid

    def root(self, sid):
        if sid not in self.names():
            raise ValueError("Session no longer exists.")
        return self.backend if sid == "default" else self.directory / sid

    def history(self, sid):
        return json.loads(self.db.execute("SELECT history FROM sessions WHERE id=?", (sid,)).fetchone()[0])

    def append(self, sid, messages):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            history = self.history(sid) + messages
            self.db.execute("UPDATE sessions SET history=? WHERE id=?", (json.dumps(history), sid))

    def files(self, sid):
        root = self.root(sid)
        groups = {}
        for folder, extensions in (("Videos", (".mp4", ".mkv", ".webm")), ("audios", (".mp3",)), ("transcripts", (".json",))):
            directory = root / folder
            directory.mkdir(parents=True, exist_ok=True)
            if directory.is_symlink() or getattr(directory.lstat(), 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("Unexpected media directory.")
            for path in directory.iterdir():
                if path.is_file() and path.suffix.lower() in extensions:
                    groups.setdefault(path.stem, []).append(path)
        return groups

    def remove(self, sid, client, title=None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            groups = self.files(sid)
            name = collection_name(sid)
            if title is not None:
                paths = groups[title]
                collection = client.get_or_create_collection(name=name)
                collection.delete(where={"file_name": title + ".json"})
            else:
                if len(self.names()) == 1:
                    raise ValueError("Create another session before deleting the last one.")
                paths = [path for group in groups.values() for path in group]
                client.get_or_create_collection(name=name)
                client.delete_collection(name=name)
            # Keep the transcript until last so interrupted cleanup can be retried.
            for path in paths:
                path.unlink(missing_ok=True)
            if title is None:
                self.db.execute("DELETE FROM sessions WHERE id=?", (sid,))


def collection_name(sid):
    return "transcripts" if sid == "default" else "session_" + sid
