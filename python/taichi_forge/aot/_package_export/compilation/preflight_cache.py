"""Optional producer-side storage for source-derived preflight queries."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys


class PreflightIndex:
    """One replaceable lexical query per source unit. Bindings stay live."""

    def __init__(self, directory, rules):
        self.directory = Path(directory)
        self.rules = rules
        self.db = None
        self.pending = []

    def __enter__(self):
        try:
            self.policy = hashlib.sha256(Path(self.rules).read_bytes() + sys.version.encode()).hexdigest()
            self.directory.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.directory / "preflight.sqlite3", timeout=0)
            self.db.execute("CREATE TABLE IF NOT EXISTS queries "
                            "(unit TEXT PRIMARY KEY, input TEXT, digest BLOB, facts BLOB)")
        except (OSError, sqlite3.Error):
            if self.db is not None:
                self.db.close()
            self.db = None
        return self

    def query(self, unit, source_key, analyze):
        if self.db is None:
            return analyze()
        key = self.policy + "/" + source_key
        try:
            row = self.db.execute("SELECT digest, facts FROM queries WHERE unit=? AND input=?",
                                  (unit, key)).fetchone()
            if row and isinstance(row[1], bytes) and row[0] == self._digest(unit, key, row[1]):
                return json.loads(row[1])
        except (sqlite3.Error, ValueError, UnicodeError):
            pass
        facts = analyze()
        data = json.dumps(facts, separators=(",", ":")).encode()
        self.pending.append((unit, key, self._digest(unit, key, data), data))
        return facts

    @staticmethod
    def _digest(unit, key, data):
        digest = hashlib.sha256((unit + "\0" + key + "\0").encode())
        digest.update(data)
        return digest.digest()

    def __exit__(self, exc_type, exc, tb):
        if self.db is not None:
            try:
                if exc_type is None and self.pending:
                    with self.db:
                        self.db.executemany("INSERT OR REPLACE INTO queries VALUES (?, ?, ?, ?)", self.pending)
            except sqlite3.Error:
                pass  # A missing or contended optional cache only costs another source scan.
            finally:
                self.db.close()
