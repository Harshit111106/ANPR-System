"""
database.py — SQLite interface for logging detected number plates / violations.

Schema
------
violations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id    TEXT NOT NULL,
    plate_text   TEXT NOT NULL,
    confidence   REAL,
    frame_number INTEGER,
    timestamp    TEXT DEFAULT (datetime('now','localtime'))
)
"""

from __future__ import annotations
import sqlite3
from datetime import datetime
from pathlib import Path


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS violations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id    TEXT    NOT NULL,
    plate_text   TEXT    NOT NULL,
    confidence   REAL,
    frame_number INTEGER,
    timestamp    TEXT    DEFAULT (datetime('now','localtime'))
);
"""

_INSERT = """
INSERT INTO violations (camera_id, plate_text, confidence, frame_number, timestamp)
VALUES (?, ?, ?, ?, ?);
"""


class ViolationDB:
    """Thread-safe SQLite wrapper for violation records."""

    def __init__(self, db_path: str = "violations.db"):
        self._path = Path(db_path)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()

    # ── Write ─────────────────────────────────────────────────────────────────

    def insert(
        self,
        camera_id: str,
        plate_text: str,
        confidence: float = 0.0,
        frame_number: int = 0,
        timestamp: str | None = None,
    ) -> int:
        """Insert a violation record and return the new row ID."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur = self._conn.execute(_INSERT, (camera_id, plate_text, confidence, frame_number, ts))
        self._conn.commit()
        return cur.lastrowid

    # ── Read ──────────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Total number of logged violations."""
        row = self._conn.execute("SELECT COUNT(*) FROM violations").fetchone()
        return row[0] if row else 0

    def fetch_all(self) -> list[dict]:
        """Return all violations as a list of dicts."""
        cur = self._conn.execute(
            "SELECT id, camera_id, plate_text, confidence, frame_number, timestamp "
            "FROM violations ORDER BY id"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def search_plate(self, plate: str) -> list[dict]:
        """Search violations by exact plate text."""
        cur = self._conn.execute(
            "SELECT * FROM violations WHERE plate_text = ? ORDER BY timestamp",
            (plate.upper(),),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def export_csv(self, path: str = "violations_export.csv"):
        """Export all records to a CSV file."""
        import csv
        rows = self.fetch_all()
        if not rows:
            print("[DB] No records to export.")
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DB] Exported {len(rows)} records → {path}")

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def close(self):
        self._conn.close()

    def __del__(self):
        try:
            self._conn.close()
        except Exception:
            pass
