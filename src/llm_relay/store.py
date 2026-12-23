"""Budgets, cache and metrics in SQLite. Prompts are never stored. Answers are, only for routes with cache."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable

SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (client TEXT, day TEXT, nanos INTEGER NOT NULL, PRIMARY KEY (client, day));
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, answer TEXT NOT NULL, nanos INTEGER, until REAL);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, at REAL, client TEXT, route TEXT, target TEXT, status INTEGER, source TEXT, ms REAL,
    prompt INTEGER, completion INTEGER, nanos INTEGER, saved INTEGER, attempts TEXT
);
CREATE INDEX IF NOT EXISTS calls_at ON calls (at);
"""


class Store:
    def __init__(self, path: str = ":memory:", now: Callable[[], float] = time.time):
        self.now = now
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _run(self, sql: str, *values) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, values)

    def _rows(self, sql: str, *values) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, values)]

    def today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self.now()))

    def reserve(self, client: str, nanos: int, limit: int | None, day: str = "") -> str | None:
        """Takes the money before the call, in one statement, so calls at the same time can't spend it twice."""
        day = day or self.today()
        if limit is not None and nanos > limit:
            return None
        done = self._run(
            "INSERT INTO spend VALUES (?1, ?2, ?3) ON CONFLICT DO UPDATE SET nanos = nanos + ?3 "
            "WHERE ?4 IS NULL OR nanos + ?3 <= ?4",
            client,
            day,
            nanos,
            limit,
        )
        return day if done.rowcount == 1 else None

    def settle(self, client: str, day: str, reserved: int, spent: int) -> None:
        self._run("UPDATE spend SET nanos = nanos + ? WHERE client = ? AND day = ?", spent - reserved, client, day)

    def spent(self, client: str) -> int:
        rows = self._rows("SELECT nanos FROM spend WHERE client = ? AND day = ?", client, self.today())
        return rows[0]["nanos"] if rows else 0

    def cached(self, key: str) -> tuple[dict, int] | None:
        rows = self._rows("SELECT answer, nanos FROM cache WHERE key = ? AND until > ?", key, self.now())
        return (json.loads(rows[0]["answer"]), rows[0]["nanos"]) if rows else None

    def keep(self, key: str, answer: dict, nanos: int, seconds: float) -> None:
        self._run("DELETE FROM cache WHERE until <= ?", self.now())
        until = self.now() + seconds
        self._run("INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)", key, json.dumps(answer), nanos, until)

    def log(self, **call) -> None:
        call["attempts"] = json.dumps(call["attempts"])
        names = ", ".join(call)
        marks = ", ".join("?" * len(call))
        self._run(f"INSERT INTO calls (at, {names}) VALUES (?, {marks})", self.now(), *call.values())

    def stats(self, hours: float = 24) -> dict:
        since = self.now() - hours * 3600
        calls = self._rows("SELECT * FROM calls WHERE at > ? ORDER BY id", since)
        for c in calls:
            c["attempts"] = json.loads(c["attempts"])
        took = sorted(c["ms"] for c in calls if c["status"] == 200 and c["source"] == "provider")
        targets: dict[str, dict] = {}
        for c in calls:
            for a in c["attempts"]:
                t = targets.setdefault(a["target"], {"calls": 0, "errors": 0, "nanos": 0})
                t["calls"] += 1
                t["errors"] += a["result"] != "ok"
            if c["target"] in targets:
                targets[c["target"]]["nanos"] += c["nanos"]
        return {
            "calls": len(calls),
            "failed": sum(c["status"] >= 500 for c in calls),
            "rescued": sum(c["status"] == 200 and len(c["attempts"]) > 1 for c in calls),
            "from_cache": sum(c["source"] != "provider" for c in calls),
            "usd": sum(c["nanos"] for c in calls) / 1e9,
            "saved_usd": sum(c["saved"] for c in calls) / 1e9,
            "p50_ms": took[len(took) // 2] if took else None,
            "p95_ms": took[min(len(took) - 1, int(len(took) * 0.95))] if took else None,
            "targets": targets,
            "timeline": self._timeline(calls, since, hours),
            "recent": calls[-25:][::-1],
        }

    @staticmethod
    def _timeline(calls: list[dict], since: float, hours: float, bars: int = 48) -> list[dict]:
        out = [{"provider": 0, "cache": 0, "failed": 0} for _ in range(bars)]
        for c in calls:
            bar = out[min(bars - 1, int((c["at"] - since) / (hours * 3600) * bars))]
            bar["failed" if c["status"] != 200 else "provider" if c["source"] == "provider" else "cache"] += 1
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()
