"""Phase 5: the list of customer questions waiting for the pharmacist (SQLite)."""

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: int
    chat_id: int
    text: str
    summary: str
    context: str  # the exchange just before, so "is it OK for me?" makes sense
    sensitive: bool
    status: str  # pending, answered or undeliverable
    answer: str | None
    group_id: int | None  # the first question that asks the same; None = not compared yet
    topic: str | None  # one clear wording for the whole group

    @property
    def number(self) -> int:
        """The number the pharmacist sees. Repeated questions share it."""
        return self.group_id or self.id


class QuestionStore:
    def __init__(self, path: Path | str):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    context TEXT NOT NULL,
                    sensitive INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    answer TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    group_id INTEGER,
                    topic TEXT
                )"""
            )
            # Update a database made before repeated questions were combined.
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(questions)")}
            for name, kind in (("group_id", "INTEGER"), ("topic", "TEXT")):
                if name not in columns:
                    self._db.execute(f"ALTER TABLE questions ADD COLUMN {name} {kind}")

    def add(self, chat_id: int, text: str, summary: str, context: str, sensitive: bool) -> int:
        with self._lock, self._db:
            return self._db.execute(
                "INSERT INTO questions (chat_id, text, summary, context, sensitive) VALUES (?, ?, ?, ?, ?)",
                (chat_id, text, summary, context, sensitive),
            ).lastrowid

    def get(self, question_id: int) -> Question | None:
        found = self._select("WHERE id = ?", question_id)
        return found[0] if found else None

    def pending(self) -> list[Question]:
        return self._select("WHERE status = 'pending' ORDER BY id")

    def pending_groups(self) -> list[list[Question]]:
        """Waiting questions, with the ones that ask the same thing together."""
        groups: dict[int, list[Question]] = {}
        for question in self.pending():
            groups.setdefault(question.number, []).append(question)
        return list(groups.values())

    def set_group(self, question_id: int, group_id: int, topic: str | None = None) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE questions SET group_id = ? WHERE id = ?", (group_id, question_id))
            if topic:
                self._db.execute("UPDATE questions SET topic = ? WHERE group_id = ?", (topic, group_id))

    def answered_numbers(self, chat_id: int) -> list[int]:
        return [q.number for q in self._select("WHERE chat_id = ? AND status = 'answered'", chat_id)]

    def claim(self, number: int, answer: str) -> list[Question]:
        """Mark a whole group as answered and return it. Empty if nothing was waiting,
        so nothing is sent twice."""
        with self._lock, self._db:
            ids = [
                row["id"]
                for row in self._db.execute(
                    "UPDATE questions SET status = 'answered', answer = ? "
                    "WHERE COALESCE(group_id, id) = ? AND status = 'pending' RETURNING id",
                    (answer, number),
                )
            ]
        return [self.get(i) for i in sorted(ids)]

    def set_status(self, question_id: int, status: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE questions SET status = ? WHERE id = ?", (status, question_id))

    def close(self) -> None:
        self._db.close()

    def _select(self, where: str, *values) -> list[Question]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, chat_id, text, summary, context, sensitive, status, answer, group_id, topic "
                f"FROM questions {where}",
                values,
            ).fetchall()
        return [Question(**{**dict(row), "sensitive": bool(row["sensitive"])}) for row in rows]
