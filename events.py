import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

load_dotenv()

EVENTS_CHANNEL = "session_events"

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS events (
    session_id text NOT NULL REFERENCES sessions (id),
    seq integer NOT NULL,
    type text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, seq)
);
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS lease_owner text;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS lease_expires_at timestamptz;
"""


class LeaseLost(Exception):
    pass


class EventLog(Protocol):
    def create_session(self, session_id: str) -> None: ...

    def append_event(self, session_id: str, seq: int, event_type: str, payload: dict) -> dict: ...

    def read_events(self, session_id: str) -> list[dict]: ...


class PostgresEventLog:
    def __init__(self, connection: psycopg.Connection, owner: str):
        self.connection = connection
        self.owner = owner

    def create_tables(self) -> None:
        self.connection.execute(CREATE_TABLES_SQL)

    def create_session(self, session_id: str) -> None:
        self.connection.execute("INSERT INTO sessions (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (session_id,))

    def append_event(self, session_id: str, seq: int, event_type: str, payload: dict) -> dict:
        # Fencing: the insert only happens while this worker holds the lease, so a worker that froze
        # and woke up after losing it cannot write over the new owner's history.
        # The notify is part of the same statement, so viewers are told about an event exactly when it is saved.
        self.connection.execute(
            "WITH inserted AS ("
            "  INSERT INTO events (session_id, seq, type, payload) "
            "  SELECT %s, %s, %s, %s WHERE EXISTS ("
            "    SELECT 1 FROM sessions WHERE id = %s AND lease_owner = %s AND lease_expires_at > now()"
            "  ) ON CONFLICT (session_id, seq) DO NOTHING"
            "  RETURNING session_id, seq"
            ") "
            f"SELECT pg_notify('{EVENTS_CHANNEL}', json_build_object('session_id', session_id, 'seq', seq)::text) "
            "FROM inserted",
            (session_id, seq, event_type, Jsonb(payload), session_id, self.owner),
        )
        # A node re-run after a crash gets back what was first recorded, so the state and the log never disagree.
        row = self.connection.execute(
            "SELECT payload FROM events WHERE session_id = %s AND seq = %s", (session_id, seq)
        ).fetchone()
        if row is None:
            raise LeaseLost(f"worker {self.owner} no longer holds the lease on session {session_id}")
        return row[0]

    def read_events(self, session_id: str) -> list[dict]:
        rows = self.connection.execute(
            "SELECT seq, type, payload FROM events WHERE session_id = %s ORDER BY seq", (session_id,)
        ).fetchall()
        return [{"seq": seq, "type": event_type, "payload": payload} for seq, event_type, payload in rows]


class InMemoryEventLog:
    def __init__(self):
        self.session_ids: set[str] = set()
        self.events: dict[tuple[str, int], dict] = {}

    def create_session(self, session_id: str) -> None:
        self.session_ids.add(session_id)

    def append_event(self, session_id: str, seq: int, event_type: str, payload: dict) -> dict:
        event = self.events.setdefault((session_id, seq), {"seq": seq, "type": event_type, "payload": payload})
        return event["payload"]

    def read_events(self, session_id: str) -> list[dict]:
        return [event for (owner, _), event in sorted(self.events.items()) if owner == session_id]


@contextmanager
def open_event_log(owner: str) -> Iterator[PostgresEventLog]:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        event_log = PostgresEventLog(connection, owner)
        event_log.create_tables()
        yield event_log
