import os
import socket
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import psycopg
from dotenv import load_dotenv

load_dotenv()

# Overridable so the crash eval can wait seconds, not half a minute, for a dead worker's lease to expire.
LEASE_SECONDS = int(os.environ.get("LEASE_SECONDS", "30"))
HEARTBEAT_SECONDS = LEASE_SECONDS / 3


class LeaseTaken(Exception):
    pass


def create_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


# All lease times use the database's now(), so workers with different clocks still agree on expiry.
def claim_lease(connection: psycopg.Connection, session_id: str, owner: str) -> bool:
    row = connection.execute(
        "UPDATE sessions SET lease_owner = %s, lease_expires_at = now() + make_interval(secs => %s) "
        "WHERE id = %s AND (lease_owner IS NULL OR lease_owner = %s OR lease_expires_at < now()) "
        "RETURNING id",
        (owner, LEASE_SECONDS, session_id, owner),
    ).fetchone()
    return row is not None


def renew_lease(connection: psycopg.Connection, session_id: str, owner: str) -> bool:
    row = connection.execute(
        "UPDATE sessions SET lease_expires_at = now() + make_interval(secs => %s) "
        "WHERE id = %s AND lease_owner = %s AND lease_expires_at > now() "
        "RETURNING id",
        (LEASE_SECONDS, session_id, owner),
    ).fetchone()
    return row is not None


def release_lease(connection: psycopg.Connection, session_id: str, owner: str) -> None:
    connection.execute(
        "UPDATE sessions SET lease_owner = NULL, lease_expires_at = NULL WHERE id = %s AND lease_owner = %s",
        (session_id, owner),
    )


class Heartbeat:
    def __init__(self, renew: Callable[[], bool], interval_s: float = HEARTBEAT_SECONDS):
        self.renew = renew
        self.interval_s = interval_s
        self.stopped = threading.Event()
        self.lost = threading.Event()
        # A thread, so the lease keeps renewing while the main thread waits on a slow model or tool call.
        self.thread = threading.Thread(target=self.beat, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join()

    def beat(self) -> None:
        while not self.stopped.wait(self.interval_s):
            if not self.renew():
                print("  lease lost: another worker may own this session now")
                self.lost.set()
                return


@contextmanager
def hold_lease(session_id: str, owner: str) -> Iterator[None]:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        if not claim_lease(connection, session_id, owner):
            raise LeaseTaken(
                f"session {session_id} doesn't exist or another worker holds its lease "
                f"(a crashed worker's lease expires within {LEASE_SECONDS}s)"
            )
        heartbeat = Heartbeat(lambda: renew_lease(connection, session_id, owner))
        heartbeat.start()
        try:
            yield
        finally:
            heartbeat.stop()
            release_lease(connection, session_id, owner)
