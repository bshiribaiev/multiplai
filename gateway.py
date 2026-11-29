import asyncio
import html
import json
import os
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from events import EVENTS_CHANNEL

load_dotenv()

TIMELINE_PAGE = Path(__file__).parent / "static" / "timeline.html"
ReadEventsAfter = Callable[[str, int], Awaitable[list[dict]]]


class EventBroadcaster:
    """Turns one Postgres LISTEN connection into a wake-up queue per viewer."""

    def __init__(self):
        self.queues: dict[str, set[asyncio.Queue]] = defaultdict(set)

    def subscribe(self, session_id: str) -> asyncio.Queue:
        queue = asyncio.Queue()
        self.queues[session_id].add(queue)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue) -> None:
        self.queues[session_id].discard(queue)

    def wake_viewers(self, session_id: str) -> None:
        for queue in self.queues[session_id]:
            queue.put_nowait(None)

    async def listen(self, connection: AsyncConnection) -> None:
        await connection.execute(f"LISTEN {EVENTS_CHANNEL}")
        async for notification in connection.notifies():
            self.wake_viewers(json.loads(notification.payload)["session_id"])


def format_sse(event: dict) -> str:
    return f"id: {event['seq']}\ndata: {json.dumps(event)}\n\n"


async def stream_events(
    session_id: str, after_seq: int, wake_up: asyncio.Queue, read_events_after: ReadEventsAfter
) -> AsyncIterator[str]:
    # The table is the source of truth and a notification only means "go look", so an event that
    # lands between the replay and the first notification is still picked up on the next read.
    last_sent = after_seq
    while True:
        for event in await read_events_after(session_id, last_sent):
            yield format_sse(event)
            last_sent = event["seq"]
        await wake_up.get()


def create_reader(pool: AsyncConnectionPool) -> ReadEventsAfter:
    async def query_events_after(session_id: str, after_seq: int) -> list[dict]:
        async with pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT seq, type, payload FROM events WHERE session_id = %s AND seq > %s ORDER BY seq",
                (session_id, after_seq),
            )
            rows = await cursor.fetchall()
        return [{"seq": seq, "type": event_type, "payload": payload} for seq, event_type, payload in rows]

    async def read_events_after(session_id: str, after_seq: int) -> list[dict]:
        # A viewer disconnecting mid-query would cancel it and make the pool discard the connection;
        # shielding lets the short query finish so the connection goes back to the pool.
        return await asyncio.shield(query_events_after(session_id, after_seq))

    return read_events_after


@asynccontextmanager
async def run_database(app: FastAPI) -> AsyncIterator[None]:
    database_url = os.environ["DATABASE_URL"]
    async with AsyncConnectionPool(database_url, min_size=1, max_size=5) as pool:
        async with await AsyncConnection.connect(database_url, autocommit=True) as listen_connection:
            app.state.pool = pool
            app.state.broadcaster = EventBroadcaster()
            listener = asyncio.create_task(app.state.broadcaster.listen(listen_connection))
            yield
            listener.cancel()


app = FastAPI(lifespan=run_database)


@app.get("/", response_class=HTMLResponse)
async def list_sessions(request: Request) -> str:
    async with request.app.state.pool.connection() as connection:
        cursor = await connection.execute(
            "SELECT s.id, e.payload->>'task' FROM sessions s "
            "JOIN events e ON e.session_id = s.id AND e.seq = 0 "
            "ORDER BY s.created_at DESC LIMIT 30"
        )
        rows = await cursor.fetchall()
    links = "".join(f'<li><a href="/sessions/{html.escape(sid)}">{html.escape(task)}</a></li>' for sid, task in rows)
    return f"<!doctype html><title>multiplai sessions</title><h1>Sessions</h1><ul>{links}</ul>"


@app.get("/sessions/{session_id}")
async def show_timeline(session_id: str) -> FileResponse:
    return FileResponse(TIMELINE_PAGE)


@app.get("/sessions/{session_id}/events")
async def subscribe_to_events(
    session_id: str, request: Request, last_event_id: int = Header(default=-1)
) -> StreamingResponse:
    broadcaster: EventBroadcaster = request.app.state.broadcaster
    read_events_after = create_reader(request.app.state.pool)

    async def stream_until_disconnect() -> AsyncIterator[str]:
        wake_up = broadcaster.subscribe(session_id)
        try:
            async for message in stream_events(session_id, last_event_id, wake_up, read_events_after):
                yield message
        finally:
            broadcaster.unsubscribe(session_id, wake_up)

    return StreamingResponse(stream_until_disconnect(), media_type="text/event-stream")
