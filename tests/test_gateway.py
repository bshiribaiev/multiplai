import asyncio
import json

from gateway import EventBroadcaster, format_sse, stream_events


def make_table(events: list[dict]):
    async def read_events_after(session_id: str, after_seq: int) -> list[dict]:
        return [event for event in events if event["seq"] > after_seq]

    return read_events_after


def read_seqs(messages: list[str]) -> list[int]:
    return [json.loads(message.split("data: ")[1])["seq"] for message in messages]


async def collect(stream, count: int) -> list[str]:
    return [await anext(stream) for _ in range(count)]


def test_sse_message_carries_seq_as_id():
    assert format_sse({"seq": 3, "type": "task", "payload": {}}).startswith("id: 3\n")


def test_replays_only_events_after_last_seen():
    table = [{"seq": seq, "type": "x", "payload": {}} for seq in range(4)]
    stream = stream_events("s1", 1, asyncio.Queue(), make_table(table))

    assert read_seqs(asyncio.run(collect(stream, 2))) == [2, 3]


def test_new_event_is_sent_once_after_wake_up():
    async def scenario() -> list[str]:
        table = [{"seq": 0, "type": "task", "payload": {}}]
        wake_up = asyncio.Queue()
        stream = stream_events("s1", -1, wake_up, make_table(table))
        first = await anext(stream)
        table.append({"seq": 1, "type": "model_reply", "payload": {}})
        wake_up.put_nowait(None)
        wake_up.put_nowait(None)
        second = await anext(stream)
        return [first, second]

    assert read_seqs(asyncio.run(scenario())) == [0, 1]


def test_broadcaster_wakes_only_that_sessions_viewers():
    broadcaster = EventBroadcaster()
    watching = broadcaster.subscribe("s1")
    other = broadcaster.subscribe("s2")

    broadcaster.wake_viewers("s1")

    assert watching.qsize() == 1
    assert other.qsize() == 0
