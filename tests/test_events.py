from langgraph.runtime import Runtime

from events import InMemoryEventLog
from graph import SessionContext, execute_tools


def test_duplicate_append_keeps_first_payload():
    event_log = InMemoryEventLog()
    event_log.append_event("s1", 1, "compaction", {"recap": "first"})

    stored = event_log.append_event("s1", 1, "compaction", {"recap": "second"})

    assert stored == {"recap": "first"}
    assert len(event_log.read_events("s1")) == 1


def test_events_are_read_in_seq_order_per_session():
    event_log = InMemoryEventLog()
    event_log.append_event("s1", 1, "b", {})
    event_log.append_event("s2", 0, "other", {})
    event_log.append_event("s1", 0, "a", {})

    assert [event["type"] for event in event_log.read_events("s1")] == ["a", "b"]


def test_rerun_node_does_not_duplicate_events():
    event_log = InMemoryEventLog()
    runtime = Runtime(context=SessionContext("s1", event_log))
    tool_call = {"type": "tool_use", "id": "t1", "name": "calc", "input": {"expression": "2 + 2"}}
    state = {"messages": [{"role": "assistant", "content": [tool_call]}], "context_tokens": 0, "events_logged": 1}

    first = execute_tools(state, runtime)
    second = execute_tools(state, runtime)

    assert first == second
    assert [event["seq"] for event in event_log.read_events("s1")] == [1]
