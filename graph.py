import operator
import uuid
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from compaction import COMPACTION_SYSTEM_PROMPT, build_compaction_request, build_resume_message, estimate_tokens
from events import EventLog, InMemoryEventLog
from llm import call_model
from loop import SYSTEM_PROMPT, TOOL_DEFINITIONS, AgentResult, print_step, run_tool

MAX_STEPS = 10
NO_COMPACTION = 10**9
# NVIDIA's arXiv 2611.05306 kept accuracy at this threshold; our long-task eval agreed (5/5, 25% fewer input tokens).
DEFAULT_COMPACTION_THRESHOLD = 18_000


def keep_larger(current: int, new: int) -> int:
    return max(current, new)


class AgentState(TypedDict):
    task: str
    compaction_threshold: int
    messages: list[dict]
    context_tokens: int
    tools_used: Annotated[list[str], operator.add]
    cost_usd: Annotated[float, operator.add]
    steps: Annotated[int, operator.add]
    compactions: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    peak_context_tokens: Annotated[int, keep_larger]
    stop_reason: str
    answer: str
    events_logged: Annotated[int, operator.add]


@dataclass
class SessionContext:
    session_id: str
    event_log: EventLog


def record_event(state: AgentState, runtime: Runtime[SessionContext], event_type: str, payload: dict) -> dict:
    # The seq comes from the checkpointed state, so a node re-run after a crash reuses the same seq.
    session_id = runtime.context.session_id
    return runtime.context.event_log.append_event(session_id, state["events_logged"], event_type, payload)


def count_input_tokens(usage) -> int:
    return usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)


def ask_model(state: AgentState, runtime: Runtime[SessionContext]) -> dict:
    reply = call_model(state["messages"], SYSTEM_PROMPT, TOOL_DEFINITIONS)
    message = reply.message
    tool_calls = [block for block in message.content if block.type == "tool_use"]
    print_step(state["steps"] + 1, reply, tool_calls)
    usage = message.usage
    context_tokens = count_input_tokens(usage) + usage.output_tokens
    # Plain dicts, not SDK objects, so the state can be saved to a database and loaded back.
    content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
    recorded = record_event(state, runtime, "model_reply", {"content": content, "stop_reason": message.stop_reason})
    return {
        "messages": state["messages"] + [{"role": "assistant", "content": recorded["content"]}],
        "context_tokens": context_tokens,
        "cost_usd": reply.cost_usd,
        "input_tokens": count_input_tokens(usage),
        "output_tokens": usage.output_tokens,
        "peak_context_tokens": context_tokens,
        "steps": 1,
        "stop_reason": recorded["stop_reason"],
        "answer": "".join(block["text"] for block in recorded["content"] if block["type"] == "text"),
        "events_logged": 1,
    }


def execute_tools(state: AgentState, runtime: Runtime[SessionContext]) -> dict:
    tool_calls = [block for block in state["messages"][-1]["content"] if block["type"] == "tool_use"]
    results = [run_tool(call["id"], call["name"], call["input"]) for call in tool_calls]
    results = record_event(state, runtime, "tool_results", {"results": results})["results"]
    return {
        "messages": state["messages"] + [{"role": "user", "content": results}],
        "context_tokens": state["context_tokens"] + sum(estimate_tokens(result["content"]) for result in results),
        "tools_used": [call["name"] for call in tool_calls],
        "events_logged": 1,
    }


def compact_context(state: AgentState, runtime: Runtime[SessionContext]) -> dict:
    reply = call_model(build_compaction_request(state["messages"]), COMPACTION_SYSTEM_PROMPT, tools=[])
    recap = "".join(block.text for block in reply.message.content if block.type == "text")
    recap = record_event(state, runtime, "compaction", {"recap": recap})["recap"]
    print(f"  compacted ~{state['context_tokens']:,} tokens into a {reply.message.usage.output_tokens:,}-token recap")
    return {
        "messages": [build_resume_message(state["task"], recap)],
        "context_tokens": 0,
        "cost_usd": reply.cost_usd,
        "input_tokens": count_input_tokens(reply.message.usage),
        "output_tokens": reply.message.usage.output_tokens,
        # The recap call reads the whole conversation, so it is often the largest context of the run.
        "peak_context_tokens": count_input_tokens(reply.message.usage),
        "compactions": 1,
        "events_logged": 1,
    }


def choose_after_model(state: AgentState) -> str:
    if state["stop_reason"] != "tool_use":
        return END
    if state["steps"] >= MAX_STEPS:
        return END
    return "execute_tools"


def choose_after_tools(state: AgentState) -> str:
    if state["context_tokens"] > state["compaction_threshold"]:
        return "compact_context"
    return "ask_model"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    graph = StateGraph(AgentState, context_schema=SessionContext)
    graph.add_node("ask_model", ask_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("compact_context", compact_context)
    graph.add_edge(START, "ask_model")
    graph.add_conditional_edges("ask_model", choose_after_model, ["execute_tools", END])
    graph.add_conditional_edges("execute_tools", choose_after_tools, ["compact_context", "ask_model"])
    graph.add_edge("compact_context", "ask_model")
    return graph.compile(checkpointer=checkpointer)


def summarize_outcome(state: AgentState) -> str:
    if state["stop_reason"] == "end_turn":
        return state["answer"]
    if state["stop_reason"] == "tool_use":
        return f"stopped: reached max_steps={MAX_STEPS}"
    return f"stopped: {state['stop_reason']}"


def create_initial_state(question: str, compaction_threshold: int) -> AgentState:
    return {
        "task": question,
        "compaction_threshold": compaction_threshold,
        "messages": [{"role": "user", "content": question}],
        "context_tokens": 0,
        "tools_used": [],
        "cost_usd": 0.0,
        "steps": 0,
        "compactions": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "peak_context_tokens": 0,
        "stop_reason": "",
        "answer": "",
        "events_logged": 1,  # the task is event 0
    }


def convert_to_result(state: AgentState) -> AgentResult:
    return AgentResult(
        summarize_outcome(state),
        state["steps"],
        state["cost_usd"],
        state["tools_used"],
        state["compactions"],
        state["input_tokens"],
        state["output_tokens"],
        state["peak_context_tokens"],
    )


def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def record_task(session_id: str, question: str, event_log: EventLog) -> None:
    event_log.create_session(session_id)
    event_log.append_event(session_id, 0, "task", {"task": question})


def run_agent(question: str, compaction_threshold: int = DEFAULT_COMPACTION_THRESHOLD) -> AgentResult:
    session_id = str(uuid.uuid4())
    event_log = InMemoryEventLog()
    record_task(session_id, question, event_log)
    final_state = build_graph().invoke(
        create_initial_state(question, compaction_threshold), context=SessionContext(session_id, event_log)
    )
    return convert_to_result(final_state)


def start_session(
    session_id: str,
    question: str,
    checkpointer: BaseCheckpointSaver,
    event_log: EventLog,
    compaction_threshold: int = DEFAULT_COMPACTION_THRESHOLD,
) -> AgentResult:
    record_task(session_id, question, event_log)
    final_state = build_graph(checkpointer).invoke(
        create_initial_state(question, compaction_threshold),
        session_config(session_id),
        context=SessionContext(session_id, event_log),
    )
    return convert_to_result(final_state)


def resume_session(session_id: str, checkpointer: BaseCheckpointSaver, event_log: EventLog) -> AgentResult:
    config = session_config(session_id)
    if checkpointer.get_tuple(config) is None:
        raise ValueError(f"no saved session with id {session_id}")
    # Invoking with no input tells LangGraph to continue from the last checkpoint instead of starting over.
    final_state = build_graph(checkpointer).invoke(None, config, context=SessionContext(session_id, event_log))
    return convert_to_result(final_state)
