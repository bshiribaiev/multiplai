import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from compaction import COMPACTION_PROMPT, build_resume_message, estimate_tokens
from llm import NO_TOOLS_CHOICE, call_model
from loop import SYSTEM_PROMPT, TOOL_DEFINITIONS, AgentResult, print_step, run_tool

MAX_STEPS = 10
NO_COMPACTION = 10**9


class AgentState(TypedDict):
    task: str
    compaction_threshold: int
    messages: list[dict]
    context_tokens: int
    tools_used: Annotated[list[str], operator.add]
    cost_usd: Annotated[float, operator.add]
    steps: Annotated[int, operator.add]
    compactions: Annotated[int, operator.add]
    stop_reason: str
    answer: str


def ask_model(state: AgentState) -> dict:
    reply = call_model(state["messages"], SYSTEM_PROMPT, TOOL_DEFINITIONS)
    message = reply.message
    tool_calls = [block for block in message.content if block.type == "tool_use"]
    print_step(state["steps"] + 1, reply, tool_calls)
    usage = message.usage
    context_tokens = (
        usage.input_tokens
        + (usage.cache_read_input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
        + usage.output_tokens
    )
    # Plain dicts, not SDK objects, so the state can be saved to a database and loaded back.
    content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
    return {
        "messages": state["messages"] + [{"role": "assistant", "content": content}],
        "context_tokens": context_tokens,
        "cost_usd": reply.cost_usd,
        "steps": 1,
        "stop_reason": message.stop_reason,
        "answer": "".join(block.text for block in message.content if block.type == "text"),
    }


def execute_tools(state: AgentState) -> dict:
    tool_calls = [block for block in state["messages"][-1]["content"] if block["type"] == "tool_use"]
    results = [run_tool(call["id"], call["name"], call["input"]) for call in tool_calls]
    return {
        "messages": state["messages"] + [{"role": "user", "content": results}],
        "context_tokens": state["context_tokens"] + sum(estimate_tokens(result["content"]) for result in results),
        "tools_used": [call["name"] for call in tool_calls],
    }


def compact_context(state: AgentState) -> dict:
    request = state["messages"] + [{"role": "user", "content": COMPACTION_PROMPT}]
    reply = call_model(request, SYSTEM_PROMPT, TOOL_DEFINITIONS, tool_choice=NO_TOOLS_CHOICE)
    recap = "".join(block.text for block in reply.message.content if block.type == "text")
    print(f"  compacted ~{state['context_tokens']:,} tokens into a {reply.message.usage.output_tokens:,}-token recap")
    return {
        "messages": [build_resume_message(state["task"], recap)],
        "context_tokens": 0,
        "cost_usd": reply.cost_usd,
        "compactions": 1,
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
    graph = StateGraph(AgentState)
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
        "stop_reason": "",
        "answer": "",
    }


def convert_to_result(state: AgentState) -> AgentResult:
    return AgentResult(
        summarize_outcome(state),
        state["steps"],
        state["cost_usd"],
        state["tools_used"],
        state["compactions"],
    )


def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def run_agent(question: str, compaction_threshold: int = NO_COMPACTION) -> AgentResult:
    final_state = build_graph().invoke(create_initial_state(question, compaction_threshold))
    return convert_to_result(final_state)


def start_session(
    session_id: str, question: str, checkpointer: BaseCheckpointSaver, compaction_threshold: int = NO_COMPACTION
) -> AgentResult:
    graph = build_graph(checkpointer)
    final_state = graph.invoke(create_initial_state(question, compaction_threshold), session_config(session_id))
    return convert_to_result(final_state)


def resume_session(session_id: str, checkpointer: BaseCheckpointSaver) -> AgentResult:
    config = session_config(session_id)
    if checkpointer.get_tuple(config) is None:
        raise ValueError(f"no saved session with id {session_id}")
    # Invoking with no input tells LangGraph to continue from the last checkpoint instead of starting over.
    final_state = build_graph(checkpointer).invoke(None, config)
    return convert_to_result(final_state)
