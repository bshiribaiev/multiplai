import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from llm import call_model
from loop import SYSTEM_PROMPT, TOOL_DEFINITIONS, AgentResult, print_step, run_tool

MAX_STEPS = 10


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    tools_used: Annotated[list[str], operator.add]
    cost_usd: Annotated[float, operator.add]
    steps: Annotated[int, operator.add]
    stop_reason: str
    answer: str


def ask_model(state: AgentState) -> dict:
    reply = call_model(state["messages"], SYSTEM_PROMPT, TOOL_DEFINITIONS)
    message = reply.message
    step = state["steps"] + 1
    tool_calls = [block for block in message.content if block.type == "tool_use"]
    print_step(step, reply, tool_calls)
    # Plain dicts, not SDK objects, so the state can be saved to a database and loaded back.
    content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
    answer = "".join(block.text for block in message.content if block.type == "text")
    return {
        "messages": [{"role": "assistant", "content": content}],
        "cost_usd": reply.cost_usd,
        "steps": 1,
        "stop_reason": message.stop_reason,
        "answer": answer,
    }


def execute_tools(state: AgentState) -> dict:
    tool_calls = [block for block in state["messages"][-1]["content"] if block["type"] == "tool_use"]
    results = [run_tool(call["id"], call["name"], call["input"]) for call in tool_calls]
    return {
        "messages": [{"role": "user", "content": results}],
        "tools_used": [call["name"] for call in tool_calls],
    }


def choose_next_node(state: AgentState) -> str:
    if state["stop_reason"] != "tool_use":
        return END
    if state["steps"] >= MAX_STEPS:
        return END
    return "execute_tools"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("ask_model", ask_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_edge(START, "ask_model")
    graph.add_conditional_edges("ask_model", choose_next_node, ["execute_tools", END])
    graph.add_edge("execute_tools", "ask_model")
    return graph.compile()


def summarize_outcome(state: AgentState) -> str:
    if state["stop_reason"] == "end_turn":
        return state["answer"]
    if state["stop_reason"] == "tool_use":
        return f"stopped: reached max_steps={MAX_STEPS}"
    return f"stopped: {state['stop_reason']}"


def run_agent(question: str) -> AgentResult:
    initial_state = {
        "messages": [{"role": "user", "content": question}],
        "tools_used": [],
        "cost_usd": 0.0,
        "steps": 0,
        "stop_reason": "",
        "answer": "",
    }
    final_state = build_graph().invoke(initial_state)
    return AgentResult(summarize_outcome(final_state), final_state["steps"], final_state["cost_usd"], final_state["tools_used"])
