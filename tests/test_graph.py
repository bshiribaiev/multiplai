from langgraph.graph import END

from graph import MAX_STEPS, choose_next_node, summarize_outcome


def state_with(stop_reason: str, steps: int = 1, answer: str = "") -> dict:
    return {"stop_reason": stop_reason, "steps": steps, "answer": answer}


def test_tool_use_goes_to_tools():
    assert choose_next_node(state_with("tool_use")) == "execute_tools"


def test_end_turn_finishes():
    assert choose_next_node(state_with("end_turn")) == END


def test_step_limit_finishes_even_with_tool_use():
    assert choose_next_node(state_with("tool_use", steps=MAX_STEPS)) == END


def test_outcome_is_answer_when_done():
    assert summarize_outcome(state_with("end_turn", answer="42")) == "42"


def test_outcome_reports_step_limit():
    assert summarize_outcome(state_with("tool_use", steps=MAX_STEPS)) == f"stopped: reached max_steps={MAX_STEPS}"


def test_outcome_reports_other_stops():
    assert summarize_outcome(state_with("refusal")) == "stopped: refusal"
