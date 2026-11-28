from compaction import build_compaction_request, build_resume_message, estimate_tokens, render_transcript


def test_resume_message_keeps_task_verbatim():
    message = build_resume_message("Find NVIDIA's 2026 revenue.", "Next: search investor site.")
    assert message["role"] == "user"
    assert "<task>\nFind NVIDIA's 2026 revenue.\n</task>" in message["content"]
    assert "<recap>\nNext: search investor site.\n</recap>" in message["content"]


def test_token_estimate_is_about_four_chars_per_token():
    assert estimate_tokens("a" * 4_000) == 1_000


def test_transcript_renders_tool_calls_and_results_as_text():
    messages = [
        {"role": "user", "content": "Find NVIDIA's founding year."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "tool_use", "id": "t1", "name": "calc", "input": {"expression": "2026 - 1993"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "33"}]},
    ]
    transcript = render_transcript(messages)
    assert '[tool call] calc({"expression": "2026 - 1993"})' in transcript
    assert "[tool result]\n33" in transcript
    assert "abc" not in transcript


def test_compaction_request_has_no_tool_blocks():
    messages = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "calc", "input": {}}]}]
    request = build_compaction_request(messages)
    assert len(request) == 1
    assert isinstance(request[0]["content"], str)
