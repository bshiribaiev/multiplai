from compaction import build_resume_message, estimate_tokens


def test_resume_message_keeps_task_verbatim():
    message = build_resume_message("Find NVIDIA's 2026 revenue.", "Next: search investor site.")
    assert message["role"] == "user"
    assert "<task>\nFind NVIDIA's 2026 revenue.\n</task>" in message["content"]
    assert "<recap>\nNext: search investor site.\n</recap>" in message["content"]


def test_token_estimate_is_about_four_chars_per_token():
    assert estimate_tokens("a" * 4_000) == 1_000
