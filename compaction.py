CHARS_PER_TOKEN = 4

# Adapted from the mini-agent compaction prompt in NVIDIA's "You don't need long context" (arXiv 2611.05306),
# which found that a brief for the remaining work preserves accuracy better than a summary of the past.
COMPACTION_PROMPT = """Stop work. Write only a concise handoff recap; do not call tools.
The conversation will reset, and the system prompt, task, and recap will be provided again.
Nothing else from this conversation will remain, so the recap must hold everything the next stretch needs.

Preserve what your next stretch needs:
1. Current progress and best answer so far, separating verified facts from assumptions.
2. Relevant evidence with exact values and the source URL for each.
3. What was solved, what worked, what remains unresolved, what failed, and searches or pages already tried.
4. Remaining plan: outstanding subgoals in execution order, the immediate next tool call, and the condition for completion.

Do not invent observations or repeat the full task."""


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def build_resume_message(task: str, recap: str) -> dict:
    content = (
        f"<task>\n{task}\n</task>\n\n"
        "You are continuing this task from an earlier stretch of work. "
        "This handoff recap was written at the end of that stretch:\n\n"
        f"<recap>\n{recap}\n</recap>\n\n"
        "Continue from the recap's next step."
    )
    return {"role": "user", "content": content}
