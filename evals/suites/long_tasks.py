import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import anthropic

from graph import NO_COMPACTION, run_agent
from loop import AgentResult

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "long_tasks.json"
SONNET_INPUT_USD_PER_MILLION = 2.00
SONNET_OUTPUT_USD_PER_MILLION = 10.00


@dataclass
class TaskOutcome:
    task_id: str
    status: str
    result: AgentResult | None


def load_tasks() -> list[dict]:
    return json.loads(DATASET_PATH.read_text())


def parse_thresholds() -> list[int]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", default="none,18000,8000", help="comma-separated, 'none' for no compaction")
    raw_thresholds = parser.parse_args().thresholds.split(",")
    return [NO_COMPACTION if raw == "none" else int(raw) for raw in raw_thresholds]


def find_missing_facts(task: dict, answer: str) -> list[str]:
    normalized_answer = answer.lower().replace(",", "")
    return [fact for fact in task["answer_contains_all"] if fact.lower().replace(",", "") not in normalized_answer]


def run_task(task: dict, threshold: int) -> TaskOutcome:
    try:
        result = run_agent(task["question"], threshold)
    except anthropic.APIStatusError as error:
        print(f"PROVIDER ERROR {task['id']}: {error.status_code} {error.message[:120]}")
        return TaskOutcome(task["id"], "provider_error", None)
    missing = find_missing_facts(task, result.answer)
    if missing:
        print(f"FAIL {task['id']}: missing {missing}\n  answer: {result.answer[:300]}")
        return TaskOutcome(task["id"], "fail", result)
    print(f"PASS {task['id']}")
    return TaskOutcome(task["id"], "pass", result)


def estimate_sonnet_cost(results: list[AgentResult]) -> float:
    input_tokens = sum(result.input_tokens for result in results)
    output_tokens = sum(result.output_tokens for result in results)
    return (input_tokens * SONNET_INPUT_USD_PER_MILLION + output_tokens * SONNET_OUTPUT_USD_PER_MILLION) / 1_000_000


def summarize(threshold: int, outcomes: list[TaskOutcome]) -> str:
    results = [outcome.result for outcome in outcomes if outcome.result is not None]
    passed = sum(outcome.status == "pass" for outcome in outcomes)
    provider_errors = sum(outcome.status == "provider_error" for outcome in outcomes)
    label = "none" if threshold == NO_COMPACTION else f"{threshold:,}"
    return (
        f"{label:>8} | {passed}/{len(outcomes)} pass | {provider_errors} provider errors | "
        f"{sum(r.steps for r in results):>3} steps | {sum(r.compactions for r in results):>2} compactions | "
        f"{sum(r.input_tokens for r in results):>9,} in | {sum(r.output_tokens for r in results):>7,} out | "
        f"peak {max((r.peak_context_tokens for r in results), default=0):>7,} | "
        f"~${estimate_sonnet_cost(results):.2f} at Sonnet prices"
    )


def main() -> None:
    tasks = load_tasks()
    summaries = []
    for threshold in parse_thresholds():
        print(f"\n##### compaction threshold: {threshold}")
        outcomes = [run_task(task, threshold) for task in tasks]
        summaries.append(summarize(threshold, outcomes))
    print("\nthreshold | accuracy | errors | steps | compactions | input tokens | output tokens | peak context | cost")
    print("\n".join(summaries))


if __name__ == "__main__":
    main()
