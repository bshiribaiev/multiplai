import argparse
import json
import sys
from pathlib import Path

from graph import DEFAULT_COMPACTION_THRESHOLD, run_agent
from loop import AgentResult

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "p0_tool_use.json"
PASS_THRESHOLD = 18


def load_tasks() -> list[dict]:
    return json.loads(DATASET_PATH.read_text())


def find_failures(task: dict, result: AgentResult) -> list[str]:
    failures = []
    missing_tools = set(task["required_tools"]) - set(result.tools_used)
    if missing_tools:
        failures.append(f"did not call {sorted(missing_tools)}")
    forbidden_used = set(task["forbidden_tools"]) & set(result.tools_used)
    if forbidden_used:
        failures.append(f"called forbidden {sorted(forbidden_used)}")
    answer = result.answer.lower().replace(",", "")
    expected = [phrase.lower().replace(",", "") for phrase in task["answer_contains_any"]]
    if not any(phrase in answer for phrase in expected):
        failures.append(f"answer has none of {task['answer_contains_any']}")
    return failures


def parse_compaction_threshold() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compaction-threshold", type=int, default=DEFAULT_COMPACTION_THRESHOLD)
    return parser.parse_args().compaction_threshold


def main() -> None:
    compaction_threshold = parse_compaction_threshold()
    tasks = load_tasks()
    passed = 0
    total_cost = 0.0
    total_compactions = 0

    for task in tasks:
        print(f"\n=== {task['id']} ===")
        result = run_agent(task["question"], compaction_threshold)
        total_cost += result.cost_usd
        total_compactions += result.compactions
        failures = find_failures(task, result)
        if failures:
            print(f"FAIL {task['id']}: {'; '.join(failures)}\n  answer: {result.answer[:300]}")
        else:
            passed += 1
            print(f"PASS {task['id']}")

    print(f"\n{passed}/{len(tasks)} passed (gate: {PASS_THRESHOLD}), total cost ${total_cost:.2f}, {total_compactions} compactions")
    sys.exit(0 if passed >= PASS_THRESHOLD else 1)


if __name__ == "__main__":
    main()
