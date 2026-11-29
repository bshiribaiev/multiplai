import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from events import open_event_log

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "crash_tasks.json"
# Long enough that a resume started right after the kill (python start-up plus a database connect,
# about 5s) still lands inside the dead worker's lease.
LEASE_SECONDS = 15
RESUME_TIMEOUT_SECONDS = 300
STEP_LINE = re.compile(r"^step \d+:", re.MULTILINE)
PROVIDER_ERROR_NAMES = ("APIStatusError", "RateLimitError", "APIConnectionError", "APITimeoutError")


@dataclass
class Trial:
    number: int
    task: dict
    kill_after_step: int
    kill_delay_s: float


@dataclass
class TrialOutcome:
    trial: Trial
    status: str
    problems: list[str] = field(default_factory=list)
    redone_steps: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kill sessions at random points and check they resume cleanly.")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3, help="trials run in parallel")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def plan_trials(count: int, seed: int) -> list[Trial]:
    tasks = json.loads(DATASET_PATH.read_text())
    rng = random.Random(seed)
    # Kill after a random step plus a random delay, so kills land mid-model-call, mid-tool-call
    # and between an event write and its checkpoint.
    return [Trial(i, tasks[i % len(tasks)], rng.randint(1, 2), rng.uniform(0, 3)) for i in range(count)]


def build_env() -> dict:
    return {**os.environ, "LEASE_SECONDS": str(LEASE_SECONDS), "PYTHONUNBUFFERED": "1"}


def run_until_killed(trial: Trial) -> tuple[str, str, bool]:
    process = subprocess.Popen(
        # The venv's python directly: SIGKILL on a `uv run` wrapper leaves the real agent running as an orphan.
        [sys.executable, "main.py", trial.task["question"]],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=build_env(),
    )
    session_id = re.search(r"session (\S+)", process.stdout.readline()).group(1)
    output = ""
    steps_seen = 0
    while steps_seen < trial.kill_after_step:
        line = process.stdout.readline()
        if line == "":
            break
        output += line
        if STEP_LINE.match(line):
            steps_seen += 1
    time.sleep(trial.kill_delay_s)
    finished_first = process.poll() is not None
    process.send_signal(signal.SIGKILL)
    output += process.stdout.read()
    process.wait()
    return session_id, output, finished_first


def resume(session_id: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "main.py", "--resume", session_id],
        capture_output=True,
        text=True,
        env=build_env(),
        timeout=RESUME_TIMEOUT_SECONDS,
    )


def read_final_answer(events: list[dict]) -> str:
    last = events[-1]
    if last["type"] != "model_reply" or last["payload"]["stop_reason"] != "end_turn":
        return ""
    return "".join(block["text"] for block in last["payload"]["content"] if block["type"] == "text")


def read_session(session_id: str) -> tuple[list[dict], str | None]:
    with open_event_log("crash-eval") as event_log:
        events = event_log.read_events(session_id)
        lease_owner = event_log.connection.execute(
            "SELECT lease_owner FROM sessions WHERE id = %s", (session_id,)
        ).fetchone()[0]
    return events, lease_owner


def is_finished(session_id: str) -> bool:
    events, lease_owner = read_session(session_id)
    return lease_owner is None and read_final_answer(events) != ""


def check_session(session_id: str, task: dict, printed_steps: int) -> tuple[list[str], int]:
    events, lease_owner = read_session(session_id)
    problems = []
    seqs = [event["seq"] for event in events]
    if seqs != list(range(len(events))):
        problems.append(f"event seqs have gaps or duplicates: {seqs}")
    answer = read_final_answer(events).lower().replace(",", "")
    missing = [fact for fact in task["answer_contains_all"] if fact.lower() not in answer]
    if missing:
        problems.append(f"final answer is missing {missing}")
    if lease_owner is not None:
        problems.append(f"lease still held by {lease_owner} after the session finished")
    model_replies = sum(event["type"] == "model_reply" for event in events)
    return problems, printed_steps - model_replies


def run_trial(trial: Trial) -> TrialOutcome:
    session_id, first_output, finished_first = run_until_killed(trial)
    # main.py releases the lease before it prints and exits, so a kill in that window hits a finished session.
    if finished_first or is_finished(session_id):
        return TrialOutcome(trial, "finished_before_kill")
    early_resume = resume(session_id)
    time.sleep(LEASE_SECONDS + 1)
    late_resume = resume(session_id)
    all_output = first_output + early_resume.stdout + early_resume.stderr + late_resume.stdout + late_resume.stderr
    if any(name in all_output for name in PROVIDER_ERROR_NAMES):
        return TrialOutcome(trial, "provider_error")

    problems = []
    if "LeaseTaken" not in early_resume.stderr:
        problems.append("resume was not refused while the dead worker's lease was live")
    if late_resume.returncode != 0:
        problems.append(f"resume after lease expiry failed: {late_resume.stderr.strip().splitlines()[-1:]}")
    printed_steps = sum(len(STEP_LINE.findall(output)) for output in (first_output, early_resume.stdout, late_resume.stdout))
    session_problems, redone_steps = check_session(session_id, trial.task, printed_steps)
    problems += session_problems
    if redone_steps > 1:
        problems.append(f"{redone_steps} model calls were redone; at most the interrupted one should be")
    return TrialOutcome(trial, "fail" if problems else "pass", problems, redone_steps)


def print_outcome(outcome: TrialOutcome) -> None:
    trial = outcome.trial
    where = f"killed {trial.kill_delay_s:.1f}s after step {trial.kill_after_step}"
    print(f"{outcome.status.upper():<20} #{trial.number:<3} {trial.task['id']:<20} {where}, redone {outcome.redone_steps}")
    for problem in outcome.problems:
        print(f"    {problem}")


def summarize(outcomes: list[TrialOutcome]) -> str:
    counts = {status: sum(o.status == status for o in outcomes) for status in ("pass", "fail", "finished_before_kill", "provider_error")}
    crashed = counts["pass"] + counts["fail"]
    redone = sum(o.redone_steps for o in outcomes)
    return (
        f"\n{counts['pass']}/{crashed} crashed sessions recovered cleanly, {counts['fail']} failed; "
        f"{counts['finished_before_kill']} finished before the kill, {counts['provider_error']} provider errors; "
        f"{redone} model calls redone in total"
    )


def main() -> None:
    args = parse_args()
    trials = plan_trials(args.trials, args.seed)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = []
        for outcome in pool.map(run_trial, trials):
            print_outcome(outcome)
            outcomes.append(outcome)
    print(summarize(outcomes))


if __name__ == "__main__":
    main()
