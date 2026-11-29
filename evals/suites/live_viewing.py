import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from events import open_event_log

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "crash_tasks.json"
GATEWAY_PORT = 8765
GATEWAY_URL = f"http://127.0.0.1:{GATEWAY_PORT}"
MAX_DROPS_PER_VIEWER = 4
VIEWER_DEADLINE_SECONDS = 180


@dataclass
class Viewer:
    rng: random.Random
    received: list[dict] = field(default_factory=list)
    reconnects: int = 0
    timed_out: bool = False


@dataclass
class SessionOutcome:
    task_id: str
    session_id: str
    problems: list[str]
    reconnects: int
    event_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch live sessions through flaky connections and check no event is lost.")
    parser.add_argument("--sessions", type=int, default=20)
    parser.add_argument("--viewers", type=int, default=3, help="viewers per session")
    parser.add_argument("--workers", type=int, default=3, help="sessions run in parallel")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def start_gateway() -> subprocess.Popen:
    gateway = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "gateway:app", "--port", str(GATEWAY_PORT), "--log-level", "warning"]
    )
    for _ in range(60):
        try:
            httpx.get(GATEWAY_URL, timeout=5)
            return gateway
        except httpx.HTTPError:
            time.sleep(0.5)
    gateway.kill()
    raise RuntimeError("gateway did not start")


def start_worker(question: str) -> tuple[subprocess.Popen, str]:
    worker = subprocess.Popen(
        [sys.executable, "main.py", question],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    session_id = re.search(r"session (\S+)", worker.stdout.readline()).group(1)
    return worker, session_id


def is_final(event: dict) -> bool:
    return event["type"] == "model_reply" and event["payload"]["stop_reason"] == "end_turn"


def read_until_dropped(session_id: str, viewer: Viewer) -> bool:
    """Reads one connection until a random drop or the final event. Returns True once the final event arrives."""
    headers = {"Last-Event-ID": str(viewer.received[-1]["seq"])} if viewer.received else {}
    will_drop = viewer.reconnects < MAX_DROPS_PER_VIEWER
    drop_after_events = viewer.rng.randint(1, 3)
    # A short read timeout cuts the connection mid-wait, while no event is in flight.
    read_timeout = viewer.rng.uniform(0.3, 2.0) if will_drop else None
    events_this_connection = 0
    try:
        with httpx.stream(
            "GET",
            f"{GATEWAY_URL}/sessions/{session_id}/events",
            headers=headers,
            timeout=httpx.Timeout(10, read=read_timeout),
        ) as response:
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line.removeprefix("data: "))
                viewer.received.append(event)
                if is_final(event):
                    return True
                events_this_connection += 1
                if will_drop and events_this_connection >= drop_after_events:
                    return False
    except httpx.ReadTimeout:
        return False
    return False


def watch_session(session_id: str, viewer: Viewer) -> None:
    deadline = time.time() + VIEWER_DEADLINE_SECONDS
    while not read_until_dropped(session_id, viewer):
        if time.time() > deadline:
            viewer.timed_out = True
            return
        viewer.reconnects += 1


def check_viewer(viewer: Viewer, stored: list[dict]) -> list[str]:
    if viewer.timed_out:
        return [f"viewer timed out after {len(viewer.received)} events"]
    received_seqs = [event["seq"] for event in viewer.received]
    stored_seqs = [event["seq"] for event in stored]
    if received_seqs != stored_seqs:
        return [f"viewer got seqs {received_seqs}, table has {stored_seqs}"]
    if [event["payload"] for event in viewer.received] != [event["payload"] for event in stored]:
        return ["viewer got payloads that differ from the table"]
    return []


def run_session(task: dict, viewer_count: int, seed: int) -> SessionOutcome:
    worker, session_id = start_worker(task["question"])
    viewers = [Viewer(random.Random(seed * 100 + index)) for index in range(viewer_count)]
    threads = [threading.Thread(target=watch_session, args=(session_id, viewer)) for viewer in viewers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    worker.wait()
    with open_event_log("live-viewing-eval") as event_log:
        stored = event_log.read_events(session_id)
    problems = [problem for viewer in viewers for problem in check_viewer(viewer, stored)]
    reconnects = sum(viewer.reconnects for viewer in viewers)
    return SessionOutcome(task["id"], session_id, problems, reconnects, len(stored))


def print_outcome(outcome: SessionOutcome) -> None:
    status = "FAIL" if outcome.problems else "PASS"
    print(f"{status} {outcome.task_id:<20} {outcome.session_id[:8]}  {outcome.event_count} events, {outcome.reconnects} reconnects")
    for problem in outcome.problems:
        print(f"    {problem}")


def main() -> None:
    args = parse_args()
    tasks = json.loads(DATASET_PATH.read_text())
    gateway = start_gateway()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_session, tasks[i % len(tasks)], args.viewers, args.seed + i) for i in range(args.sessions)]
            outcomes = []
            for job in jobs:
                outcome = job.result()
                print_outcome(outcome)
                outcomes.append(outcome)
    finally:
        gateway.terminate()
    passed = sum(not outcome.problems for outcome in outcomes)
    reconnects = sum(outcome.reconnects for outcome in outcomes)
    print(f"\n{passed}/{len(outcomes)} sessions: every viewer got every event exactly once, in order ({reconnects} reconnects)")


if __name__ == "__main__":
    main()
