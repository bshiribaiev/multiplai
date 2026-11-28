import argparse
import uuid

from checkpointer import open_checkpointer
from events import open_event_log
from leases import create_worker_id, hold_lease
from graph import resume_session, start_session
from loop import AgentResult

DEFAULT_QUESTION = (
    "A company's data center revenue went from $47.5B to $115.2B in one year. "
    "What is the growth in percent, and how much is 17% of the new figure?"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the multiplai research agent.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--resume", metavar="SESSION_ID", help="continue a saved session from its last checkpoint")
    return parser.parse_args()


def print_result(result: AgentResult) -> None:
    print(f"\n{result.answer}\n")
    print(f"total: {result.steps} steps, ${result.cost_usd:.4f}, {result.compactions} compactions")


def main():
    args = parse_args()
    worker_id = create_worker_id()
    with open_checkpointer() as checkpointer, open_event_log(worker_id) as event_log:
        if args.resume:
            print(f"resuming session {args.resume}")
            with hold_lease(args.resume, worker_id):
                result = resume_session(args.resume, checkpointer, event_log)
        else:
            session_id = str(uuid.uuid4())
            event_log.create_session(session_id)
            print(f"session {session_id}  (resume with: uv run main.py --resume {session_id})")
            with hold_lease(session_id, worker_id):
                result = start_session(session_id, args.question, checkpointer, event_log)
    print_result(result)


if __name__ == "__main__":
    main()
