import sys

from loop import run_agent

DEFAULT_QUESTION = (
    "A company's data center revenue went from $47.5B to $115.2B in one year. "
    "What is the growth in percent, and how much is 17% of the new figure?"
)


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    result = run_agent(question)
    print(f"\n{result.answer}\n")
    print(f"total: {result.steps} steps, ${result.cost_usd:.4f}")


if __name__ == "__main__":
    main()
