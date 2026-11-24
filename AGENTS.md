# AGENTS.md

Instructions for any coding agent working in this repo.

## Project

- The project is **multiplai**: a runtime for multiplayer agent sessions, built phase by phase (P0 to P8).
- The spec is a local file (`*Spec.md`). It is gitignored: never commit it or quote it into committed files. Its "Bullpen" name is outdated; always say multiplai.
- The main goal is learning. Every concept is built by hand once, so prefer plain code the owner can explain line by line over frameworks or clever shortcuts.

## Working with the owner

- Build in small steps. Each step runs and is tested before the next one starts.
- Do only what was asked. If a reply like "yes" could cover more than one thing, confirm which before building. Never add a feature that was not asked for.
- When a request is unclear, ask one short question with a recommended default.
- Explain new terms in plain words, including why the thing exists. Keep answers short.
- Prefer free tools and services. Mention any cost before running something that spends money (model calls, evals).

## Code

- Function names start with a verb and say what the function does: `calculate_cost`, `extract_text`, not `cost_of` or `readable_text`.
- Names describe purpose, not internals. Put handling like retries inside the function and keep the plain name: `call_model`, not `call_model_retrying_refusal`.
- Use stable Anthropic API endpoints, not beta features. Control behavior in our own code: for example, the refusal retry on a second model lives in `call_model`, not in a server-side beta option.
- Comments only explain a non-obvious why.

## Tools pattern

Each tool in `tools/` has:

1. A Pydantic input model, which becomes the JSON schema the model sees.
2. A `*_TOOL` dict: `name`, `description` (written for the model), `input_schema`.
3. A `run_*(tool_input: dict) -> str` function. Failures return text starting with `error:` so the model can recover; they never raise.
4. Text from the web is wrapped with `wrap_as_data` from `tools/untrusted.py`, so the model treats it as data, never instructions.
5. Tests in `tests/` that use fakes (for example `httpx.MockTransport` or a fake search function) and never touch the network.

Register new tools in `TOOL_DEFINITIONS` and `TOOL_RUNNERS` in `loop.py`.

## Commands

- Run the agent: `uv run main.py "question"`
- Unit tests: `uv run pytest`
- P0 eval (real API calls, about $0.30): `PYTHONPATH=. uv run python evals/suites/p0_tool_use.py`. The gate is 18 of 20.

## Git

- Commit only when asked. The owner reviews changes first.
- One-line commit messages: a capitalized imperative verb, then a clear description. No `feat:` prefixes, no body, no `Co-Authored-By`.
- Keep unrelated changes in separate commits.
- Never commit `.env` or the spec.
