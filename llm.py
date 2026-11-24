import time
from dataclasses import dataclass

import anthropic
from anthropic.types import Message
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-5-5"
FALLBACK_MODEL = "claude-sonnet-5"

PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write": 2.50},
}

client = anthropic.Anthropic()


@dataclass
class ModelReply:
    message: Message
    cost_usd: float
    latency_s: float


def calculate_cost(model: str, usage) -> float:
    price = PRICES[model]
    tokens = {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read": usage.cache_read_input_tokens or 0,
        "cache_write": usage.cache_creation_input_tokens or 0,
    }
    return sum(tokens[kind] * price[kind] for kind in tokens) / 1_000_000


def call_model(messages: list, system: str, tools: list) -> ModelReply:
    reply = send_request(messages, system, tools, MODEL)
    if reply.message.stop_reason != "refusal":
        return reply
    print(f"  refused by {MODEL}, retrying on {FALLBACK_MODEL}")
    fallback_reply = send_request(messages, system, tools, FALLBACK_MODEL)
    fallback_reply.cost_usd += reply.cost_usd
    return fallback_reply


def send_request(messages: list, system: str, tools: list, model: str) -> ModelReply:
    started = time.perf_counter()
    message = client.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=messages,
        tools=tools,
        output_config={"effort": "medium"},
    )
    latency_s = time.perf_counter() - started
    return ModelReply(message, calculate_cost(model, message.usage), latency_s)
