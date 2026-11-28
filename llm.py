import os
import time
from dataclasses import dataclass, field

import anthropic
from anthropic.types import Message
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Provider:
    base_url: str | None
    api_key_variable: str
    model: str
    fallback_model: str
    extra_options: dict = field(default_factory=dict)


PROVIDERS = {
    "anthropic": Provider(
        base_url=None,
        api_key_variable="ANTHROPIC_API_KEY",
        model="claude-sonnet-5-5",
        fallback_model="claude-sonnet-5",
        extra_options={"output_config": {"effort": "medium"}},
    ),
    "openrouter": Provider(
        base_url="https://openrouter.ai/api",
        api_key_variable="OPENROUTER_API_KEY",
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        fallback_model="nvidia/nemotron-3.5-super-vl:free",
    ),
}

FREE_PRICE = {"input": 0.0, "output": 0.0, "cache_read": 0.0, "cache_write": 0.0}

# USD per million tokens.
PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write": 2.50},
    "nvidia/nemotron-3-ultra-550b-a55b:free": FREE_PRICE,
    "nvidia/nemotron-3.5-super-vl:free": FREE_PRICE,
}


def load_provider() -> Provider:
    name = os.environ.get("MODEL_PROVIDER", "anthropic")
    if name not in PROVIDERS:
        raise ValueError(f"MODEL_PROVIDER must be one of {sorted(PROVIDERS)}, got {name!r}")
    return PROVIDERS[name]


PROVIDER = load_provider()
client = anthropic.Anthropic(base_url=PROVIDER.base_url, api_key=os.environ[PROVIDER.api_key_variable])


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
    reply = send_request(messages, system, tools, PROVIDER.model)
    if reply.message.stop_reason != "refusal":
        return reply
    print(f"  refused by {PROVIDER.model}, retrying on {PROVIDER.fallback_model}")
    fallback_reply = send_request(messages, system, tools, PROVIDER.fallback_model)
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
        **PROVIDER.extra_options,
    )
    latency_s = time.perf_counter() - started
    return ModelReply(message, calculate_cost(model, message.usage), latency_s)
