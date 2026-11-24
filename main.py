from llm import call_model


def main():
    reply = call_model(
        messages=[{"role": "user", "content": "In one sentence, what is capex?"}],
        system="You are a concise research assistant.",
        tools=[],
    )
    for block in reply.message.content:
        if block.type == "text":
            print(block.text)
    usage = reply.message.usage
    print(f"tokens in={usage.input_tokens} out={usage.output_tokens}  cost=${reply.cost_usd:.5f}  {reply.latency_s:.1f}s")


if __name__ == "__main__":
    main()
