import os

from openai import OpenAI

from dotenv import load_dotenv


load_dotenv()

MODEL = "openai/gpt-4o-mini"
TURNS = 3
TEMPERATURE = 0.7
MODES = {"PRECISE": 0.2, "NORMAL": 0.5, "FRIENDLY": 0.8}
INPUT_TO_MODES = {0: "PRECISE", 1: "NORMAL", 2: "FRIENDLY"}

conversations = []

client = OpenAI(
    base_url=os.getenv("LITELLM_BASE_URL"), api_key=os.getenv("LITELLM_API_KEY")
)


def get_temperature_from_mode(mode):
    return MODES.get(mode)


def get_context_aware_conversation(prompt, system):
    messages = [
        {"role": "system", "content": system},
    ]

    messages.extend(conversations)
    messages.append({"role": "user", "content": prompt})

    return messages


def ask(
    prompt,
    system="You are a assistant that analyse the previous conversation and reply to current prompts",
    mode="NORMAL",
    model=MODEL,
):
    result = client.chat.completions.create(
        model=model,
        temperature=get_temperature_from_mode(mode),
        messages=get_context_aware_conversation(prompt, system),
    )

    model_reply = result.choices[0].message.content

    conversations.extend(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": model_reply},
        ]
    )

    return model_reply, (result.usage.prompt_tokens, result.usage.completion_tokens)


def main():

    current_turn = 1
    total_input_token_usage = 0
    total_output_token_usage = 0

    selected_mode = INPUT_TO_MODES.get(
        int(input("Chat Modes:\nPrecise(0)\nNormal(1)\nFriendly(2)\nEnter mode\n>>"))
    )

    while current_turn <= TURNS:
        prompt = input("Prompt\n>>")

        reply, usage_tokens = ask(prompt, mode=selected_mode)

        total_input_token_usage += usage_tokens[0]
        total_output_token_usage += usage_tokens[1]

        print("Assistant: ", reply)

        print("-" * 100)
        print(f"Input token {usage_tokens[0]}, Output token {usage_tokens[1]}")
        print("-" * 100)

        current_turn += 1

    print("Total input token: ", total_input_token_usage)
    print("Total output token: ", total_output_token_usage)
    print("-" * 100)


main()
