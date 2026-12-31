"""Chat with the assistant in the terminal, without Telegram.

Run with: python -m pharmacy_bot.chat
"""

import sys

from .assistant import AssistantUnavailable, build_assistant
from .catalog import CatalogError
from .config import load_settings, missing_keys

TERMINAL_CHAT_ID = 0


def main() -> None:
    settings = load_settings()
    if missing := missing_keys(settings, telegram=False):
        sys.exit(f"Fill in these values in the .env file first: {', '.join(missing)}")
    try:
        assistant = build_assistant(settings)
    except CatalogError as error:
        sys.exit(str(error))

    assistant.forget(TERMINAL_CHAT_ID)
    print("Write a question in Arabic. An empty line ends the chat.")
    while text := input("\n> ").strip():
        try:
            reply = assistant.reply(TERMINAL_CHAT_ID, text)
        except AssistantUnavailable as error:
            print(f"The model call failed: {error.__cause__!r}")
            continue
        print(f"[{reply.kind}] {reply.text}")
        if reply.question_id:
            # There is no Telegram chat to answer, so keep it out of the pharmacist's list.
            assistant.questions.set_status(reply.question_id, "undeliverable")


if __name__ == "__main__":
    main()
