"""Settings, read once from the .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    pharmacist_chat_id: int | None
    llm_model: str
    embedding_model: str
    products_file: Path
    routines_file: Path | None  # None = no instructions file
    storage_dir: Path
    currency: str
    reminder_hours: float


API_KEYS = {"google_genai": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}


def missing_keys(settings: Settings, telegram: bool) -> list[str]:
    """Names of the .env values that still have to be filled in."""
    missing = []
    key = API_KEYS.get(settings.llm_model.split(":")[0])
    if key and not os.getenv(key, "").strip():
        missing.append(key)
    if telegram and not settings.telegram_token:
        missing.append("TELEGRAM_BOT_TOKEN")
    return missing


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")

    def get(name: str, default: str = "") -> str:
        # An empty line in .env ("NAME=") counts as "not set".
        return os.getenv(name, "").strip() or default

    pharmacist = get("PHARMACIST_CHAT_ID")
    routines = get("ROUTINES_FILE")
    return Settings(
        telegram_token=get("TELEGRAM_BOT_TOKEN"),
        pharmacist_chat_id=int(pharmacist) if pharmacist else None,
        llm_model=get("LLM_MODEL", "google_genai:gemini-3.5-flash-lite"),
        embedding_model=get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
        products_file=ROOT / get("PRODUCTS_FILE", "data/products_sample.csv"),
        routines_file=ROOT / routines if routines else None,
        storage_dir=ROOT / "storage",
        currency=get("CURRENCY", "جنيه"),
        reminder_hours=float(get("REMINDER_HOURS", "5")),
    )
