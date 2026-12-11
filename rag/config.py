import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # reads .env from the current folder


@dataclass(frozen=True)
class Settings:
    database_url: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing setting {name}. Add it to your .env file.")
    return value


def load_settings() -> Settings:
    return Settings(
        database_url=_require("DATABASE_URL"),
        llm_api_key=_require("LLM_API_KEY"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/"),
        llm_model=_require("LLM_MODEL"),
    )