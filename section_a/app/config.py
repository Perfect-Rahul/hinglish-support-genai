"""Runtime settings, read from the environment (and section_a/.env if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # optional: python-dotenv
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def _abs(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (Path.cwd() / path).resolve())


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    data_db: str
    docs_dir: str
    max_llm_calls: int = 10
    tool_retries: int = 2          # extra attempts after the first failure
    tool_timeout_s: float = 20.0
    llm_timeout_s: float = 120.0
    temperature: float = 0.0


def load_settings() -> Settings:
    return Settings(
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY") or "not-needed",
        llm_model=os.environ.get("LLM_MODEL", "llama3.2:3b"),
        data_db=_abs(os.environ.get("DATA_DB") or str(ROOT / "data" / "saathi_mart.db")),
        docs_dir=_abs(os.environ.get("DOCS_DIR") or str(ROOT / "data" / "docs")),
        max_llm_calls=int(os.environ.get("MAX_LLM_CALLS", "10")),
        tool_retries=int(os.environ.get("TOOL_RETRIES", "2")),
        llm_timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "120")),
    )
