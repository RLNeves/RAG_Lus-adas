"""Configuration read from the environment (and the local .env file, if present).

Defaults match .env.example. The .env file never goes to git.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
POEM_PATH = REPO_ROOT / "data" / "os-lusiadas.txt"
CHROMA_DIR = REPO_ROOT / ".chroma"

INDEX_COMMAND = "uv run python -m lusiadas.index"

PROVIDERS = ("claude", "ollama")
"""Who can write the answers: Claude (Anthropic API) or the local model (Ollama)."""


@dataclass(frozen=True)
class Config:
    llm_provider: str = "claude"
    """Default provider for the answers; the page can change it per question."""
    claude_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str | None = field(default=None, repr=False)
    """Only ever read from the environment. Never logged nor shown."""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    embedding_model: str = "bge-m3"
    chroma_dir: Path = CHROMA_DIR


def load_config() -> Config:
    load_dotenv(REPO_ROOT / ".env")
    defaults = Config()
    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    return Config(
        llm_provider=provider if provider in PROVIDERS else defaults.llm_provider,
        claude_model=os.getenv("CLAUDE_MODEL") or defaults.claude_model,
        anthropic_api_key=(os.getenv("ANTHROPIC_API_KEY") or "").strip() or None,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or defaults.ollama_base_url,
        ollama_model=os.getenv("OLLAMA_MODEL") or defaults.ollama_model,
        embedding_model=os.getenv("EMBEDDING_MODEL") or defaults.embedding_model,
    )
