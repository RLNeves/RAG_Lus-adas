"""Configuration read from the environment (and the local .env file, if present).

Defaults match .env.example. The .env file never goes to git.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
POEM_PATH = REPO_ROOT / "data" / "os-lusiadas.txt"
CHROMA_DIR = REPO_ROOT / ".chroma"

INDEX_COMMAND = "uv run python -m lusiadas.index"


@dataclass(frozen=True)
class Config:
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    embedding_model: str = "bge-m3"
    chroma_dir: Path = CHROMA_DIR


def load_config() -> Config:
    load_dotenv(REPO_ROOT / ".env")
    defaults = Config()
    return Config(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or defaults.ollama_base_url,
        ollama_model=os.getenv("OLLAMA_MODEL") or defaults.ollama_model,
        embedding_model=os.getenv("EMBEDDING_MODEL") or defaults.embedding_model,
    )
