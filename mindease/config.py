"""Central configuration. Every setting can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Data and model paths
    dataset_path: Path = field(
        default_factory=lambda: Path(_env("MINDEASE_DATASET", str(ROOT_DIR / "data" / "emotions_dataset.json")))
    )
    adapter_path: Path = field(
        default_factory=lambda: Path(
            _env("MINDEASE_ADAPTER", str(ROOT_DIR / "models" / "falcon7b-lora-adapter-v3"))
        )
    )
    cache_dir: Path = field(default_factory=lambda: Path(_env("MINDEASE_CACHE", str(ROOT_DIR / ".cache"))))

    # Retrieval: "auto" tries MiniLM and falls back to TF-IDF; or force "minilm" / "tfidf"
    embedder: str = field(default_factory=lambda: _env("MINDEASE_EMBEDDER", "auto").lower())
    minilm_model: str = field(default_factory=lambda: _env("MINDEASE_MINILM", "sentence-transformers/all-MiniLM-L6-v2"))
    minilm_threshold: float = field(default_factory=lambda: float(_env("MINDEASE_MINILM_THRESHOLD", "0.50")))
    tfidf_threshold: float = field(default_factory=lambda: float(_env("MINDEASE_TFIDF_THRESHOLD", "0.30")))

    # Generative fallback: "off" (default) or "falcon" (needs an NVIDIA GPU)
    llm: str = field(default_factory=lambda: _env("MINDEASE_LLM", "off").lower())
    base_model: str = field(default_factory=lambda: _env("MINDEASE_BASE_MODEL", "tiiuae/falcon-7b-instruct"))
    max_new_tokens: int = field(default_factory=lambda: int(_env("MINDEASE_MAX_NEW_TOKENS", "120")))


def get_settings() -> Settings:
    return Settings()
