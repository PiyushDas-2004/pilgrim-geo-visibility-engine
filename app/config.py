"""Settings from environment variables (a local .env is read for development)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


if os.environ.get("APP_ENV") != "test":
    _load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///local.db"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_fallback_models: str = field(default_factory=lambda: _env("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "gemini-embedding-001"))
    # Second measured model: the full Gemini 3.5 Flash (bigger than Flash-Lite, answers differently).
    flash_model: str = field(default_factory=lambda: _env("FLASH_MODEL", "gemini-3.5-flash"))
    # Gemma 4 31B (open model family) is supported but off by default: on 20 Dec it returned
    # 503 "high demand" on every attempt. Set MEASURE_GEMMA=1 to include it.
    gemma_model: str = field(default_factory=lambda: _env("GEMMA_MODEL", "gemma-4-31b-it"))
    measure_gemma: bool = field(default_factory=lambda: _env("MEASURE_GEMMA", "0") == "1")
    # Local development: run extraction, labels and drafts on Ollama to save the free Gemini quota.
    # Share of voice always uses the named cloud models, so its numbers mean the same everywhere.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "gemma4:e4b"))
    serper_api_key: str = field(default_factory=lambda: _env("SERPER_API_KEY"))
    youtube_api_key: str = field(default_factory=lambda: _env("YOUTUBE_API_KEY"))
    run_secret: str = field(default_factory=lambda: _env("RUN_SECRET"))
    public_base_url: str = field(default_factory=lambda: _env("PUBLIC_BASE_URL", "http://localhost:8000"))
    # Budgets per run (free tiers): keep every run inside them.
    serper_queries_per_run: int = field(default_factory=lambda: int(_env("SERPER_QUERIES_PER_RUN", "24")))
    youtube_videos_per_run: int = field(default_factory=lambda: int(_env("YOUTUBE_VIDEOS_PER_RUN", "12")))
    gemini_samples: int = field(default_factory=lambda: int(_env("GEMINI_SAMPLES", "3")))
    gemma_samples: int = field(default_factory=lambda: int(_env("GEMMA_SAMPLES", "2")))
    flash_samples: int = field(default_factory=lambda: int(_env("FLASH_SAMPLES", "2")))
    grounded_samples: int = field(default_factory=lambda: int(_env("GROUNDED_SAMPLES", "1")))


settings = Settings()
