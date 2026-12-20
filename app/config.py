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
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile"))
    serper_api_key: str = field(default_factory=lambda: _env("SERPER_API_KEY"))
    youtube_api_key: str = field(default_factory=lambda: _env("YOUTUBE_API_KEY"))
    run_secret: str = field(default_factory=lambda: _env("RUN_SECRET"))
    public_base_url: str = field(default_factory=lambda: _env("PUBLIC_BASE_URL", "http://localhost:8000"))
    # Budgets per run (free tiers): keep every run inside them.
    serper_queries_per_run: int = field(default_factory=lambda: int(_env("SERPER_QUERIES_PER_RUN", "24")))
    youtube_videos_per_run: int = field(default_factory=lambda: int(_env("YOUTUBE_VIDEOS_PER_RUN", "12")))
    gemini_samples: int = field(default_factory=lambda: int(_env("GEMINI_SAMPLES", "3")))
    groq_samples: int = field(default_factory=lambda: int(_env("GROQ_SAMPLES", "2")))
    grounded_samples: int = field(default_factory=lambda: int(_env("GROUNDED_SAMPLES", "1")))


settings = Settings()
