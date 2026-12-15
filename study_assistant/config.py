from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()


@dataclass
class AppConfig:
    default_provider: str = field(default_factory=lambda: os.getenv("DEFAULT_PROVIDER", "github"))
    default_model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "gpt-4o-mini"))
    # Prefer the Copilot token variable; keep GITHUB_PAT for compatibility.
    github_pat: str = field(default_factory=lambda: os.getenv("COPILOT_GITHUB_TOKEN", os.getenv("GITHUB_PAT", "")))
    default_budget_tokens: int = field(default_factory=lambda: int(os.getenv("DEFAULT_BUDGET_TOKENS", "50000")))


def model_catalog() -> Dict[str, List[str]]:
    """Catalog is intentionally editable and can be extended with more providers later."""
    return {
        "github": [
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "gpt-4.1",
        ],
        "openai": [
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "o4-mini",
        ],
        "anthropic": [
            "claude-3-5-sonnet-latest",
            "claude-3-5-haiku-latest",
        ],
        "google": [
            "gemini-2.0-flash",
            "gemini-1.5-pro",
        ],
    }

