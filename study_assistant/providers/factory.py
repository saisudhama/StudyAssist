from __future__ import annotations

from typing import Dict

from study_assistant.config import AppConfig, model_catalog
from study_assistant.providers.base import BaseProvider
from study_assistant.providers.github_models import GitHubModelsProvider
from study_assistant.providers.placeholder import PlaceholderProvider


def get_provider(provider_name: str, config: AppConfig) -> BaseProvider:
    provider_name = provider_name.lower().strip()
    if provider_name == "github":
        return GitHubModelsProvider(config=config)

    return PlaceholderProvider(
        provider_name=provider_name,
        models=model_catalog().get(provider_name, []),
    )


def provider_names() -> Dict[str, str]:
    return {
        "github": "GitHub Models (PAT)",
        "openai": "OpenAI (future)",
        "anthropic": "Claude/Anthropic (future)",
        "google": "Gemini/Google (future)",
    }

