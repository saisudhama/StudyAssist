from __future__ import annotations

from typing import Dict, List, Tuple

from study_assistant.models import ModelInfo, UsageInfo
from study_assistant.providers.base import BaseProvider


class PlaceholderProvider(BaseProvider):
    def __init__(self, provider_name: str, models: List[str]) -> None:
        self.name = provider_name
        self._models = models

    def list_models(self) -> List[ModelInfo]:
        return [
            ModelInfo(provider=self.name, model_id=model_id, display_name=model_id)
            for model_id in self._models
        ]

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Tuple[str, UsageInfo, Dict[str, object]]:
        note = (
            f"Provider '{self.name}' is not configured in this build. "
            "Use GitHub provider now, and later add this provider implementation "
            "in study_assistant/providers/."
        )
        usage = UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        debug = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return note, usage, debug

