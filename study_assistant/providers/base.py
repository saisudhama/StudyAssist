from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from study_assistant.models import ModelInfo, UsageInfo


class BaseProvider(ABC):
    name: str

    @abstractmethod
    def list_models(self) -> List[ModelInfo]:
        raise NotImplementedError

    @abstractmethod
    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Tuple[str, UsageInfo, Dict[str, object]]:
        raise NotImplementedError

