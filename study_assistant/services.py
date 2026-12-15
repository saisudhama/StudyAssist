from __future__ import annotations

from typing import Dict

from study_assistant.models import StudyContext
from study_assistant.prompt_builder import build_prompt, build_prompt_alternatives


def build_request_payload(context: StudyContext) -> Dict[str, object]:
    system_prompt, user_prompt, model_settings = build_prompt(context)
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": model_settings["temperature"],
        "max_tokens": model_settings["max_tokens"],
        "prompt_alternatives": build_prompt_alternatives(context),
    }

