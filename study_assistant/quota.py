from __future__ import annotations

from typing import Dict

from study_assistant.models import QuotaInfo, UsageInfo


def update_usage(
    usage_state: Dict[str, int],
    model_id: str,
    usage: UsageInfo,
) -> Dict[str, int]:
    if usage.total_tokens is None:
        return usage_state

    total = usage_state.get(model_id, 0) + usage.total_tokens
    usage_state[model_id] = total
    return usage_state


def build_quota(model_id: str, used_tokens: int, budget_tokens: int) -> QuotaInfo:
    return QuotaInfo(model_id=model_id, used_tokens=used_tokens, budget_tokens=budget_tokens)

