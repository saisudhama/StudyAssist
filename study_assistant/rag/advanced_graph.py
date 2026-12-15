from __future__ import annotations

from typing import Dict


def langgraph_available() -> bool:
    try:
        import langgraph  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


def langsmith_available() -> bool:
    try:
        import langsmith  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


def advanced_status() -> Dict[str, bool]:
    return {
        "langgraph": langgraph_available(),
        "langsmith": langsmith_available(),
    }

