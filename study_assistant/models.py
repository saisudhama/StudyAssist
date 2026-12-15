from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class StudyMode(str, Enum):
    ASK = "Ask"
    PLAN = "Plan"
    TEST = "Test"
    EXPLAIN = "Explain"


class QuestionType(str, Enum):
    MULTIPLE_CHOICE = "Multiple Choice"
    SINGLE_CORRECT = "Single Correct"
    FILL_IN_BLANK = "Fill In The Blank"
    PROBLEM_SOLVING = "Problem Solving"


class DifficultyLevel(str, Enum):
    BASIC = "Basic"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"


class ResponseProfile(str, Enum):
    FAST = "Fast"
    BALANCED = "Balanced"
    DEEP = "Deep"


@dataclass
class StudyContext:
    subject: str
    mode: StudyMode
    query: str
    prerequisites: str = ""
    level: DifficultyLevel = DifficultyLevel.BASIC
    question_type: QuestionType = QuestionType.MULTIPLE_CHOICE
    response_profile: ResponseProfile = ResponseProfile.BALANCED
    from_scratch: bool = True
    explain_depth: str = "medium"
    document_context: str = ""
    url_context: str = ""


@dataclass
class ModelInfo:
    provider: str
    model_id: str
    display_name: str
    context_window: Optional[int] = None


@dataclass
class UsageInfo:
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


@dataclass
class QuotaInfo:
    model_id: str
    used_tokens: int
    budget_tokens: int

    @property
    def remaining_tokens(self) -> int:
        return max(self.budget_tokens - self.used_tokens, 0)

