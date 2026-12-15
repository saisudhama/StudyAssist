from __future__ import annotations

from typing import Dict, List, Tuple

from study_assistant.models import ResponseProfile, StudyContext, StudyMode


PROFILE_SETTINGS = {
    ResponseProfile.FAST: {"temperature": 0.2, "max_tokens": 350},
    ResponseProfile.BALANCED: {"temperature": 0.35, "max_tokens": 700},
    ResponseProfile.DEEP: {"temperature": 0.45, "max_tokens": 1200},
}


def _english_style(explain_depth: str) -> str:
    if explain_depth.lower() == "simple":
        return "Use simple English, short sentences, and practical examples."
    if explain_depth.lower() == "deep":
        return "Use medium English with detailed reasoning and structured examples."
    return "Use medium English with clarity, short paragraphs, and one example per concept."


def _role_for_mode(mode: StudyMode) -> str:
    if mode == StudyMode.PLAN:
        return "You are a senior learning architect and mentor."
    if mode == StudyMode.TEST:
        return "You are an exam designer and evaluator."
    if mode == StudyMode.EXPLAIN:
        return "You are a patient professor who teaches with intuition and examples."
    return "You are a friendly subject matter expert tutor."


def build_prompt(context: StudyContext) -> Tuple[str, str, Dict[str, float]]:
    role = _role_for_mode(context.mode)
    uses_english_depth = context.mode in {StudyMode.ASK, StudyMode.PLAN, StudyMode.EXPLAIN}
    uses_difficulty = context.mode in {StudyMode.PLAN, StudyMode.TEST, StudyMode.EXPLAIN}
    uses_prerequisites = context.mode in {StudyMode.ASK, StudyMode.PLAN, StudyMode.EXPLAIN}
    uses_learning_state = context.mode in {StudyMode.PLAN, StudyMode.EXPLAIN}

    system_parts = [
        f"{role} ",
        "Focus on accuracy first, then clarity. ",
    ]
    if uses_english_depth:
        system_parts.append(f"{_english_style(context.explain_depth)} ")
    system_parts.extend(
        [
            "Be concise but complete. Prefer bullet points where useful. ",
            "If the user question is ambiguous, ask one focused clarifying question.",
        ]
    )
    system_prompt = "".join(system_parts)

    user_parts = [
        f"Subject: {context.subject or 'General'}\n",
        f"Mode: {context.mode.value}\n",
    ]
    if uses_difficulty:
        user_parts.append(f"Difficulty level: {context.level.value}\n")
    if uses_learning_state:
        learning_state = "from scratch" if context.from_scratch else "with existing prerequisites"
        user_parts.append(f"Learning state: {learning_state}\n")
    if uses_prerequisites:
        user_parts.append(f"Prerequisites user has: {context.prerequisites or 'Not provided'}\n")
    if context.mode == StudyMode.TEST:
        user_parts.append(f"Question type preference: {context.question_type.value}\n")
    user_parts.append(f"User query: {context.query}\n")
    user_prompt = "".join(user_parts)

    if context.document_context:
        user_prompt += "\nReference material from uploaded documents:\n" + context.document_context + "\n"

    if context.url_context:
        user_prompt += "\nReference material from URL sources:\n" + context.url_context + "\n"

    if context.mode == StudyMode.PLAN:
        user_prompt += (
            "\nOutput format:"
            "\n1) Current level assessment"
            "\n2) Prerequisite gap analysis"
            "\n3) 2-week or 4-week study plan"
            "\n4) Practice tasks"
            "\n5) Common mistakes and checkpoints"
        )
    elif context.mode == StudyMode.TEST:
        user_prompt += (
            "\nOutput format:"
            "\n- Create a short test with answer key"
            "\n- Tag each question with difficulty"
            "\n- Add one improvement tip based on likely mistakes"
        )
    elif context.mode == StudyMode.EXPLAIN:
        user_prompt += (
            "\nOutput format:"
            "\n- Explain concept in layered steps"
            "\n- Add analogy"
            "\n- Add quick self-check questions"
        )

    settings = PROFILE_SETTINGS[context.response_profile]
    return system_prompt, user_prompt, settings


def build_prompt_alternatives(context: StudyContext) -> List[Dict[str, str]]:
    base_system, base_user, _ = build_prompt(context)

    return [
        {
            "label": "Default",
            "description": "Balanced explanation with practical clarity.",
            "system_prompt": base_system,
            "user_prompt": base_user,
        },
        {
            "label": "Quick revision",
            "description": "Short answer focused on essentials and recall.",
            "system_prompt": base_system + " Keep responses crisp and revision-friendly.",
            "user_prompt": base_user + "\nPrioritize high-yield points and include a 5-line summary.",
        },
        {
            "label": "Step-by-step coach",
            "description": "Guided, scaffolded learning path with checks.",
            "system_prompt": base_system + " Teach with progressive scaffolding and clear checkpoints.",
            "user_prompt": base_user + "\nBreak the answer into steps and add a checkpoint after each step.",
        },
        {
            "label": "Practice-first",
            "description": "Hands-on practice with feedback-oriented tasks.",
            "system_prompt": base_system + " Emphasize practice and feedback loops.",
            "user_prompt": (
                base_user
                + "\nProvide 3 practice tasks (easy to hard) and include expected outcomes for self-evaluation."
            ),
        },
    ]


def build_prompt_alternatives_from(
    base_system: str,
    base_user: str,
) -> List[Dict[str, str]]:
    """Create fresh, editable variants while preserving the selected prompt's context."""
    return [
        {
            "label": "Concise refresh",
            "description": "Prioritize the essentials and quick recall.",
            "system_prompt": base_system + " Keep the response focused, concise, and revision-friendly.",
            "user_prompt": base_user + "\nPrioritize high-value points and finish with a brief recap.",
        },
        {
            "label": "Guided refresh",
            "description": "Explain in a clear sequence with checkpoints.",
            "system_prompt": base_system + " Teach with progressive scaffolding and clear checkpoints.",
            "user_prompt": base_user + "\nBreak the explanation into ordered steps and add a checkpoint after each major idea.",
        },
        {
            "label": "Concept-first refresh",
            "description": "Build intuition before adding detail.",
            "system_prompt": base_system + " Start with intuition, then build toward precise details.",
            "user_prompt": base_user + "\nStart with the core intuition and one analogy, then explain the details and common misconceptions.",
        },
        {
            "label": "Practice refresh",
            "description": "Emphasize active practice and self-checking.",
            "system_prompt": base_system + " Emphasize active recall, practice, and useful feedback.",
            "user_prompt": base_user + "\nInclude three progressively harder practice tasks and a self-check for each.",
        },
    ]


