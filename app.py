from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Tuple

import streamlit as st

from study_assistant.chat_history import (
    append_message,
    create_chat,
    ensure_active_chat,
    history_file_path,
    list_chats,
    load_store,
    save_store,
    set_chat_settings,
)
from study_assistant.config import AppConfig, model_catalog
from study_assistant.models import DifficultyLevel, QuestionType, ResponseProfile, StudyContext, StudyMode
from study_assistant.providers.factory import get_provider, provider_names
from study_assistant.providers.github_models import _get_github_rate_limit
from study_assistant.prompt_builder import build_prompt_alternatives_from
from study_assistant.quota import build_quota, update_usage
from study_assistant.rag.advanced_graph import advanced_status
from study_assistant.rag.document_loader import load_uploaded_files, load_url
from study_assistant.rag.pipeline import RAGPipeline
from study_assistant.services import build_request_payload


SUBJECT_PREREQUISITES = {
    "python": ["Variables and data types", "Functions", "Loops", "OOP basics"],
    "java": ["Variables and types", "Control flow", "OOP basics", "Collections basics"],
    "sql": ["Tables and rows", "SELECT basics", "WHERE and ORDER BY", "Joins basics"],
    "machine learning": ["Python basics", "Statistics basics", "Linear algebra basics", "Data preprocessing"],
    "deep learning": ["Machine learning basics", "Neural network basics", "Python and NumPy", "Gradient descent"],
    "data structures": ["Variables and memory", "Arrays/lists", "Recursion basics", "Time complexity basics"],
    "algorithms": ["Data structures basics", "Big-O notation", "Recursion", "Sorting basics"],
    "web development": ["HTML basics", "CSS basics", "JavaScript basics", "HTTP basics"],
}

MAX_CHAT_CONTEXT_TURNS = 8


def _init_state(config: AppConfig) -> None:
    if "usage_by_model" not in st.session_state:
        st.session_state.usage_by_model = {}
    if "budget_by_model" not in st.session_state:
        st.session_state.budget_by_model = {}
    st.session_state.setdefault("usage_known_by_model", {})
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline()
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "default_budget" not in st.session_state:
        st.session_state.default_budget = config.default_budget_tokens
    st.session_state.setdefault("prompt_payload", None)
    st.session_state.setdefault("prompt_alternatives", [])
    st.session_state.setdefault("prompt_editor_system", "")
    st.session_state.setdefault("prompt_editor_user", "")
    st.session_state.setdefault("prompt_editor_system_study", "")
    st.session_state.setdefault("prompt_editor_user_study", "")
    st.session_state.setdefault("prompt_editor_system_lab", "")
    st.session_state.setdefault("prompt_editor_user_lab", "")
    st.session_state.setdefault("prompt_variant_choice", "Default")
    st.session_state.setdefault("github_rate_limit_checked", False)
    st.session_state.setdefault("chat_history_path", str(history_file_path(os.path.dirname(__file__))))
    if "chat_store" not in st.session_state:
        st.session_state.chat_store = load_store(history_file_path(os.path.dirname(__file__)))
        ensure_active_chat(st.session_state.chat_store)
        save_store(history_file_path(os.path.dirname(__file__)), st.session_state.chat_store)


def _persist_chat_store() -> None:
    save_store(history_file_path(os.path.dirname(__file__)), st.session_state.chat_store)


def _active_chat() -> Dict[str, Any]:
    chat_id = ensure_active_chat(st.session_state.chat_store)
    return st.session_state.chat_store["chats"][chat_id]


def _build_followup_prompt(base_user_prompt: str, followup_text: str, messages: List[Dict[str, Any]]) -> str:
    history_slice = messages[-MAX_CHAT_CONTEXT_TURNS:]
    history_lines: List[str] = []
    for msg in history_slice:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {str(msg.get('content', ''))}")

    history_block = "\n".join(history_lines).strip() or "No prior turns."
    return (
        f"{base_user_prompt}\n\n"
        "Conversation history (most recent turns):\n"
        f"{history_block}\n\n"
        "Continue the same chat and answer this follow-up request:\n"
        f"{followup_text.strip()}"
    )


def _render_chat_sidebar() -> None:
    st.markdown("---")
    st.subheader("Chats")

    if st.button("New chat", key="new_chat"):
        create_chat(st.session_state.chat_store)
        _persist_chat_store()
        st.rerun()

    current_chat_id = ensure_active_chat(st.session_state.chat_store)
    chats = list_chats(st.session_state.chat_store)
    if not chats:
        st.caption("No chats yet.")
        return

    st.caption("Recent")
    for chat in chats:
        chat_id = str(chat.get("id", ""))
        if not chat_id:
            continue
        title = str(chat.get("title", "New chat"))
        label = f"[open] {title}" if chat_id == current_chat_id else title
        if st.button(label, key=f"chat_open_{chat_id}"):
            st.session_state.chat_store["active_chat_id"] = chat_id
            _persist_chat_store()
            st.rerun()


def _render_chat_messages() -> None:
    chat = _active_chat()
    messages = chat.get("messages", [])
    if not messages:
        st.caption("No messages in this chat yet. Send your first prompt to start.")
        return

    for msg in messages:
        role = str(msg.get("role", "assistant"))
        with st.chat_message(role):
            st.write(str(msg.get("content", "")))
            metadata = msg.get("metadata", {})
            if role == "assistant" and isinstance(metadata, dict) and metadata:
                with st.expander("Details", expanded=False):
                    st.json(metadata)


def _model_options(provider: str) -> List[str]:
    if provider == "github":
        return []
    return model_catalog().get(provider, [])


def _suggest_prerequisites(subject: str) -> List[str]:
    normalized = subject.strip().lower()
    if not normalized:
        return []

    for key, values in SUBJECT_PREREQUISITES.items():
        if key in normalized:
            return values
    return ["Basic concepts in this subject", "Terminology", "Core problem-solving steps"]


def _merge_prerequisites(free_text: str, selected_items: List[str]) -> str:
    pieces: List[str] = []
    if free_text.strip():
        pieces.append(free_text.strip())
    if selected_items:
        pieces.append("Suggested prerequisites selected: " + ", ".join(selected_items))
    return "\n".join(pieces).strip()


def _format_model_with_quota(model_id: str) -> str:
    budget = int(st.session_state.budget_by_model.get(model_id, st.session_state.default_budget))
    if not st.session_state.usage_known_by_model.get(model_id, False):
        return f"{model_id}  |  usage not reported / {budget} tok local budget"
    used = int(st.session_state.usage_by_model.get(model_id, 0))
    return f"{model_id}  |  {used} / {budget} tok local budget"


def _render_copilot_account_quota() -> None:
    rate_limit_data = st.session_state.get("github_rate_limit")
    with st.expander("GitHub REST API quota", expanded=False):
        st.caption("This is GitHub REST API request quota, not Copilot model-credit quota.")
        if not isinstance(rate_limit_data, dict) or not rate_limit_data.get("available"):
            message = rate_limit_data.get("message") if isinstance(rate_limit_data, dict) else None
            st.caption(message or "GitHub REST API quota is not available yet.")
        else:
            rate = rate_limit_data.get("rate", {})
            if isinstance(rate, dict):
                limit = rate.get("limit")
                used = rate.get("used")
                remaining = rate.get("remaining")
                reset = rate.get("reset")
                if limit is not None or used is not None or remaining is not None:
                    st.write(
                        f"Used: {used if used is not None else 'unknown'}"
                        f"/{limit if limit is not None else 'unknown'}"
                    )
                    st.write(f"Remaining: {remaining if remaining is not None else 'unknown'}")
                if reset is not None:
                    reset_time = datetime.fromtimestamp(reset, tz=timezone.utc).strftime(
                        "%Y-%m-%d %H:%M:%S UTC"
                    )
                    st.write(f"Resets at: {reset_time}")

            resources = rate_limit_data.get("resources")
            if isinstance(resources, dict) and resources:
                st.write("Resource quotas")
                st.json(resources)

    quota_data = st.session_state.get("copilot_account_quota")
    with st.expander("Copilot account quota", expanded=False):
        st.caption(
            "Provider-reported quota is separate from the app's local token budget and may use requests or credits rather than tokens."
        )
        if not isinstance(quota_data, dict) or not quota_data.get("available"):
            message = quota_data.get("message") if isinstance(quota_data, dict) else None
            st.caption(message or "Copilot account quota is not available yet. It is checked after a Copilot response.")
            return

        if quota_data.get("message"):
            st.caption(str(quota_data["message"]))

        if quota_data.get("plan_tier"):
            st.caption(f"Copilot plan: {quota_data['plan_tier']}")
        if quota_data.get("delegate_warning"):
            st.warning(str(quota_data["delegate_warning"]))

        provider_quotas = quota_data.get("provider_quotas", [])
        for item in provider_quotas:
            unit = str(item.get("unit", "unknown")).replace("_", " ")
            quota_name = str(item.get("quota_id", "Copilot quota"))
            budget = item.get("budget")
            if isinstance(budget, dict) and budget.get("unlimited"):
                st.metric(quota_name, f"Unlimited {unit}")
            elif isinstance(budget, dict) and budget.get("remaining") is not None:
                entitlement = budget.get("entitlement")
                value = f"{budget['remaining']:g} {unit} remaining"
                if entitlement is not None:
                    value += f" of {entitlement:g}"
                st.metric(quota_name, value)
            elif item.get("available_quantity") is not None:
                st.metric(f"{quota_name} available ({unit})", str(item["available_quantity"]))
            else:
                monthly_usage = item.get("monthly_usage")
                if isinstance(monthly_usage, dict) and monthly_usage.get("consumed_quantity") is not None:
                    usage_unit = str(monthly_usage.get("unit", unit)).replace("_", " ")
                    st.write(
                        f"{quota_name}: {monthly_usage['consumed_quantity']:g} {usage_unit} used; "
                        "the provider did not report a remaining balance."
                    )

        snapshots = quota_data.get("quota_snapshots")
        if snapshots:
            st.write("Copilot quota snapshots (provider-defined request units)")
            st.json(snapshots)

        if not provider_quotas and not snapshots:
            st.caption("Copilot did not provide a numeric quota balance.")
        if quota_data.get("upgrade_url"):
            st.link_button("Copilot plan details", str(quota_data["upgrade_url"]))


def _parse_model_id(model_label: str) -> str:
    return model_label.split("  |", 1)[0].strip()


def _save_prompt_draft(payload: Dict[str, Any], sources: List[str]) -> None:
    st.session_state.prompt_payload = payload
    st.session_state.prompt_alternatives = payload.get("prompt_alternatives", [])
    st.session_state.prompt_editor_system = str(payload["system_prompt"])
    st.session_state.prompt_editor_user = str(payload["user_prompt"])
    st.session_state.prompt_editor_system_study = st.session_state.prompt_editor_system
    st.session_state.prompt_editor_user_study = st.session_state.prompt_editor_user
    st.session_state.prompt_editor_system_lab = st.session_state.prompt_editor_system
    st.session_state.prompt_editor_user_lab = st.session_state.prompt_editor_user
    st.session_state.prompt_variant_choice = "Default"
    st.session_state.last_sources = sources


def _sync_prompt_from_study() -> None:
    st.session_state.prompt_editor_system = st.session_state.prompt_editor_system_study
    st.session_state.prompt_editor_user = st.session_state.prompt_editor_user_study
    st.session_state.prompt_editor_system_lab = st.session_state.prompt_editor_system
    st.session_state.prompt_editor_user_lab = st.session_state.prompt_editor_user


def _sync_prompt_from_lab() -> None:
    st.session_state.prompt_editor_system = st.session_state.prompt_editor_system_lab
    st.session_state.prompt_editor_user = st.session_state.prompt_editor_user_lab
    st.session_state.prompt_editor_system_study = st.session_state.prompt_editor_system
    st.session_state.prompt_editor_user_study = st.session_state.prompt_editor_user


def _apply_selected_prompt_suggestion() -> None:
    selected_label = st.session_state.get("prompt_variant_label", "")
    for item in st.session_state.get("prompt_alternatives", []):
        label = f"{item['label']} - {item['description']}"
        if label == selected_label:
            st.session_state.prompt_editor_system = item["system_prompt"]
            st.session_state.prompt_editor_user = item["user_prompt"]
            st.session_state.prompt_editor_system_study = item["system_prompt"]
            st.session_state.prompt_editor_user_study = item["user_prompt"]
            st.session_state.prompt_editor_system_lab = item["system_prompt"]
            st.session_state.prompt_editor_user_lab = item["user_prompt"]
            st.session_state.prompt_variant_choice = item["label"]
            break


def _reload_prompt_suggestions() -> None:
    selected_label = st.session_state.get("prompt_variant_label", "")
    selected = next(
        (
            item
            for item in st.session_state.get("prompt_alternatives", [])
            if f"{item['label']} - {item['description']}" == selected_label
        ),
        None,
    )
    if selected is None:
        return

    alternatives = build_prompt_alternatives_from(
        str(selected["system_prompt"]),
        str(selected["user_prompt"]),
    )
    st.session_state.prompt_alternatives = alternatives
    st.session_state.prompt_variant_label = f"{alternatives[0]['label']} - {alternatives[0]['description']}"


def _render_response(answer: str, usage: Any, debug: Any) -> None:
    st.markdown("### Response")
    st.write(answer)

    if st.session_state.last_sources:
        st.markdown("### Sources used by RAG")
        for src in st.session_state.last_sources:
            st.write(f"- {src}")

    st.markdown("### Usage")
    st.json(
        {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "provider_debug": debug,
        }
    )
    if isinstance(debug, dict) and debug.get("usage_note"):
        st.caption(str(debug["usage_note"]))


def _send_prompt(provider: Any, selected_model_id: str, followup_text: str = "") -> None:
    payload = st.session_state.prompt_payload
    active_chat = _active_chat()
    settings = active_chat.get("settings", {}) if isinstance(active_chat, dict) else {}

    if not payload and not settings:
        st.info("Build a prompt first, then edit and send it.")
        return

    if followup_text.strip():
        system_prompt = str(settings.get("system_prompt") or st.session_state.prompt_editor_system)
        base_user_prompt = str(settings.get("base_user_prompt") or st.session_state.prompt_editor_user)
        user_prompt = _build_followup_prompt(base_user_prompt, followup_text, active_chat.get("messages", []))
        temperature = float(settings.get("temperature") or (payload or {}).get("temperature", 0.35))
        max_tokens = int(settings.get("max_tokens") or (payload or {}).get("max_tokens", 700))
        user_message_for_history = followup_text.strip()
    else:
        system_prompt = st.session_state.prompt_editor_system
        user_prompt = st.session_state.prompt_editor_user
        temperature = float((payload or {}).get("temperature", 0.35))
        max_tokens = int((payload or {}).get("max_tokens", 700))
        user_message_for_history = user_prompt
        set_chat_settings(
            st.session_state.chat_store,
            active_chat["id"],
            {
                "system_prompt": system_prompt,
                "base_user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "model_id": selected_model_id,
            },
        )

    with st.spinner("Generating response..."):
        answer, usage, debug = provider.chat(
            model=selected_model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    st.session_state.usage_by_model = update_usage(
        st.session_state.usage_by_model,
        selected_model_id,
        usage,
    )
    if usage.total_tokens is not None:
        st.session_state.usage_known_by_model[selected_model_id] = True
    if isinstance(debug, dict) and "copilot_account_quota" in debug:
        new_quota = debug["copilot_account_quota"]
        previous_quota = st.session_state.get("copilot_account_quota")
        if isinstance(new_quota, dict) and new_quota.get("available"):
            st.session_state.copilot_account_quota = new_quota
        elif isinstance(previous_quota, dict) and previous_quota.get("available"):
            st.session_state.copilot_account_quota = {
                **previous_quota,
                "message": (
                    new_quota.get("message", "Quota refresh failed; showing the last known account snapshot.")
                    if isinstance(new_quota, dict)
                    else "Quota refresh failed; showing the last known account snapshot."
                ),
            }
        else:
            st.session_state.copilot_account_quota = new_quota
    if isinstance(debug, dict) and "github_rate_limit" in debug:
        st.session_state.github_rate_limit = debug["github_rate_limit"]

    append_message(
        st.session_state.chat_store,
        active_chat["id"],
        role="user",
        content=user_message_for_history,
    )
    append_message(
        st.session_state.chat_store,
        active_chat["id"],
        role="assistant",
        content=answer,
        metadata={
            "model": selected_model_id,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "provider_debug": debug,
            "sources": st.session_state.last_sources,
        },
    )
    _persist_chat_store()

    _render_response(answer, usage, debug)
    st.rerun()


def _build_context(
    mode: StudyMode,
    subject: str,
    query: str,
    prerequisites: str,
    difficulty: DifficultyLevel,
    question_type: QuestionType,
    profile: ResponseProfile,
    from_scratch: bool,
    explain_depth: str,
    document_context: str,
    url_context: str,
) -> StudyContext:
    return StudyContext(
        subject=subject or "General",
        mode=mode,
        query=query,
        prerequisites=prerequisites,
        level=difficulty,
        question_type=question_type,
        response_profile=profile,
        from_scratch=from_scratch,
        explain_depth=explain_depth,
        document_context=document_context,
        url_context=url_context,
    )


def _rag_controls() -> None:
    st.markdown("### RAG Context (Files + URL)")
    docs_for_index: List[Tuple[str, str]] = []

    files = st.file_uploader(
        "Upload txt/md/pdf files",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if files:
        loaded = load_uploaded_files(files)
        docs_for_index.extend([(doc.source, doc.content) for doc in loaded])

    url_value = st.text_input("Optional web URL")
    if url_value:
        try:
            loaded_url = load_url(url_value)
            docs_for_index.append((loaded_url.source, loaded_url.content))
            st.success("URL content loaded.")
        except Exception as exc:
            st.warning(f"URL loading failed: {exc}")

    if st.button("Index RAG Sources"):
        indexed = st.session_state.rag_pipeline.index_documents(docs_for_index)
        st.success(f"Indexed {indexed} sources for retrieval.")

    return None


def main() -> None:
    st.set_page_config(page_title="Study Assistant", page_icon=":books:", layout="wide")
    st.title("Study Assistant")
    st.caption("Ask, learn, test, and explain with prompt transparency and token awareness.")

    config = AppConfig()
    _init_state(config)

    status = advanced_status()
    with st.expander("Advanced RAG integrations status", expanded=False):
        st.write(
            {
                "langgraph_installed": status["langgraph"],
                "langsmith_installed": status["langsmith"],
                "note": "Local retriever is active by default. LangGraph/LangSmith can be enabled later.",
            }
        )

    with st.sidebar:
        st.header("AI Settings")
        provider_map = provider_names()
        selected_provider_key = st.selectbox(
            "Provider",
            list(provider_map.keys()),
            index=list(provider_map.keys()).index(config.default_provider)
            if config.default_provider in provider_map
            else 0,
            format_func=lambda key: provider_map[key],
        )

        provider = get_provider(selected_provider_key, config)
        if selected_provider_key == "github" and not st.session_state.github_rate_limit_checked:
            st.session_state.github_rate_limit = _get_github_rate_limit(config.github_pat)
            st.session_state.github_rate_limit_checked = True
        provider_models = provider.list_models() or []
        model_ids = [m.model_id for m in provider_models]
        if not model_ids and selected_provider_key != "github":
            model_ids = _model_options(selected_provider_key)

        if not model_ids and selected_provider_key != "github":
            model_ids = [config.default_model]

        selected_model_id = ""
        if model_ids:
            model_labels = [_format_model_with_quota(model_id) for model_id in model_ids]
            default_model_index = 0
            for idx, model_id in enumerate(model_ids):
                if model_id == config.default_model:
                    default_model_index = idx
                    break

            selected_model_label = st.selectbox("Model", model_labels, index=default_model_index)
            selected_model_id = _parse_model_id(selected_model_label)
        else:
            provider_error = getattr(provider, "_last_copilot_error", "")
            if provider_error:
                st.warning(f"No models discovered for this provider. Details: {provider_error}")
            else:
                st.warning("No models discovered for this provider. For GitHub, ensure Copilot SDK access is configured.")

        budget_value = st.number_input(
            "Local session token budget",
            min_value=1000,
            max_value=2_000_000,
            value=int(st.session_state.budget_by_model.get(selected_model_id or "default", st.session_state.default_budget)),
            step=1000,
        )
        st.session_state.budget_by_model[selected_model_id or "default"] = int(budget_value)

        selected_usage_known = bool(st.session_state.usage_known_by_model.get(selected_model_id or "default", False))
        used_now = int(st.session_state.usage_by_model.get(selected_model_id or "default", 0))
        quota = build_quota(selected_model_id or "default", used_now, int(budget_value))
        if selected_usage_known:
            st.info(
                f"Measured usage: {quota.used_tokens} tok\n"
                f"Local budget remaining: {quota.remaining_tokens} tok\n"
                "Copilot account quota is shown separately below."
            )
        else:
            rate_limit_data = st.session_state.get("github_rate_limit")
            rate = rate_limit_data.get("rate", {}) if isinstance(rate_limit_data, dict) else {}
            if isinstance(rate_limit_data, dict) and rate_limit_data.get("available") and isinstance(rate, dict):
                used = rate.get("used", "unknown")
                limit = rate.get("limit", "unknown")
                remaining = rate.get("remaining", "unknown")
                st.info(
                    "Copilot response token usage was not reported by the SDK.\n"
                    f"GitHub REST API usage: {used}/{limit} requests used; {remaining} remaining.\n"
                    f"Local session token budget: {quota.budget_tokens} tok."
                )
            else:
                st.info(
                    "Copilot response token usage was not reported by the SDK.\n"
                    f"Local session token budget: {quota.budget_tokens} tok.\n"
                    "GitHub REST API usage is unavailable for the current token or connection."
                )
        if selected_provider_key == "github":
            _render_copilot_account_quota()
        _render_chat_sidebar()

    tab_main, tab_prompt, tab_notes = st.tabs(["Study", "Prompt Lab", "Notes"])

    with tab_main:
        col1, col2 = st.columns(2)
        with col1:
            subject = st.text_input("Subject", value="General")
            mode = st.selectbox("Mode", [m.value for m in StudyMode])
            query_label = "Your question" if mode in {StudyMode.ASK.value, StudyMode.EXPLAIN.value} else "What you want to learn or test"
            query = st.text_area(query_label, height=120)

            prerequisites = ""
            if mode in {StudyMode.ASK.value, StudyMode.PLAN.value, StudyMode.EXPLAIN.value}:
                suggested = _suggest_prerequisites(subject)
                selected_prerequisites = st.multiselect(
                    "Pick suggested prerequisites",
                    suggested,
                    default=[],
                    help="Choose from common prerequisites for this subject.",
                )
                prerequisites_text = st.text_area("Prerequisites you already know", height=80)
                prerequisites = _merge_prerequisites(prerequisites_text, selected_prerequisites)

        with col2:
            profile = st.selectbox("Response profile", [p.value for p in ResponseProfile], index=1)
            difficulty = DifficultyLevel.BASIC.value
            q_type = QuestionType.MULTIPLE_CHOICE.value
            explain_depth = "medium"
            from_scratch = True

            if mode in {StudyMode.PLAN.value, StudyMode.TEST.value, StudyMode.EXPLAIN.value}:
                difficulty = st.selectbox("Difficulty", [d.value for d in DifficultyLevel], index=0)

            if mode == StudyMode.TEST.value:
                q_type = st.selectbox("Question type", [q.value for q in QuestionType], index=0)

            if mode in {StudyMode.ASK.value, StudyMode.PLAN.value, StudyMode.EXPLAIN.value}:
                explain_depth = st.selectbox("English depth", ["simple", "medium", "deep"], index=1)

            if mode in {StudyMode.PLAN.value, StudyMode.EXPLAIN.value}:
                from_scratch = st.checkbox(
                    "Learn from scratch",
                    value=True,
                    help="Choose whether the response assumes no prior knowledge.",
                )

        st.divider()
        _rag_controls()

        can_generate = bool(selected_model_id)
        if not can_generate:
            st.info("Select a discovered model to generate a response.")

        if st.button("Save options and build prompt", type="primary", disabled=not can_generate):
            rag_result = st.session_state.rag_pipeline.get_context(query=query, top_k=4)

            context = _build_context(
                mode=StudyMode(mode),
                subject=subject,
                query=query,
                prerequisites=prerequisites,
                difficulty=DifficultyLevel(difficulty),
                question_type=QuestionType(q_type),
                profile=ResponseProfile(profile),
                from_scratch=from_scratch,
                explain_depth=explain_depth,
                document_context=rag_result.context_text,
                url_context="",
            )

            payload = build_request_payload(context)
            _save_prompt_draft(payload, rag_result.sources)
            st.success("Prompt draft is ready. Edit it below or in Prompt Lab before sending.")

        if st.session_state.prompt_payload:
            with st.expander("Prompt Preview (editable before send)", expanded=False):
                st.text_area("System prompt", key="prompt_editor_system_study", height=150, on_change=_sync_prompt_from_study)
                st.text_area("User prompt", key="prompt_editor_user_study", height=250, on_change=_sync_prompt_from_study)

            if st.button("Send prompt", key="send_prompt_study", disabled=not can_generate):
                _send_prompt(provider, selected_model_id)

        st.divider()
        st.markdown("### Conversation")
        _render_chat_messages()
        followup = st.chat_input("Continue this chat")
        if followup:
            if not can_generate:
                st.info("Select a discovered model to continue the chat.")
            else:
                _send_prompt(provider, selected_model_id, followup_text=followup)
                st.rerun()

    with tab_prompt:
        st.write("Prompt Lab lets you inspect, swap, and edit prompts before generation.")
        st.write("Tip: if you change options in Study tab, click build prompt again to refresh this draft.")

        payload = st.session_state.prompt_payload
        if not payload:
            st.info("No draft yet. Go to Study tab and click 'Save options and build prompt'.")
        else:
            prompt_alternatives = st.session_state.prompt_alternatives or []
            labels = [f"{item['label']} - {item['description']}" for item in prompt_alternatives]

            if labels:
                suggestion_col, reload_col = st.columns([5, 1])
                with suggestion_col:
                    st.selectbox("Prompt suggestions", labels, key="prompt_variant_label")
                with reload_col:
                    st.button(
                        "Reload",
                        key="reload_prompt_suggestions",
                        on_click=_reload_prompt_suggestions,
                        help="Generate new suggestions based on the selected prompt.",
                    )
                st.button(
                    "Apply selected suggestion",
                    key="apply_prompt_suggestion",
                    on_click=_apply_selected_prompt_suggestion,
                )

            st.text_area("System prompt", key="prompt_editor_system_lab", height=180, on_change=_sync_prompt_from_lab)
            st.text_area("User prompt", key="prompt_editor_user_lab", height=280, on_change=_sync_prompt_from_lab)

            if st.button("Send prompt from Prompt Lab", key="send_prompt_lab", disabled=not can_generate):
                _send_prompt(provider, selected_model_id)

    with tab_notes:
        st.markdown(
            """
- Limitation: most providers do not share account-wide quota by API; this app tracks usage per session.
- Improvement: add persistent storage (SQLite) so usage survives restarts.
- Improvement: plug LangGraph for routing between Ask/Plan/Test/Explain specialist chains.
- Improvement: add reranker and vector DB for stronger RAG quality.
"""
        )


if __name__ == "__main__":
    main()

