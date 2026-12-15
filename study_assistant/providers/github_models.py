from __future__ import annotations

import asyncio
import os
import shutil
import threading
from typing import Dict, List, Tuple

import requests

from study_assistant.config import AppConfig
from study_assistant.models import ModelInfo, UsageInfo
from study_assistant.providers.base import BaseProvider


class GitHubModelsProvider(BaseProvider):
    def __init__(self, config: AppConfig) -> None:
        self.name = "github"
        self._config = config
        self._last_copilot_error = ""

    def list_models(self) -> List[ModelInfo]:
        return self._list_models_from_copilot()

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Tuple[str, UsageInfo, Dict[str, object]]:
        if not self._config.github_pat:
            return (
                "Missing GitHub token. Set COPILOT_GITHUB_TOKEN (or GITHUB_PAT) in your .env file.",
                UsageInfo(),
                {"error": "missing_pat"},
            )

        copilot_result = self._chat_via_copilot(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if copilot_result is not None:
            return copilot_result

        reason = self._last_copilot_error or "Copilot SDK call failed."
        return (
            f"Copilot SDK call failed. {reason}",
            UsageInfo(),
            {"error": "copilot_sdk_failed", "transport": "copilot_sdk"},
        )

    def _chat_via_copilot(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, UsageInfo, Dict[str, object]] | None:
        self._last_copilot_error = ""
        try:
            from copilot import CopilotClient  # type: ignore
            from copilot.session_events import AssistantMessageData, AssistantUsageData  # type: ignore
            from copilot.client import RuntimeConnection  # type: ignore
        except Exception:
            self._last_copilot_error = "Python package 'copilot' is not installed or import failed."
            return None

        async def _run_chat() -> Tuple[str, UsageInfo, Dict[str, object]]:
            os.environ["COPILOT_GITHUB_TOKEN"] = self._config.github_pat
            runtime = self._resolve_runtime_connection(RuntimeConnection)
            client = CopilotClient(mode="coding-agent", runtime=runtime) if runtime else CopilotClient(mode="coding-agent")
            await client.start()
            chosen_model = model
            try:
                models = await client.list_models()
                model_ids = [m.id for m in models]
                if model_ids and chosen_model not in model_ids:
                    chosen_model = model_ids[0]

                session = await client.create_session(model=chosen_model)
                usage_events: List[object] = []

                def _capture_usage(event: object) -> None:
                    data = getattr(event, "data", None)
                    if isinstance(data, AssistantUsageData):
                        usage_events.append(data)

                session.on(_capture_usage)
                prompt = f"System instructions:\n{system_prompt}\n\nUser request:\n{user_prompt}"
                reply = await session.send_and_wait(prompt)

                content = "No content returned by Copilot SDK."
                if reply and isinstance(getattr(reply, "data", None), AssistantMessageData):
                    content = reply.data.content
                elif reply is not None:
                    content = str(reply)

                usage = _usage_from_copilot_events(usage_events)
                if usage.total_tokens is None:
                    try:
                        history = await session.get_events()
                        usage_events = [
                            event.data
                            for event in history
                            if isinstance(getattr(event, "data", None), AssistantUsageData)
                        ]
                        usage = _usage_from_copilot_events(usage_events)
                    except Exception:
                        pass
                quota = await _get_copilot_quota(session)
                github_rate_limit = _get_github_rate_limit(self._config.github_pat)

                return (
                    content,
                    usage,
                    {
                        "transport": "copilot_sdk",
                        "model": chosen_model,
                        "usage_available": usage.total_tokens is not None,
                        "usage_note": (
                            None
                            if usage.total_tokens is not None
                            else "The Copilot SDK did not report complete input/output token counts for this response."
                        ),
                        "copilot_account_quota": quota,
                        "github_rate_limit": github_rate_limit,
                    },
                )
            finally:
                await client.stop()

        try:
            return asyncio.run(_run_chat())
        except RuntimeError:
            # Fallback for environments where an event loop is already active.
            result: Dict[str, object] = {}

            def _thread_runner() -> None:
                try:
                    result["value"] = asyncio.run(_run_chat())
                except Exception:
                    result["value"] = None

            thread = threading.Thread(target=_thread_runner, daemon=True)
            thread.start()
            thread.join(timeout=90)
            value = result.get("value")
            if value is None:
                self._last_copilot_error = "Copilot SDK timed out or failed in threaded async execution."
            return value  # type: ignore[return-value]
        except Exception as exc:
            self._last_copilot_error = self._format_copilot_exception(exc)
            return None

    @staticmethod
    def _quota_summary(quota_result: object) -> Dict[str, object]:
        provider_quotas = getattr(quota_result, "provider_quotas", None) or []
        normalized: List[Dict[str, object]] = []
        for item in provider_quotas:
            unit = getattr(getattr(item, "unit", None), "value", "unknown")
            quantity_kind = getattr(getattr(item, "quantity_kind", None), "value", "unknown")
            budget = getattr(item, "budget_metadata", None)
            budget_details: Dict[str, object] | None = None
            if budget is not None:
                consumed = getattr(budget, "consumed", None)
                entitlement = getattr(budget, "entitlement", None)
                unlimited = (
                    isinstance(entitlement, (int, float)) and entitlement < 0
                ) or bool(getattr(item, "is_unlimited_entitlement", False))
                remaining = (
                    max(float(entitlement) - float(consumed), 0)
                    if not unlimited
                    and isinstance(consumed, (int, float))
                    and isinstance(entitlement, (int, float))
                    else None
                )
                budget_details = {
                    "consumed": consumed,
                    "entitlement": entitlement,
                    "remaining": remaining,
                    "unlimited": unlimited,
                    "remaining_percentage": getattr(budget, "remaining_percentage", None),
                    "reset_at_epoch_ms": getattr(budget, "reset_at_epoch_ms", None),
                    "reset_estimated": getattr(budget, "reset_estimated", None),
                }

            monthly_usage = getattr(item, "monthly_usage", None)
            normalized.append(
                {
                    "quota_id": getattr(item, "quota_id", "unknown"),
                    "unit": unit,
                    "quantity_kind": quantity_kind,
                    "available_quantity": getattr(item, "available_quantity", None),
                    "entitled_quantity": getattr(item, "entitled_quantity", None),
                    "budget": budget_details,
                    "monthly_usage": (
                        {
                            "consumed_quantity": getattr(monthly_usage, "consumed_quantity", None),
                            "unit": getattr(getattr(monthly_usage, "unit", None), "value", "unknown"),
                            "state": getattr(getattr(monthly_usage, "state", None), "value", "unknown"),
                            "reset_on": getattr(monthly_usage, "reset_on", None),
                        }
                        if monthly_usage is not None
                        else None
                    ),
                    "acquisition_status": getattr(
                        getattr(item, "acquisition_status", None), "value", "unknown"
                    ),
                    "acquisition_error": getattr(item, "acquisition_error", None),
                    "reason": getattr(item, "reason", None),
                    "access_state": getattr(getattr(item, "access_state", None), "value", None),
                    "capacity_state": getattr(getattr(item, "capacity_state", None), "value", None),
                    "observed_at": getattr(item, "observed_at", None),
                }
            )

        snapshots = getattr(quota_result, "snapshots", None) or {}
        normalized_snapshots = {
            str(name): {
                "used_requests": getattr(snapshot, "used_requests", None),
                "entitlement_requests": getattr(snapshot, "entitlement_requests", None),
                "unlimited": bool(getattr(snapshot, "is_unlimited_entitlement", False))
                or (
                    isinstance(getattr(snapshot, "entitlement_requests", None), (int, float))
                    and getattr(snapshot, "entitlement_requests") < 0
                ),
                "remaining_percentage": getattr(snapshot, "remaining_percentage", None),
                "reset_date_epoch_ms": getattr(snapshot, "reset_date_epoch_ms", None),
            }
            for name, snapshot in snapshots.items()
        }

        return {
            "available": bool(normalized or normalized_snapshots),
            "plan_tier": getattr(getattr(quota_result, "plan_tier", None), "value", None),
            "provider_quotas": normalized,
            "quota_snapshots": normalized_snapshots,
            "delegate_warning": getattr(getattr(quota_result, "delegate_warning", None), "text", None),
            "upgrade_url": getattr(quota_result, "upgrade_url", None),
        }

    def _list_models_from_copilot(self) -> List[ModelInfo]:
        self._last_copilot_error = ""
        if not self._config.github_pat:
            self._last_copilot_error = "Missing token for Copilot model listing."
            return []

        try:
            from copilot import CopilotClient  # type: ignore
            from copilot.client import RuntimeConnection  # type: ignore
        except Exception:
            self._last_copilot_error = "Python package 'copilot' is not installed or import failed."
            return []

        async def _run_list() -> List[ModelInfo]:
            os.environ["COPILOT_GITHUB_TOKEN"] = self._config.github_pat
            runtime = self._resolve_runtime_connection(RuntimeConnection)
            client = CopilotClient(mode="coding-agent", runtime=runtime) if runtime else CopilotClient(mode="coding-agent")
            await client.start()
            try:
                models = await client.list_models()
                return [
                    ModelInfo(provider="github", model_id=m.id, display_name=m.id)
                    for m in models
                ]
            finally:
                await client.stop()

        try:
            return asyncio.run(_run_list())
        except Exception as exc:
            self._last_copilot_error = self._format_copilot_exception(exc)
            return []

    def _format_copilot_exception(self, exc: Exception) -> str:
        message = f"{type(exc).__name__}: {exc}"
        lower = str(exc).lower()
        if "connection reset" in lower or "forcibly closed" in lower:
            return (
                message
                + " | Copilot runtime download/network failed. If your org blocks downloads, "
                + "set COPILOT_CLI_PATH to an approved local Copilot CLI binary."
            )
        if "copilot cli was not found" in lower:
            return (
                message
                + " | Copilot CLI is not installed on this machine. Install it once by running `copilot` in a terminal "
                + "or install via your enterprise software portal, then set COPILOT_CLI_PATH if needed."
            )
        if "401" in lower or "unauthorized" in lower or "forbidden" in lower:
            return message + " | Token may be invalid or lacks Copilot access."
        return message

    def _resolve_runtime_connection(self, runtime_connection_cls: object) -> object | None:
        cli_path = os.environ.get("COPILOT_CLI_PATH") or shutil.which("copilot") or shutil.which("copilot.exe")
        if cli_path and "copilot-shim" in cli_path.lower():
            # VS Code's shim is not a full runtime for the Python Copilot SDK.
            cli_path = None
        if not cli_path:
            return None

        try:
            return runtime_connection_cls.for_spawned_stdio(path=cli_path)
        except Exception:
            return None


def _safe_int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _rate_limit_resource(resource: object) -> Dict[str, object] | None:
    if not isinstance(resource, dict):
        return None

    normalized: Dict[str, object] = {}
    for key in ("limit", "used", "remaining", "reset"):
        parsed = _safe_int(resource.get(key))
        if parsed is not None:
            normalized[key] = parsed
    return normalized or None


def _get_github_rate_limit(token: str) -> Dict[str, object]:
    """Fetch GitHub REST API limits without making quota failures fatal."""
    if not token:
        return {"available": False, "message": "GitHub token is not configured."}

    try:
        response = requests.get(
            "https://api.github.com/rate_limit",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=10,
        )
    except requests.RequestException as exc:
        return {
            "available": False,
            "message": f"GitHub REST quota lookup failed: {type(exc).__name__}.",
        }

    if response.status_code != 200:
        return {
            "available": False,
            "message": f"GitHub REST quota lookup returned HTTP {response.status_code}.",
        }

    headers = response.headers
    rate = {
        key: parsed
        for key, parsed in (
            ("limit", _safe_int(headers.get("x-ratelimit-limit"))),
            ("used", _safe_int(headers.get("x-ratelimit-used"))),
            ("remaining", _safe_int(headers.get("x-ratelimit-remaining"))),
            ("reset", _safe_int(headers.get("x-ratelimit-reset"))),
        )
        if parsed is not None
    }

    try:
        payload = response.json()
    except (ValueError, TypeError):
        payload = {}

    resources: Dict[str, Dict[str, object]] = {}
    if isinstance(payload, dict):
        raw_resources = payload.get("resources")
        if isinstance(raw_resources, dict):
            for name, resource in raw_resources.items():
                normalized = _rate_limit_resource(resource)
                if normalized:
                    resources[str(name)] = normalized

        if not rate:
            rate = _rate_limit_resource(payload.get("rate")) or {}

    if not rate and not resources:
        return {
            "available": False,
            "message": "GitHub returned no REST quota values.",
        }

    return {
        "available": True,
        "rate": rate,
        "resources": resources,
    }


def _usage_from_copilot_events(events: List[object]) -> UsageInfo:
    if not events:
        return UsageInfo()

    prompt_tokens = 0
    completion_tokens = 0
    for event in events:
        input_tokens = getattr(event, "input_tokens", None)
        output_tokens = getattr(event, "output_tokens", None)
        if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
            return UsageInfo()
        prompt_tokens += input_tokens
        completion_tokens += output_tokens

    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


async def _get_copilot_quota(session: object) -> Dict[str, object]:
    quota_api = getattr(getattr(session, "rpc", None), "quota", None)
    if quota_api is None:
        return {
            "available": False,
            "message": "The installed Copilot SDK does not expose the session quota API.",
            "provider_quotas": [],
        }

    try:
        quota_result = await quota_api.refresh(timeout=10)
        return GitHubModelsProvider._quota_summary(quota_result)
    except Exception as refresh_error:
        try:
            quota_result = await quota_api.get(timeout=5)
            summary = GitHubModelsProvider._quota_summary(quota_result)
            summary["message"] = (
                "Quota refresh failed; showing the last cached Copilot quota snapshot. "
                f"{type(refresh_error).__name__}: {refresh_error}"
            )
            return summary
        except Exception as get_error:
            return {
                "available": False,
                "message": (
                    "Copilot quota refresh and cached lookup both failed. "
                    f"Refresh: {type(refresh_error).__name__}: {refresh_error}; "
                    f"cached lookup: {type(get_error).__name__}: {get_error}"
                ),
                "provider_quotas": [],
            }


