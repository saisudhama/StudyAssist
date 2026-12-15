import unittest
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from study_assistant.chat_history import append_message, create_chat, load_store, save_store
from study_assistant.models import DifficultyLevel, QuestionType, ResponseProfile, StudyContext, StudyMode
from study_assistant.config import AppConfig
from study_assistant.prompt_builder import build_prompt, build_prompt_alternatives_from
from study_assistant.providers.github_models import (
    GitHubModelsProvider,
    _get_copilot_quota,
    _get_github_rate_limit,
    _usage_from_copilot_events,
)
from study_assistant.quota import update_usage
from study_assistant.rag.pipeline import RAGPipeline
from study_assistant.services import build_request_payload


class StudyAssistantSmokeTest(unittest.TestCase):
    def test_config_prefers_copilot_token(self):
        old_copilot = os.environ.get("COPILOT_GITHUB_TOKEN")
        old_pat = os.environ.get("GITHUB_PAT")
        try:
            os.environ["COPILOT_GITHUB_TOKEN"] = "copilot_token_value"
            os.environ["GITHUB_PAT"] = "legacy_token_value"
            cfg = AppConfig()
            self.assertEqual(cfg.github_pat, "copilot_token_value")
        finally:
            if old_copilot is None:
                os.environ.pop("COPILOT_GITHUB_TOKEN", None)
            else:
                os.environ["COPILOT_GITHUB_TOKEN"] = old_copilot

            if old_pat is None:
                os.environ.pop("GITHUB_PAT", None)
            else:
                os.environ["GITHUB_PAT"] = old_pat

    def test_prompt_builder_generates_text(self):
        context = StudyContext(
            subject="Python",
            mode=StudyMode.EXPLAIN,
            query="Explain decorators with simple examples",
            prerequisites="functions and closures",
            level=DifficultyLevel.INTERMEDIATE,
            question_type=QuestionType.SINGLE_CORRECT,
            response_profile=ResponseProfile.BALANCED,
            from_scratch=False,
            explain_depth="simple",
        )

        system_prompt, user_prompt, settings = build_prompt(context)
        self.assertIn("patient professor", system_prompt)
        self.assertIn("Subject: Python", user_prompt)
        self.assertGreater(settings["max_tokens"], 0)

    def test_prompt_builder_includes_only_mode_relevant_options(self):
        def assert_mode_options(mode: StudyMode) -> None:
            with self.subTest(mode=mode):
                context = StudyContext(
                    subject="Python",
                    mode=mode,
                    query="Explain functions",
                    prerequisites="variables",
                    level=DifficultyLevel.ADVANCED,
                    question_type=QuestionType.SINGLE_CORRECT,
                    response_profile=ResponseProfile.BALANCED,
                    from_scratch=False,
                    explain_depth="deep",
                )
                system_prompt, user_prompt, _ = build_prompt(context)
                if mode == StudyMode.ASK:
                    self.assertIn("Prerequisites user has", user_prompt)
                    self.assertNotIn("Difficulty level:", user_prompt)
                    self.assertNotIn("Learning state:", user_prompt)
                    self.assertNotIn("Question type preference:", user_prompt)
                elif mode == StudyMode.PLAN:
                    self.assertIn("Difficulty level:", user_prompt)
                    self.assertIn("Learning state:", user_prompt)
                    self.assertIn("Prerequisites user has", user_prompt)
                    self.assertNotIn("Question type preference:", user_prompt)
                elif mode == StudyMode.TEST:
                    self.assertIn("Difficulty level:", user_prompt)
                    self.assertIn("Question type preference:", user_prompt)
                    self.assertNotIn("Learning state:", user_prompt)
                    self.assertNotIn("Prerequisites user has", user_prompt)
                    self.assertNotIn("Use medium English with detailed reasoning", system_prompt)
                else:
                    self.assertIn("Difficulty level:", user_prompt)
                    self.assertIn("Learning state:", user_prompt)
                    self.assertIn("Prerequisites user has", user_prompt)
                    self.assertNotIn("Question type preference:", user_prompt)

        assert_mode_options(StudyMode.ASK)
        assert_mode_options(StudyMode.PLAN)
        assert_mode_options(StudyMode.TEST)
        assert_mode_options(StudyMode.EXPLAIN)

    def test_rag_pipeline_retrieves_context(self):
        pipeline = RAGPipeline()
        pipeline.index_documents(
            [
                ("doc1.txt", "Python decorators wrap functions and can add behavior."),
                ("doc2.txt", "A closure remembers values from its outer scope."),
            ]
        )

        result = pipeline.get_context("What is a decorator?", top_k=2)
        self.assertTrue(result.context_text)
        self.assertTrue(result.sources)

    def test_request_payload_contains_prompt_suggestions(self):
        context = StudyContext(
            subject="SQL",
            mode=StudyMode.ASK,
            query="How do joins work?",
            response_profile=ResponseProfile.BALANCED,
        )

        payload = build_request_payload(context)
        suggestions = payload.get("prompt_alternatives", [])
        self.assertGreaterEqual(len(suggestions), 4)
        self.assertEqual(suggestions[0]["label"], "Default")

    def test_reloaded_prompt_suggestions_preserve_selected_context(self):
        alternatives = build_prompt_alternatives_from(
            "Teach Python clearly.",
            "Subject: Python\nUser query: Explain decorators",
        )
        self.assertEqual(len(alternatives), 4)
        self.assertTrue(all("Subject: Python" in item["user_prompt"] for item in alternatives))
        self.assertTrue(all("Explain decorators" in item["user_prompt"] for item in alternatives))
        self.assertEqual(len({item["label"] for item in alternatives}), 4)

    def test_chat_history_store_persists_chats(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chat_history.json"
            store = load_store(path)

            chat_id = create_chat(store, title="Session A")
            append_message(store, chat_id, role="user", content="What is recursion?")
            append_message(store, chat_id, role="assistant", content="Recursion is when a function calls itself.")
            save_store(path, store)

            loaded = load_store(path)
            self.assertIn(chat_id, loaded["chats"])
            self.assertEqual(loaded["chats"][chat_id]["title"], "Session A")
            self.assertEqual(len(loaded["chats"][chat_id]["messages"]), 2)

    def test_chat_title_auto_updates_from_first_user_message(self):
        store = {"version": 1, "active_chat_id": "", "chats": {}}
        chat_id = create_chat(store)
        append_message(store, chat_id, role="user", content="Explain decorators in python with examples")
        self.assertTrue(store["chats"][chat_id]["title"].startswith("Explain decorators"))

    def test_usage_from_copilot_events_sums_exact_token_counts(self):
        usage = _usage_from_copilot_events(
            [
                SimpleNamespace(input_tokens=23, output_tokens=11),
                SimpleNamespace(input_tokens=7, output_tokens=5),
            ]
        )
        self.assertEqual(usage.prompt_tokens, 30)
        self.assertEqual(usage.completion_tokens, 16)
        self.assertEqual(usage.total_tokens, 46)

    def test_missing_copilot_usage_is_not_counted_as_zero(self):
        usage = _usage_from_copilot_events([])
        usage_state = update_usage({}, "model-a", usage)
        self.assertIsNone(usage.total_tokens)
        self.assertEqual(usage_state, {})

    def test_copilot_quota_summary_preserves_authoritative_units(self):
        quota = SimpleNamespace(
            provider_quotas=[
                SimpleNamespace(
                    unit=SimpleNamespace(value="requests"),
                    quantity_kind=SimpleNamespace(value="authoritative_budget"),
                    quota_id="premium_requests",
                    available_quantity=4,
                    entitled_quantity=10,
                    budget_metadata=SimpleNamespace(
                        consumed=6,
                        entitlement=10,
                        remaining_percentage=40,
                        reset_at_epoch_ms=None,
                        reset_estimated=False,
                    ),
                    monthly_usage=None,
                    acquisition_status=SimpleNamespace(value="succeeded"),
                )
            ],
            snapshots={},
            plan_tier=SimpleNamespace(value="individual"),
        )

        summary = GitHubModelsProvider._quota_summary(quota)
        self.assertTrue(summary["available"])
        self.assertEqual(summary["provider_quotas"][0]["unit"], "requests")
        self.assertEqual(summary["provider_quotas"][0]["budget"]["remaining"], 4)

    def test_copilot_quota_summary_marks_negative_entitlement_as_unlimited(self):
        quota = SimpleNamespace(
            provider_quotas=[
                SimpleNamespace(
                    unit=SimpleNamespace(value="ai_credits"),
                    quantity_kind=SimpleNamespace(value="authoritative_budget"),
                    quota_id="chat",
                    available_quantity=None,
                    entitled_quantity=-1,
                    budget_metadata=SimpleNamespace(consumed=0, entitlement=-1),
                    monthly_usage=None,
                    acquisition_status=SimpleNamespace(value="succeeded"),
                )
            ],
            snapshots={},
            plan_tier=None,
        )

        summary = GitHubModelsProvider._quota_summary(quota)
        budget = summary["provider_quotas"][0]["budget"]
        self.assertTrue(budget["unlimited"])
        self.assertIsNone(budget["remaining"])

    def test_copilot_quota_falls_back_to_cached_sdk_snapshot(self):
        quota = SimpleNamespace(
            provider_quotas=[],
            snapshots={
                "premium_interactions": SimpleNamespace(
                    used_requests=2,
                    entitlement_requests=10,
                    remaining_percentage=80,
                    reset_date_epoch_ms=None,
                )
            },
            plan_tier=None,
            delegate_warning=None,
            upgrade_url=None,
        )

        class FakeQuota:
            async def refresh(self, *, timeout=None):
                raise TimeoutError("refresh timed out")

            async def get(self, *, timeout=None):
                return quota

        result = __import__("asyncio").run(
            _get_copilot_quota(SimpleNamespace(rpc=SimpleNamespace(quota=FakeQuota())))
        )
        self.assertTrue(result["available"])
        self.assertIn("showing the last cached", result["message"])
        self.assertEqual(result["quota_snapshots"]["premium_interactions"]["used_requests"], 2)

    @patch("study_assistant.providers.github_models.requests.get")
    def test_github_rate_limit_uses_response_headers_and_resources(self, mock_get):
        response = Mock()
        response.status_code = 200
        response.headers = {
            "x-ratelimit-limit": "5000",
            "x-ratelimit-used": "123",
            "x-ratelimit-remaining": "4877",
            "x-ratelimit-reset": "1700000000",
        }
        response.json.return_value = {
            "resources": {
                "core": {"limit": 5000, "used": 123, "remaining": 4877, "reset": 1700000000},
                "search": {"limit": 30, "remaining": 29},
            }
        }
        mock_get.return_value = response

        result = _get_github_rate_limit("test-token")

        self.assertTrue(result["available"])
        self.assertEqual(result["rate"]["remaining"], 4877)
        self.assertEqual(result["resources"]["search"]["limit"], 30)
        mock_get.assert_called_once_with(
            "https://api.github.com/rate_limit",
            headers={
                "Authorization": "Bearer test-token",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=10,
        )

    @patch("study_assistant.providers.github_models.requests.get")
    def test_github_rate_limit_falls_back_to_json_when_headers_are_missing(self, mock_get):
        response = Mock(status_code=200, headers={})
        response.json.return_value = {
            "rate": {"limit": 60, "used": 4, "remaining": 56, "reset": 1700000000}
        }
        mock_get.return_value = response

        result = _get_github_rate_limit("test-token")

        self.assertTrue(result["available"])
        self.assertEqual(result["rate"]["limit"], 60)
        self.assertEqual(result["rate"]["remaining"], 56)

    @patch("study_assistant.providers.github_models.requests.get")
    def test_github_rate_limit_failure_is_non_fatal(self, mock_get):
        import requests

        mock_get.side_effect = requests.Timeout("timed out")

        result = _get_github_rate_limit("test-token")

        self.assertFalse(result["available"])
        self.assertIn("Timeout", result["message"])


if __name__ == "__main__":
    unittest.main()

