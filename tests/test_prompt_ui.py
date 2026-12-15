import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_CHOICES = [
    {
        "label": "Default",
        "description": "The original prompt.",
        "system_prompt": "Teach Python clearly.",
        "user_prompt": "Subject: Python\nUser query: Explain decorators",
    },
    {
        "label": "Alternative",
        "description": "A selected variant.",
        "system_prompt": "Teach Python with examples.",
        "user_prompt": "Subject: Python\nUser query: Explain decorators with examples",
    },
]


class PromptEditorUiTest(unittest.TestCase):
    def _app(self, temporary_dir: str) -> AppTest:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
        at.session_state["chat_history_path"] = str(Path(temporary_dir) / "chat_history.json")
        at.session_state["chat_store"] = {
            "version": 1,
            "active_chat_id": "test-chat",
            "chats": {
                "test-chat": {
                    "id": "test-chat",
                    "title": "Test chat",
                    "messages": [],
                    "settings": {},
                }
            },
        }
        at.session_state["prompt_payload"] = {
            "system_prompt": PROMPT_CHOICES[0]["system_prompt"],
            "user_prompt": PROMPT_CHOICES[0]["user_prompt"],
            "temperature": 0.35,
            "max_tokens": 700,
        }
        at.session_state["prompt_alternatives"] = [dict(choice) for choice in PROMPT_CHOICES]
        at.session_state["prompt_editor_system"] = PROMPT_CHOICES[0]["system_prompt"]
        at.session_state["prompt_editor_user"] = PROMPT_CHOICES[0]["user_prompt"]
        return at

    def test_apply_suggestion_updates_editors_without_widget_state_error(self):
        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(os.environ, {"DEFAULT_PROVIDER": "openai"}):
            at = self._app(temporary_dir).run()
            self.assertFalse(at.exception)

            selected = "Alternative - A selected variant."
            at.selectbox(key="prompt_variant_label").select(selected).run()
            at.button(key="apply_prompt_suggestion").click().run()

            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["prompt_editor_system_lab"], PROMPT_CHOICES[1]["system_prompt"])
            self.assertEqual(at.session_state["prompt_editor_user_study"], PROMPT_CHOICES[1]["user_prompt"])

    def test_reload_builds_fresh_choices_from_selected_prompt(self):
        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(os.environ, {"DEFAULT_PROVIDER": "openai"}):
            at = self._app(temporary_dir).run()
            self.assertFalse(at.exception)

            selected = "Alternative - A selected variant."
            at.selectbox(key="prompt_variant_label").select(selected).run()
            at.button(key="reload_prompt_suggestions").click().run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["prompt_alternatives"]), 4)
            self.assertTrue(
                all(
                    "Explain decorators with examples" in item["user_prompt"]
                    for item in at.session_state["prompt_alternatives"]
                )
            )
            self.assertTrue(at.session_state["prompt_variant_label"].startswith("Concise refresh -"))


if __name__ == "__main__":
    unittest.main()

