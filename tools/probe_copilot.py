from __future__ import annotations

import asyncio
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from study_assistant.config import AppConfig


async def main() -> None:
    from copilot import CopilotClient
    from copilot.session_events import AssistantMessageData

    cfg = AppConfig()
    if not cfg.github_pat:
        raise RuntimeError("Missing GitHub PAT. Set COPILOT_GITHUB_TOKEN (or GITHUB_PAT) in your .env file.")

    os.environ["COPILOT_GITHUB_TOKEN"] = cfg.github_pat
    configured_cli_path = os.environ.get("COPILOT_CLI_PATH", "")
    if "copilot-shim" in configured_cli_path.lower():
        # VS Code's shim path is not a full Copilot runtime for the Python SDK.
        os.environ.pop("COPILOT_CLI_PATH", None)
        print("warning=Ignoring COPILOT_CLI_PATH because it points to VS Code copilot-shim.")

    client = CopilotClient(mode="coding-agent")
    await client.start()
    try:
        models = await client.list_models()
        model_ids = [getattr(m, "id", None) for m in models]
        print(f"model_count={len(models)}")
        print(f"available_models={model_ids}")

        chosen_model = cfg.default_model if cfg.default_model in model_ids else (model_ids[0] if model_ids else None)
        print(f"chosen_model={chosen_model}")

        session = await client.create_session(model=chosen_model)
        reply = await session.send_and_wait("Write a Python function to reverse a string.")

        if reply and isinstance(getattr(reply, "data", None), AssistantMessageData):
            print(reply.data.content)
        elif reply is not None:
            print(str(reply))
        else:
            print("No reply returned by Copilot SDK.")
    finally:
        await client.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"error={type(exc).__name__}: {exc}")
        traceback.print_exc()

