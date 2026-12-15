from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def history_file_path(root_dir: str) -> Path:
    return Path(root_dir) / "chat_history.json"


def new_store() -> Dict[str, Any]:
    return {
        "version": 1,
        "active_chat_id": "",
        "chats": {},
    }


def load_store(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return new_store()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return new_store()

    if not isinstance(raw, dict):
        return new_store()

    chats = raw.get("chats", {})
    if not isinstance(chats, dict):
        chats = {}

    normalized: Dict[str, Any] = {
        "version": 1,
        "active_chat_id": str(raw.get("active_chat_id", "")),
        "chats": {},
    }

    for chat_id, chat in chats.items():
        if not isinstance(chat, dict):
            continue
        messages = chat.get("messages", [])
        if not isinstance(messages, list):
            messages = []
        normalized["chats"][str(chat_id)] = {
            "id": str(chat.get("id", chat_id)),
            "title": str(chat.get("title", "New chat")),
            "created_at": str(chat.get("created_at", _now_iso())),
            "updated_at": str(chat.get("updated_at", _now_iso())),
            "messages": messages,
            "settings": chat.get("settings", {}),
        }

    return normalized


def save_store(path: Path, store: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, ensure_ascii=True, indent=2), encoding="utf-8")


def create_chat(store: Dict[str, Any], title: str = "New chat") -> str:
    chat_id = uuid4().hex
    now = _now_iso()
    store.setdefault("chats", {})[chat_id] = {
        "id": chat_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
        "settings": {},
    }
    store["active_chat_id"] = chat_id
    return chat_id


def ensure_active_chat(store: Dict[str, Any]) -> str:
    chats = store.setdefault("chats", {})
    active_chat_id = str(store.get("active_chat_id", ""))
    if active_chat_id and active_chat_id in chats:
        return active_chat_id

    if chats:
        last_chat_id = max(chats, key=lambda chat_id: str(chats[chat_id].get("updated_at", "")))
        store["active_chat_id"] = last_chat_id
        return last_chat_id

    return create_chat(store)


def list_chats(store: Dict[str, Any]) -> List[Dict[str, Any]]:
    chats = store.get("chats", {})
    if not isinstance(chats, dict):
        return []

    ordered = sorted(
        chats.values(),
        key=lambda chat: str(chat.get("updated_at", "")),
        reverse=True,
    )
    return [chat for chat in ordered if isinstance(chat, dict)]


def set_chat_settings(store: Dict[str, Any], chat_id: str, settings: Dict[str, Any]) -> None:
    chat = store.get("chats", {}).get(chat_id)
    if not chat:
        return
    chat["settings"] = dict(settings)
    chat["updated_at"] = _now_iso()


def append_message(
    store: Dict[str, Any],
    chat_id: str,
    role: str,
    content: str,
    metadata: Dict[str, Any] | None = None,
) -> None:
    chat = store.get("chats", {}).get(chat_id)
    if not chat:
        return

    message = {
        "id": uuid4().hex,
        "role": role,
        "content": content,
        "created_at": _now_iso(),
    }
    if metadata:
        message["metadata"] = metadata

    chat.setdefault("messages", []).append(message)
    chat["updated_at"] = _now_iso()

    # Rename chat from the first user message so the sidebar is meaningful.
    if role == "user" and chat.get("title", "New chat") == "New chat":
        title = content.strip().replace("\n", " ")
        chat["title"] = title[:60] or "New chat"

