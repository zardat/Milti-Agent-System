"""Lightweight JSON-backed memory for the Maddie AI bot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


class JsonMemoryStore:
    """Persists per-customer context on disk for demo purposes."""

    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _file_for(self, customer_id: str) -> Path:
        safe_id = customer_id.replace("/", "_")
        return self.storage_dir / f"{safe_id}.json"

    def load(self, customer_id: str) -> Dict[str, Any]:
        file_path = self._file_for(customer_id)
        if not file_path.exists():
            return {}
        return json.loads(file_path.read_text())

    def save(self, customer_id: str, payload: Dict[str, Any]) -> None:
        file_path = self._file_for(customer_id)
        file_path.write_text(json.dumps(payload, indent=2))


class MemoryManager:
    """Facade over the raw store that tracks basic analytics."""

    def __init__(self, store: JsonMemoryStore):
        self.store = store

    def load_snapshot(self, customer_id: str) -> Dict[str, Any]:
        return self.store.load(customer_id)

    def persist_conversation(self, customer_id: str, conversation_summary: Dict[str, Any]) -> None:
        self.store.save(customer_id, conversation_summary)

