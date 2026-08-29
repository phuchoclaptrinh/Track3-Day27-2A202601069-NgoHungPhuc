"""Data models and audit-log helpers for the Day27 HITL lab."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

AUDIT_LOG_PATH = Path(os.environ.get("AUDIT_LOG_PATH", Path(__file__).with_name("audit_log.json")))


class AuditEntry(BaseModel):
    """One append-only audit event for an agent or reviewer decision."""

    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    agent_id: str
    action: str
    confidence: float
    reviewer_id: str
    decision: str


def read_audit_log(path: Path = AUDIT_LOG_PATH) -> list[AuditEntry]:
    """Load existing audit entries from disk."""
    if not path.exists():
        return []

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    data = json.loads(raw)
    return [AuditEntry.model_validate(item) for item in data]


def append_audit_entry(entry: AuditEntry, path: Path = AUDIT_LOG_PATH) -> None:
    """Append a new audit entry without overwriting previous history."""
    entries = read_audit_log(path)
    entries.append(entry)
    serialized = [item.model_dump() for item in entries]
    path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
