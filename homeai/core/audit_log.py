"""Append-only Accountability & Audit Log for HomeMind (Module I & X)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass
class AuditEntry:
    timestamp: str
    trigger: str
    module: str
    device_id: str
    action: str
    status: str
    safety_verdict: str
    reason: str
    trace_id: str = ""
    occupant_id: str = "system"
    details: dict[str, Any] = field(default_factory=dict)


class AuditLog:
    """Append-only audit log supporting accountability and privacy erasure."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._entries: list[AuditEntry] = []
        self.persist_path = persist_path

    def append(
        self,
        *,
        trigger: str,
        module: str,
        device_id: str,
        action: str,
        status: str,
        safety_verdict: str,
        reason: str,
        trace_id: str = "",
        occupant_id: str = "system",
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        entry = AuditEntry(
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            trigger=trigger,
            module=module,
            device_id=device_id,
            action=action,
            status=status,
            safety_verdict=safety_verdict,
            reason=reason,
            trace_id=trace_id,
            occupant_id=occupant_id,
            details=details or {},
        )
        self._entries.append(entry)
        if self.persist_path is not None:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            with self.persist_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(entry)) + "\n")
        return entry

    def entries(self, limit: int | None = None) -> list[AuditEntry]:
        if limit is None:
            return list(self._entries)
        return self._entries[-limit:]

    def filter_by_device(self, device_id: str) -> list[AuditEntry]:
        return [e for e in self._entries if e.device_id == device_id]

    def forget_occupant_data(self, occupant_id: str) -> int:
        """Anonymize personal identifiers in the audit log (privacy right to erasure)."""
        count = 0
        for entry in self._entries:
            if entry.occupant_id == occupant_id:
                entry.occupant_id = "anonymized_user"
                if "occupant" in entry.details:
                    entry.details["occupant"] = "anonymized_user"
                count += 1
        return count

    def export_json(self) -> str:
        return json.dumps([asdict(e) for e in self._entries], indent=2)
