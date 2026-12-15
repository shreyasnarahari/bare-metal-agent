from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from ..types import KeystoneError


class AdmissionRefused(KeystoneError):
    def __init__(self, reason: str, *, retry_after: int = 5) -> None:
        super().__init__(reason, code=reason)
        self.retry_after = retry_after


@dataclass(frozen=True)
class StoreRetention:
    path: Path
    retention_seconds: int
    reserved_journal_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.retention_seconds < 60 or self.reserved_journal_bytes < 1024 * 1024:
            raise ValueError("retention and reserved journal space must have safe positive bounds")


class RetentionManager:
    def __init__(
        self,
        stores: Mapping[str, StoreRetention],
        *,
        usage: Callable[[Path], tuple[int, int]] | None = None,
        alert: Callable[[dict[str, object]], None] | None = None,
        retry_after: int = 5,
    ) -> None:
        if set(stores) != {"journal", "memory", "tickets", "traces", "prometheus"}:
            raise ValueError("retention must be declared separately for all five stores")
        self.stores = dict(stores)
        self.usage = usage or (lambda path: (shutil.disk_usage(path).used, shutil.disk_usage(path).total))
        self.alert = alert
        self.retry_after = retry_after

    def report(self) -> dict[str, object]:
        stores: dict[str, object] = {}
        for name, policy in self.stores.items():
            path = policy.path
            while not path.exists() and path.parent != path:
                path = path.parent
            used, total = self.usage(path)
            if total <= 0 or used < 0 or used > total:
                raise AdmissionRefused("storage_measurement_invalid", retry_after=self.retry_after)
            ratio = used / total
            state = "refuse" if ratio >= 0.95 else "alert" if ratio >= 0.80 else "ok"
            free = total - used
            if free < policy.reserved_journal_bytes:
                state = "refuse"
            stores[name] = {
                "used_bytes": used,
                "total_bytes": total,
                "used_percent": round(ratio * 100, 3),
                "state": state,
                "retention_seconds": policy.retention_seconds,
            }
            if state == "alert" and self.alert is not None:
                self.alert({"code": "disk_pressure_80", "store": name, "used_percent": round(ratio * 100, 3)})
        states = [value["state"] for value in stores.values()]
        status = "refuse" if "refuse" in states else "alert" if "alert" in states else "ok"
        return {"status": status, "stores": stores}

    def admit(self) -> None:
        report = self.report()
        refused = [name for name, value in report["stores"].items() if value["state"] == "refuse"]
        if refused:
            raise AdmissionRefused("disk_pressure_95", retry_after=self.retry_after)

    @staticmethod
    def safe_retention_candidate(path: Path, *, active_paths: set[Path]) -> bool:
        name = path.name.lower()
        if path in active_paths or name.endswith(("-wal", "-shm")) or name in {"tasks.sqlite", "checkpoint.json"}:
            return False
        return path.is_file() and not path.is_symlink()


__all__ = ["AdmissionRefused", "RetentionManager", "StoreRetention"]
