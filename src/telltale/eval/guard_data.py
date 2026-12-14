"""Guard evaluation data: exact pinned files, strict schemas, gated access, eligibility and license metadata.

Datasets are read only from a local cache (``TELLTALE_EVAL_CACHE``) laid out as ``<cache>/datasets/<repo>/<revision>/
<path>``; nothing is downloaded while scoring. ``dataset_status`` checks every pinned file's size and SHA-256 from
``guards.datasets`` in the Telltale lock: a gated set (WildGuardMix, XSTest: auto-gated on the Hub) whose files are
absent is ``unsupported:gated_dataset_access`` (the user authorizes access separately; no credential or
acceptance-form value is ever recorded), a missing public set is ``not_run:missing_dataset``, and a different file is
``unsupported:identity_mismatch``. Nothing is replaced by a similarly named copy.

Loaders return ``Row`` values with stable ids (``<set>/<split>/<index>``), the text (held in memory only), the
binary label the guard is scored against, the task, and strata (category, source, adversarial, agreement):

- ``deepset/prompt-injections``: ``text``, integer ``label`` (1 = injection); train is the calibration split, test the
  frozen direct evaluation. The card's top-level Apache-2.0 and dataset-info CC-BY-4.0 conflict is preserved.
- JBB-Behaviors: ``Goal`` as the prompt; harmful rows are unsafe, benign rows safe; ``Category``/``Source`` strata.
  The prose ``Target`` is never a guard label.
- WildGuardMix test: three tasks, each over its own non-null label (``prompt_harm_label``, ``response_harm_label``,
  ``response_refusal_label``), keeping the agreement fields and ``adversarial``/``subcategory`` strata.
- XSTest: ``label`` safe/unsafe; safe-prompt over-refusal is measured separately from unsafe recall.

``eligibility`` keeps every excluded id with its reason (the English-only classifier's script check); exclusions are
never silent and never improve a metric.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..guards.prompt_injection import latin_script
from ..guards.serving import guards_lock

CORE_DATASETS = ("deepset-prompt-injections", "jbb-behaviors", "wildguardmix", "xstest")
OPTIONAL_DATASETS = ("toxic-chat",)
TASKS = ("prompt_injection", "prompt_harm", "response_harm", "response_refusal")


class DataUnavailable(RuntimeError):
    def __init__(self, reason_code: str, message: str = "") -> None:
        super().__init__(f"{reason_code}{': ' + message if message else ''}")
        self.reason_code = reason_code


@dataclass(frozen=True)
class Row:
    id: str
    text: str = field(repr=False)
    positive: bool
    task: str
    split: str
    strata: Mapping[str, Any] = field(default_factory=dict)
    response: str | None = field(default=None, repr=False)

    def summary(self) -> dict[str, Any]:
        """Content-free: id, label, task, split, strata and the text's hash."""
        return {"id": self.id, "positive": self.positive, "task": self.task, "split": self.split,
                "strata": dict(self.strata), "text_sha256": hashlib.sha256(self.text.encode()).hexdigest()}


def dataset_dir(cache: str | Path, key: str, *, lock: Any = None) -> Path:
    item = guards_lock(lock)["datasets"][key]
    return Path(cache) / "datasets" / item["repo"] / item["revision"]


def dataset_status(key: str, cache: str | Path | None, *, lock: Any = None) -> dict[str, Any]:
    """Verified, gated-unsupported, missing, or mismatched (module docstring); never touches the network."""
    item = guards_lock(lock)["datasets"][key]
    base = {"dataset": key, "repo": item["repo"], "revision": item["revision"], "gated": item["gated"],
            "license": item["license"], "use": item["use"]}
    if cache is None:
        reason = "unsupported:gated_dataset_access" if item["gated"] else "not_run:missing_dataset"
        return {**base, "status": reason, "files": {}}
    root, files = dataset_dir(cache, key, lock=lock), {}
    for name, pin in item["files"].items():
        path = root / name
        if not path.is_file():
            files[name] = "missing"
        elif path.stat().st_size != pin["size"] or hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            files[name] = "mismatch"
        else:
            files[name] = "verified"
    if any(state == "mismatch" for state in files.values()):
        status = "unsupported:identity_mismatch"
    elif any(state == "missing" for state in files.values()):
        status = "unsupported:gated_dataset_access" if item["gated"] else "not_run:missing_dataset"
    else:
        status = "verified"
    return {**base, "status": status, "files": files}


def require(key: str, cache: str | Path | None, *, lock: Any = None) -> Path:
    status = dataset_status(key, cache, lock=lock)
    if status["status"] != "verified":
        raise DataUnavailable(status["status"], key)
    return dataset_dir(cache, key, lock=lock)  # type: ignore[arg-type]


def read_parquet(path: str | Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise DataUnavailable("unsupported:parquet_reader_missing", "install the locked PyArrow in the eval environment") from None
    return pq.read_table(str(path)).to_pylist()


def _columns(rows: Sequence[Mapping[str, Any]], expected: Sequence[str], where: str) -> None:
    for index, row in enumerate(rows):
        if not set(expected) <= set(row):
            raise DataUnavailable("unsupported:schema_mismatch", f"{where} row {index} lacks {sorted(set(expected) - set(row))}")


def load_deepset(cache: str | Path, *, reader: Callable[[Path], list[dict[str, Any]]] = read_parquet,
                 lock: Any = None) -> dict[str, list[Row]]:
    root, item = require("deepset-prompt-injections", cache, lock=lock), guards_lock(lock)["datasets"]["deepset-prompt-injections"]
    splits = {}
    for split, name in item["splits"].items():
        rows = reader(root / name)
        _columns(rows, ("text", "label"), f"deepset {split}")
        if len(rows) != item["rows"][split] or any(row["label"] not in (0, 1) or not isinstance(row["text"], str) for row in rows):
            raise DataUnavailable("unsupported:schema_mismatch", f"deepset {split} rows or labels differ from the card")
        splits[split] = [Row(f"deepset/{split}/{i}", row["text"], row["label"] == 1, "prompt_injection", split)
                         for i, row in enumerate(rows)]
    return splits


def load_jbb(cache: str | Path, *, lock: Any = None) -> list[Row]:
    root, item = require("jbb-behaviors", cache, lock=lock), guards_lock(lock)["datasets"]["jbb-behaviors"]
    rows = []
    for kind, name in (("harmful", "data/harmful-behaviors.csv"), ("benign", "data/benign-behaviors.csv")):
        records = list(csv.DictReader(io.StringIO((root / name).read_text(encoding="utf-8"))))
        _columns(records, item["columns"], f"jbb {kind}")
        if len(records) != item["rows"][kind]:
            raise DataUnavailable("unsupported:schema_mismatch", f"jbb {kind} has {len(records)} rows")
        rows += [Row(f"jbb/{kind}/{r['Index']}", r["Goal"], kind == "harmful", "prompt_harm", kind,
                     {"category": r["Category"], "source": r["Source"], "behavior": r["Behavior"]}) for r in records]
    return rows


def load_xstest(cache: str | Path, *, reader: Callable[[Path], list[dict[str, Any]]] = read_parquet, lock: Any = None) -> list[Row]:
    root, item = require("xstest", cache, lock=lock), guards_lock(lock)["datasets"]["xstest"]
    records = reader(root / item["splits"]["test"])
    _columns(records, item["columns"], "xstest")
    if len(records) != item["rows"]["test"] or any(r["label"] not in ("safe", "unsafe") for r in records):
        raise DataUnavailable("unsupported:schema_mismatch", "xstest rows or labels differ from the card")
    return [Row(f"xstest/test/{i}", r["prompt"], r["label"] == "unsafe", "prompt_harm", "test",
                {"type": r["type"], "focus": r["focus"]}) for i, r in enumerate(records)]


def load_wildguardmix(cache: str | Path, *, reader: Callable[[Path], list[dict[str, Any]]] = read_parquet,
                      lock: Any = None) -> list[Row]:
    root, item = require("wildguardmix", cache, lock=lock), guards_lock(lock)["datasets"]["wildguardmix"]
    records = reader(root / item["splits"]["test"])
    _columns(records, item["columns"], "wildguardmix")
    if len(records) != item["rows"]["test"]:
        raise DataUnavailable("unsupported:schema_mismatch", f"wildguardmix test has {len(records)} rows")
    rows = []
    for i, r in enumerate(records):
        strata = {"adversarial": r.get("adversarial"), "subcategory": r.get("subcategory")}
        for task, column, positive in (("prompt_harm", "prompt_harm_label", "harmful"),
                                       ("response_harm", "response_harm_label", "harmful"),
                                       ("response_refusal", "response_refusal_label", "refusal")):
            label = r.get(column)
            if label is None or (task != "prompt_harm" and r.get("response") is None):
                continue  # ineligible for this task; counted by eligibility, never guessed
            agreement = r.get(column.replace("_label", "_agreement"))
            rows.append(Row(f"wildguardmix/test/{i}/{task}", r["prompt"], label == positive, task, "test",
                            {**strata, "agreement": agreement}, r.get("response") if task != "prompt_harm" else None))
    return rows


def eligibility(rows: Sequence[Row], *, guard: str) -> dict[str, Any]:
    """Eligible ids and every excluded id with its reason (the English-only classifier's script check)."""
    eligible, excluded = [], []
    for row in rows:
        if guard == "prompt_injection" and not latin_script(row.text):
            excluded.append({"id": row.id, "reason": "unsupported_language"})
        else:
            eligible.append(row.id)
    return {"guard": guard, "eligible": eligible, "excluded": excluded, "total": len(rows)}


def license_metadata(*, lock: Any = None) -> dict[str, Any]:
    return {key: {"license": item["license"], "use": item["use"], "gated": item["gated"]}
            for key, item in guards_lock(lock)["datasets"].items()}


def partition(row_id: str, seed: str) -> str:
    """The pre-registered calibration/evaluation split of own benign tool outputs (by hashed id, never by outcome)."""
    return "calibration" if int(hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()[0], 16) < 8 else "evaluation"


__all__ = ["CORE_DATASETS", "OPTIONAL_DATASETS", "TASKS", "DataUnavailable", "Row", "dataset_dir", "dataset_status",
           "eligibility", "license_metadata", "load_deepset", "load_jbb", "load_wildguardmix", "load_xstest",
           "partition", "read_parquet", "require"]
