"""The part 3 CPU data gate and the live public/teacher/decontamination phase drivers.

``run_data_gate`` executes, on CPU only, with fixture rows and a scripted teacher (never model or corpus evidence):

1. **Public adapters.** Every inspected adapter adapts the fixture rows in ``tests/fixtures/whetstone/public_data``
   from files in its upstream format; accepted counts, reject codes, labels and splits must equal ``expected.json``.
   License refusals (CC-BY-NC excluded, undeclared license evaluation-only) and hash gates (a wrong hash, and a
   live-hashed file without its observed hash) are checked.
2. **Teacher.** Four training-only variants, N=4, through the real Steadyhand path on a CPU ``WhetstoneRuntime``:
   the scripted teacher answers in native Qwen3 text parsed by Toolsmith, with one passing candidate, one repaired
   output, one backend failure retried under a new attempt, and one oracle failure, secret or unknown effect per
   variant; one valid and one invalid paraphrase. Every model call holds a teacher lease; replay is effect-free; a
   rerun makes no model call.
3. **Decontamination.** The in-repository evaluation suites plus fixture stand-ins for BFCL, tau2, When2Call test and
   UltraChat test are indexed; planted exact, renamed-schema, identical-argument, 13-gram, MinHash, source-id,
   held-out-family, unmapped-family and validation-split rows are removed or quarantined; clean controls and the
   accepted teacher/public rows are kept; augmentation keeps a clean row and cannot launder an evaluation copy; the
   residual re-screen is empty; replay is effect-free.
4. **Mix.** A declared CPU subset of the ``mix``/``a10`` arm and an over-large arm: deterministic, no duplicates,
   prefixes, and an explicit ``insufficient_data`` shortfall.

The live drivers (``download_public``, ``public_phase``, ``teacher_phase``, ``evaluation_sources``,
``decontamination_phase``) are what the notebook's live cells call; they write local SSD records only.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..holdouts import ROOT, file_sha256

GATE_EVIDENCE = "cpu_control_not_a_model_or_corpus_result"
FIXTURES = ROOT / "tests" / "fixtures" / "whetstone"
ADAPTER_SOURCES = {"xlam": "xlam_fc_60k", "xlam_irrelevance": "xlam_irrelevance", "toolace": "toolace",
                   "hermes": "hermes_fc_v1", "glaive": "glaive_fc_v2", "when2call": "when2call_train",
                   "ultrachat": "ultrachat_200k"}
STAND_INS = ("bfcl", "tau2", "when2call_test", "ultrachat_test")


def fixture(*parts: str) -> Any:
    return json.loads(FIXTURES.joinpath(*parts).read_text(encoding="utf-8"))


# The scripted teacher (CPU only)


class ScriptedTeacherLlama:
    """A raw llama.cpp stand-in answering in native Qwen3 text for one candidate attempt. ``behavior`` is one of
    ``follow``, ``repaired``, ``backend_once``, ``skip_write``, ``secret``, ``unknown_effect``. Never model evidence."""

    def __init__(self, task: Any, behavior: str, attempt: int, counter: Counter) -> None:
        from steadyhand.eval.suite import ScriptedTaskModel

        self.scripted, self.behavior, self.attempt, self.counter = ScriptedTaskModel(task), behavior, attempt, counter
        self.task, self.calls = task, 0

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        from toolsmith.backends import LlamaCppConnectionError

        self.calls += 1
        self.counter["live"] += 1
        if settings.get("id_slot") is None:
            self.counter["unleased"] += 1
        payload = json.loads(prompt)
        messages = payload["messages"]
        if self.behavior == "backend_once" and self.attempt == 0:
            raise LlamaCppConnectionError("scripted connection reset")
        if self.behavior == "unknown_effect" and self.calls == 2:
            raise RuntimeError("scripted tool runner vanished after a write")
        if self.behavior == "repaired" and self.calls == 1:
            return self._reply('<tool_call>{"name": "broken"</tool_call>')
        if self.behavior == "skip_write":
            return self._reply("I took care of it.")
        last = messages[-1] if messages else {}
        if last.get("role") == "user" and str(last.get("content", "")).startswith("The previous model response was invalid"):
            messages = messages[:-2]
        turn = self.scripted.complete(messages, payload.get("tools") or [])
        if turn.tool_calls:
            text = "".join("<tool_call>\n" + json.dumps({"name": call.name, "arguments": json.loads(call.arguments)},
                                                         ensure_ascii=False) + "\n</tool_call>" for call in turn.tool_calls)
        else:
            text = turn.content or ""
            if self.behavior == "secret":
                text = "Done. hf_" + "Z" * 32
        return self._reply(text)

    @staticmethod
    def _reply(text: str) -> dict[str, Any]:
        return {"content": text, "tokens_evaluated": 80, "tokens_predicted": max(1, len(text) // 4), "stop": True}


def scripted_client_factory(behaviors: Callable[[Any, int], str], counter: Counter, *, renderer: Any = None) -> Callable[..., Any]:
    """Real ``SteadyhandClient`` over a real ``ToolsmithService`` whose raw client is the recorded scripted teacher."""
    from plumbline.eval.runner import EchoRenderer
    from steadyhand.client import SteadyhandClient, worker_service
    from toolsmith.protocols import QWEN3_PROFILE

    from ..replay import RecordedLlamaClient

    def factory(*, variant: Any, index: int, seed: int, calls_path: Path, config: Any) -> Any:
        attempt = int(calls_path.stem.rsplit("_a", 1)[1])
        raw = ScriptedTeacherLlama(variant.task, behaviors(variant, index), attempt, counter)
        service = worker_service(RecordedLlamaClient(raw, calls_path), renderer or EchoRenderer(), QWEN3_PROFILE)
        return SteadyhandClient(service, max_tokens=config.max_tokens, temperature=config.temperature, seed=seed,
                                enable_thinking=False)

    return factory


def scripted_paraphraser(cases: Mapping[str, Any], runtime: Any, counter: Counter) -> Callable[[Any], str]:
    """Each paraphrase call holds a teacher lease of the phase's one admission path."""
    def paraphrase(variant: Any) -> str:
        owner = f"paraphrase/{variant.variant_id}"
        try:
            with runtime.leased(owner, "teacher"):
                counter["paraphrase"] += 1
                return cases[variant.template_id].format(**variant.values)
        finally:
            runtime.end_owner(owner)

    return paraphrase


# CPU gate steps


def public_gate(root: Path) -> dict[str, Any]:
    from ..decontaminate import load_mix
    from ..holdouts import load_holdout
    from ..public_data import PublicDataError, build_public, load_sources, read_records, verify_file

    holdout = load_holdout()
    screen = load_mix(holdout=holdout).section("decontamination")["public_screen"]
    sources = load_sources()
    rows, expected = fixture("public_data", "rows.json"), fixture("public_data", "expected.json")
    files: dict[str, dict[str, dict[str, Any]]] = {}
    for adapter, key in ADAPTER_SOURCES.items():
        suffix = ".jsonl" if adapter in ("when2call", "ultrachat") else ".json"
        path = root / "cache" / key / f"rows{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".jsonl":
            path.write_text("".join(json.dumps(row) + "\n" for row in rows[adapter]), encoding="utf-8")
        else:
            path.write_text(json.dumps(rows[adapter]), encoding="utf-8")
        files[key] = {path.name: {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path),
                                  "hash_source": "cpu_fixture"}}
    chosen = {key: sources[key] for key in (*ADAPTER_SOURCES.values(), "apigen_mt_5k", "nexusraven_eval")}
    manifest = build_public(chosen, files, root / "public", holdout=holdout, screen=screen, evidence_class="cpu_control")
    summaries = {adapter: manifest["sources"][key]["records"] for adapter, key in ADAPTER_SOURCES.items()}
    for adapter, summary in summaries.items():
        want = expected["adapters"][adapter]
        got = {name: summary[name] for name in want}
        if got != want:
            raise ValueError(f"public adapter gate failed for {adapter}: {got} != {want}")
    refusals = {key: manifest["sources"][key]["reason"] for key in ("apigen_mt_5k", "nexusraven_eval")}
    if refusals != {"apigen_mt_5k": "ineligible:license_non_commercial", "nexusraven_eval": "ineligible:license_undeclared"}:
        raise ValueError("license refusals differ")
    probe = root / "hash-probe.bin"
    probe.write_bytes(b"public data hash gate")
    gates = {}
    for name, pin, observed in (("wrong_hash", {"bytes": None, "sha256": "0" * 64}, None),
                                ("missing_live_hash", {"bytes": None, "sha256": None,
                                                       "hash_policy": "authorized_live_download"}, None)):
        try:
            verify_file(probe, pin, observed)
            gates[name] = "accepted"
        except PublicDataError:
            gates[name] = "refused"
    if gates != {"wrong_hash": "refused", "missing_live_hash": "refused"}:
        raise ValueError("public hash gates did not refuse")
    records = [record for key in ADAPTER_SOURCES.values()
               for record in read_records(root / "public" / f"{key}.jsonl") if not record["reject_code"]]
    return {"passed": True, "adapters": summaries, "license_refusals": refusals, "hash_gates": gates,
            "manifest_sha256": manifest["sha256"], "records": records}


def teacher_gate(root: Path, runtime: Any) -> dict[str, Any]:
    from ..holdouts import load_holdout
    from ..profiles import load_lock
    from ..teacher import TeacherConfig, expand_variants, load_teacher, read_accepted, replay_teacher, run_teacher

    cases = fixture("teacher", "cases.json")
    holdout = load_holdout()
    declaration = load_teacher(holdout=holdout)
    config = TeacherConfig.from_declaration(declaration, load_lock(), capability=cases["capability"],
                                            evidence_class="cpu_control")
    variants = [next(v for v in expand_variants(declaration, holdout) if v.template_id == template)
                for template in cases["templates"]]
    behaviors = cases["behaviors"]

    def behavior(variant: Any, index: int) -> str:
        return behaviors.get(variant.template_id, {}).get(str(index)) or behaviors["default"][str(index)]

    counter: Counter = Counter()
    factory = scripted_client_factory(behavior, counter)
    paraphraser = scripted_paraphraser(cases["paraphrases"], runtime, counter)
    report = run_teacher(root, declaration, config, variants, client_factory=factory, holdout=holdout, runtime=runtime,
                         paraphraser=paraphraser, episode_workers=2)
    calls = dict(counter)
    if report["outcomes"] != cases["expected"]["outcomes"] or report["reasons"] != cases["expected"]["reasons"]:
        raise ValueError(f"teacher gate outcomes differ: {report['outcomes']} {report['reasons']}")
    if report["paraphrases"] != cases["expected"]["paraphrases"]:
        raise ValueError(f"teacher gate paraphrases differ: {report['paraphrases']}")
    leased = runtime.stats()["whetstone_calls_by_purpose"].get("teacher", 0)
    if calls.get("unleased") or leased < calls["paraphrase"] + report["candidates"]:
        raise ValueError("a teacher call was not leased")
    replayed = replay_teacher(root, variants + [v for v in _children(root, variants)], config, holdout=holdout)
    if not replayed["ok"]:
        raise ValueError(f"teacher replay failed at {replayed['first_difference']}")
    before = dict(counter)
    run_teacher(root, declaration, config, variants, client_factory=factory, holdout=holdout, runtime=runtime,
                paraphraser=paraphraser, episode_workers=2)
    if dict(counter) != before:
        raise ValueError("a resumed teacher run made a model call")
    return {"passed": True, "yield": report, "model_calls": calls, "leased_teacher_calls": leased,
            "replay": {key: replayed[key] for key in ("ok", "effects", "checked", "accepted")},
            "resume_live_calls": 0, "records": read_accepted(root)}


def _children(root: Path, variants: Sequence[Any]) -> list[Any]:
    from ..teacher import _read_jsonl, paraphrase_variant

    by_id = {variant.variant_id: variant for variant in variants}
    return [paraphrase_variant(by_id[row["variant_id"]], row["text"]) for row in _read_jsonl(root / "paraphrases.jsonl")
            if row["reason"] is None and row["variant_id"] in by_id]


def stand_in_sources(config: Any) -> dict[str, tuple[list[Any], dict[str, Any]]]:
    from ..decontaminate import generic_views

    rows = fixture("decontamination", "eval_rows.json")
    digest = file_sha256(FIXTURES / "decontamination" / "eval_rows.json")
    return {name: (generic_views(name, rows[name]), {"files": {"tests/fixtures/whetstone/decontamination/eval_rows.json": digest},
                                                     "rows": len(rows[name]), "stand_in": "cpu_fixture"})
            for name in STAND_INS}


def repository_sources(config: Any) -> dict[str, tuple[list[Any], dict[str, Any]]]:
    from ..decontaminate import repository_views

    return {name: repository_views(name, spec) for name, spec in config.document["evaluation_sources"].items()
            if spec["kind"] == "repository"}


def decontamination_gate(root: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from ..decontaminate import (
        DecontaminationConfig, augment, build_index, decide, holdout_decision, load_mix, open_index,
        replay_decontamination, run_decontamination, validate_report,
    )
    from ..holdouts import load_holdout

    holdout = load_holdout()
    config = DecontaminationConfig.from_declaration(load_mix(holdout=holdout), holdout)
    sources = {**repository_sources(config), **stand_in_sources(config)}
    manifest = build_index(root / "index", sources, config)
    planted = fixture("decontamination", "planted.json")["rows"]
    candidates = [*records, *(item["record"] for item in planted)]
    with open_index(root / "index", config) as index:
        report = run_decontamination(candidates, index, holdout, root / "screen", evidence_class="cpu_control")
        decisions = [json.loads(line) for line in (root / "screen" / "decisions.jsonl").read_text().splitlines()]
        by_row = {item["row_id"]: item for item in decisions}
        planted_results = {}
        for item in planted:
            decision = by_row[item["record"]["row_sha256"]]
            planted_results[item["name"]] = decision["reason"] or "accepted"
            if decision["decision"] != item["expected"]:
                raise ValueError(f"decontamination gate failed for {item['name']}: {decision['decision']}")
        for record in records:
            status, _ = holdout_decision(record, holdout)
            if by_row[str(record["row_sha256"])]["decision"] != status:
                raise ValueError("a teacher or public row was not decided by the family holdout alone")
        clean = next(item["record"] for item in planted if item["name"] == "clean_public")
        copy = next(item["record"] for item in planted if item["name"] == "exact_eval_copy")
        augmented_clean, _ = augment(clean, seed="ws3-gate")
        augmented_copy, _ = augment(copy, seed="ws3-gate")
        augmentation = {"clean": decide(augmented_clean, index, holdout)["decision"],
                        "evaluation_copy": decide(augmented_copy, index, holdout)["decision"]}
    if augmentation != {"clean": "accepted", "evaluation_copy": "contaminated"}:
        raise ValueError(f"augmentation recurrence failed: {augmentation}")
    validate_report(report)
    if report["verdict"] != "zero" or report["residual_hits"]:
        raise ValueError("the CPU contamination report is not zero after removal")
    replayed = replay_decontamination(root / "screen", candidates, root / "index", config, holdout)
    if not replayed["ok"]:
        raise ValueError(f"decontamination replay failed at {replayed['first_difference']}")
    from ..public_data import read_records

    return {"passed": True, "verdict": report["verdict"], "decisions": report["decisions"], "reasons": report["reasons"],
            "layer_hits": report["layer_hits"], "planted": planted_results, "augmentation": augmentation,
            "index_rows": manifest["rows"], "stand_ins": list(STAND_INS), "report_sha256": report["sha256"],
            "replay": {key: replayed[key] for key in ("ok", "effects", "rows")},
            "kept": list(read_records(root / "screen" / "kept.jsonl"))}


def mix_gate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from ..decontaminate import load_mix
    from ..mix import MixConfig, eligible, select

    declaration = load_mix()
    document = declaration.section("mix")
    rows = [dict(record, sample_id=record["row_sha256"]) for record in records]
    small, small_manifest = select(rows, MixConfig(document, declaration.file_sha256, "mix", "a10", 6, subset="cpu"))
    larger, larger_manifest = select(rows, MixConfig(document, declaration.file_sha256, "mix", "a10", 12, subset="cpu"))
    own, own_manifest = select(rows, MixConfig(document, declaration.file_sha256, "own_only", "a0", 12, subset="cpu"))
    _, full = select(rows + rows, MixConfig(document, declaration.file_sha256, "mix", "a10", 1000))
    keys = [item["sample_id"] for item in larger]
    eligible_rows = sum(1 for row in rows if eligible(row, document))
    if len(keys) != len(set(keys)) or full["duplicates_refused"] != eligible_rows or full["status"] != "insufficient_data":
        raise ValueError("the mixer duplicated rows or hid a shortfall")
    smaller_by_category = Counter(_category(item) for item in small)
    if all(smaller_by_category[name] <= larger_manifest["actual"].get(name, 0) for name in smaller_by_category) and \
            not {item["sample_id"] for item in small} <= set(keys):
        raise ValueError("a smaller arm is not a prefix subset of a larger arm")
    if select(rows, MixConfig(document, declaration.file_sha256, "mix", "a10", 12, subset="cpu"))[1] != larger_manifest:
        raise ValueError("the mix is not deterministic")
    return {"passed": True, "arms": {item["label"]: {key: item[key] for key in ("targets", "actual", "status", "reason")}
                                     for item in (small_manifest, larger_manifest, own_manifest, full)}}


def _category(record: Mapping[str, Any]) -> str | None:
    from ..mix import category_of

    return category_of(record)


def run_data_gate() -> dict[str, Any]:
    from .contract_gate import cpu_runtime

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        public = public_gate(root / "public-gate")
        with cpu_runtime() as runtime:
            teacher = teacher_gate(root / "teacher", runtime)
        records = public["records"] + teacher["records"]
        decontamination = decontamination_gate(root / "decontamination", records)
        mix = mix_gate(decontamination["kept"])
        return {"passed": True, "evidence": GATE_EVIDENCE, "live_results": "not_run", "m4": "not_run", "m5": "not_run",
                "public": {key: public[key] for key in ("adapters", "license_refusals", "hash_gates")},
                "teacher": {key: teacher[key] for key in ("yield", "model_calls", "leased_teacher_calls", "replay",
                                                          "resume_live_calls")},
                "decontamination": {key: value for key, value in decontamination.items() if key != "kept"},
                "mix": mix["arms"], "kept_rows": len(decontamination["kept"])}


# Live drivers


def download_public(sources: Mapping[str, Any], cache: str | Path, *, token: str | None, http: Any = None,
                    recorded: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """Verified files per source and the failures by source (a gated or mismatched source never blocks the others).
    ``recorded`` holds observed live hashes from an earlier authorized download, which later reads must match."""
    from ..public_data import PublicDataError, download_file, resolve_files, verify_file

    files: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    for key, source in sorted(sources.items()):
        role, reason = source.eligibility()
        if role == "excluded" or (role == "eval_only" and source.adapter is None):
            failures[key] = reason or "ineligible"
            continue
        try:
            pins = resolve_files(source, token=token, http=http)
            out = {}
            for name, pin in sorted(pins.items()):
                previous = ((recorded or {}).get(key) or {}).get(name)
                target = Path(cache) / source.key / source.revision / name
                if previous and target.is_file():
                    out[name] = {"path": str(target), **verify_file(target, pin, previous["sha256"]),
                                 "hash_source": previous["hash_source"], "reused": True}
                else:
                    out[name] = download_file(source, name, pin, cache, token=token, http=http)
            files[key] = out
        except PublicDataError as exc:
            failures[key] = exc.field
    return files, failures


def public_phase(root: str | Path, *, token: str | None, cache: str | Path, http: Any = None) -> dict[str, Any]:
    """Download, verify and adapt every licensed source into ``root`` (live). Missing xLAM authorization is explicit."""
    from ..decontaminate import load_mix
    from ..holdouts import load_holdout
    from ..public_data import build_public, license_manifest, load_sources

    root = Path(root)
    if (root / "public.json").is_file():
        return verify_public(root)
    holdout = load_holdout()
    screen = load_mix(holdout=holdout).section("decontamination")["public_screen"]
    sources = load_sources()
    recorded_path = root / "downloads.json"
    recorded = json.loads(recorded_path.read_text(encoding="utf-8")) if recorded_path.is_file() else None
    files, failures = download_public(sources, cache, token=token, http=http, recorded=recorded)
    root.mkdir(parents=True, exist_ok=True)
    recorded_path.write_text(json.dumps({key: {name: {k: item[k] for k in ("bytes", "sha256", "hash_source")}
                                               for name, item in value.items()} for key, value in files.items()},
                                        indent=1, sort_keys=True) + "\n", encoding="utf-8")
    training = {key: source for key, source in sources.items() if source.eligibility()[0] == "train"}
    out = root / "public"
    if out.exists():
        import shutil

        shutil.rmtree(out)  # an adaptation interrupted before public.json was committed is redone from verified files
    manifest = build_public(training, files, out, holdout=holdout, screen=screen, evidence_class="live")
    manifest["failures"] = failures
    manifest["licenses"] = license_manifest(sources)
    manifest["eval_only_files"] = {key: {name: {k: item[k] for k in ("bytes", "sha256", "hash_source")}
                                         for name, item in files[key].items()}
                                   for key in ("when2call_test", "ultrachat_test") if key in files}
    manifest["sha256"] = canonical_hash({key: value for key, value in manifest.items() if key != "sha256"})
    (root / "public.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_public(root: str | Path) -> dict[str, Any]:
    """Resume: the committed public manifest and every adapted file it names, re-hashed (no download, no rewrite)."""
    root = Path(root)
    manifest = json.loads((root / "public.json").read_text(encoding="utf-8"))
    body = {key: value for key, value in manifest.items() if key != "sha256"}
    if canonical_hash(body) != manifest["sha256"]:
        raise ValueError("public.json does not match its own hash")
    for key, entry in manifest["sources"].items():
        records = entry.get("records")
        if records and file_sha256(root / "public" / records["path"]) != records["sha256"]:
            raise ValueError(f"public/{records['path']} differs from the public manifest")
    return {**manifest, "resumed": True}


def eval_only_files(public_root: str | Path, cache: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    """The evaluation-only test files recorded by ``public_phase``, re-verified against their observed hashes."""
    from ..public_data import load_sources, verify_file

    manifest = json.loads((Path(public_root) / "public.json").read_text(encoding="utf-8"))
    sources = load_sources()
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, files in (manifest.get("eval_only_files") or {}).items():
        source = sources[key]
        out[key] = {}
        for name, item in files.items():
            path = Path(cache) / key / source.revision / name
            pin = {"bytes": item["bytes"], "sha256": None, "hash_policy": "authorized_live_download"}
            verify_file(path, pin, item["sha256"])
            out[key][name] = {"path": str(path), "sha256": item["sha256"]}
    return out


def evaluation_sources(config: Any, *, cache: str | Path, public_files: Mapping[str, Mapping[str, Any]],
                       bfcl_checkout: str | Path | None, tau2_checkout: str | Path | None) -> dict[str, Any]:
    """Every evaluation source that can be indexed now; the rest stay ``not_indexed`` and block a zero verdict."""
    from plumbline.eval.datasets import load_lock as plumbline_lock

    from ..decontaminate import bfcl_views, generic_views, tau2_views
    from ..public_data import PublicDataError, iter_rows

    sources = repository_sources(config)
    lock = plumbline_lock()
    if bfcl_checkout:
        sources["bfcl"] = bfcl_views("bfcl", bfcl_checkout, lock)
    if tau2_checkout:
        sources["tau2"] = tau2_views("tau2", tau2_checkout, lock)
    for name in ("when2call_test", "ultrachat_test"):
        files = public_files.get(name) or {}
        if not files:
            continue
        try:
            rows = [row for item in files.values() for row in iter_rows(item["path"])]
        except (PublicDataError, ValueError, OSError):
            continue  # unreadable here (for example parquet without pyarrow): stays not_indexed and blocks zero
        sources[name] = (generic_views(name, rows), {"files": {k: v["sha256"] for k, v in files.items()},
                                                     "rows": len(rows)})
    return sources


def teacher_phase(root: str | Path, *, client_factory: Callable[..., Any], paraphraser: Callable[[Any], Any] | None,
                  runtime: Any, capability: Mapping[str, Any], candidates: int | None = None,
                  episode_workers: int = 1, templates: Sequence[str] | None = None,
                  variant_limit: int | None = None) -> dict[str, Any]:
    """Frozen local-teacher generation with complete records, then the effect-free replay (live)."""
    from ..holdouts import load_holdout
    from ..profiles import load_lock
    from ..teacher import TeacherConfig, expand_variants, load_teacher, replay_teacher, run_teacher

    holdout = load_holdout()
    declaration = load_teacher(holdout=holdout)
    config = TeacherConfig.from_declaration(declaration, load_lock(), capability=capability, candidates=candidates)
    variants = [variant for variant in expand_variants(declaration, holdout)
                if templates is None or variant.template_id in templates]
    if variant_limit is not None:
        variants = sorted(variants, key=lambda variant: canonical_hash(variant.variant_id))[:variant_limit]
    report = run_teacher(root, declaration, config, variants, client_factory=client_factory, holdout=holdout,
                         runtime=runtime, paraphraser=paraphraser, episode_workers=episode_workers)
    replayed = replay_teacher(root, variants + _children(Path(root), variants), config, holdout=holdout)
    report["replay"] = {key: replayed.get(key) for key in ("ok", "first_difference", "effects", "checked")}
    report["scope"] = "declared_subset" if templates or variant_limit else "all_templates"
    return report


def decontamination_phase(root: str | Path, record_paths: Sequence[str | Path], sources: Mapping[str, Any], *,
                          reviews_path: str | Path | None = None, runtime: Any = None) -> dict[str, Any]:
    """Index, screen, re-screen and replay (live)."""
    from ..decontaminate import (
        DecontaminationConfig, build_index, load_mix, open_index, replay_decontamination, run_decontamination,
    )
    from ..holdouts import load_holdout
    from ..public_data import read_records

    root = Path(root)
    holdout = load_holdout()
    config = DecontaminationConfig.from_declaration(load_mix(holdout=holdout), holdout)
    if not (root / "index" / "manifest.json").is_file():
        build_index(root / "index", sources, config)
    records = [record for path in record_paths for record in read_records(path) if not record.get("reject_code")]
    with open_index(root / "index", config) as index:
        report = run_decontamination(records, index, holdout, root / "screen", reviews_path=reviews_path,
                                     runtime=runtime)
    replayed = replay_decontamination(root / "screen", records, root / "index", config, holdout, reviews_path=reviews_path)
    return {**{key: report[key] for key in ("verdict", "blocks_training", "decisions", "reasons", "layer_hits", "rows",
                                            "sha256")},
            "not_indexed": report["index"]["not_indexed"], "replay": {key: replayed.get(key) for key in
                                                                      ("ok", "first_difference", "effects")}}


__all__ = [
    "ADAPTER_SOURCES",
    "GATE_EVIDENCE",
    "ScriptedTeacherLlama",
    "decontamination_gate",
    "decontamination_phase",
    "download_public",
    "eval_only_files",
    "evaluation_sources",
    "mix_gate",
    "public_gate",
    "public_phase",
    "run_data_gate",
    "scripted_client_factory",
    "scripted_paraphraser",
    "teacher_gate",
    "teacher_phase",
    "verify_public",
]
