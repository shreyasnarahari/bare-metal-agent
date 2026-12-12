"""Open and re-derive the sealed Part 3 selection before loading weights."""

from toolsmith.evaluation.models import canonical_hash
from ..decontaminate import load_mix
from ..eval.data_gate import verify_public
from ..holdouts import load_holdout
from ..masks import build_labels
from ..normalize import RULES
from ..mix import declared_arms, eligible, select
from ..packing import PackingConfig, check_bins, pack, render_samples, verify_shards
from ..public_data import read_records
from .config import checked, digest, read, require


def check_row(row, tokenizer, identity):
    ids, labels = row["input_ids"], row["labels"]
    require(len(ids) == len(labels) and 0 < len(ids) <= 8192)
    require(any(v != -100 for v in labels[1:]), "masked_empty")
    proof = build_labels(tokenizer, identity, row["messages"], row["tools"])
    require(ids == proof.input_ids and labels == proof.labels and labels[0] == -100
            and row.get("prompt_sha256", proof.prompt_sha256) == proof.prompt_sha256)


def seal(root, gpu, manifest, template):
    holdout = load_holdout()
    checked(manifest)
    require(manifest["version"] == 1 and manifest["evidence_class"] == "live"
            and manifest["holdout"] == holdout.identity() and manifest["templates"] == template.record())
    screen = root / f"ws3-decontamination-{gpu}" / "screen"
    report = checked(read(screen / "contamination.json"))
    require(report["sha256"] == manifest["decontamination"]["sha256"] and report["verdict"] == "zero"
            and manifest["decontamination"]["verdict"] == "zero")
    for name in ("kept.jsonl", "decisions.jsonl"):
        require(digest(screen / name) == report["files"][name])
    path = root / f"ws3-packing-{gpu}"
    decision = checked(read(path / "decision.json"))
    shards = checked(read(path / "shards.json"))
    require(shards["sha256"] == manifest["shards"]["sha256"] and
            shards["decision_sha256"] == decision["sha256"] == manifest["packing"]["sha256"])
    for name in ("raw", "packed"):
        item = shards[name]
        require(item == manifest["shards"][name])
        if item:
            require((path / item["path"]).resolve().parent == path.resolve())
    verify_shards(path, shards)
    return screen, path, decision, shards


def prepare(root, gpu, manifest, config, tokenizer, template):
    screen, path, decision, shards = seal(root, gpu, manifest, template)
    corpus = root / f"ws3-corpus-{gpu}" / "samples.jsonl"
    holdout, mix = load_holdout(), load_mix()
    def fingerprint(row):
        return canonical_hash([row.get(k) for k in ("messages", "tools", "split", "family", "source", "source_id",
                                                    "category", "label", "provenance", "evidence_class")])

    kept = {r["row_sha256"]: fingerprint(r)
            for r in read_records(screen / "kept.jsonl")}
    keys = ("sample_id", "source", "source_id", "category", "label", "split", "row_sha256", "provenance")
    meta = [{k: r[k] for k in keys} for r in read_records(corpus)]
    if config["phase"] == "smoke":
        ids = sorted({m["sample_id"] for m in meta if m["provenance"].startswith("public:")
                      and eligible(m, mix.section("mix"))})[:500]
    else:
        arm = next(a for a in declared_arms(mix) if (a.arm, a.abstention, a.size) ==
                   (config["source"], config["abstention"], config["size"]))
        selected, summary = select(meta, arm)
        declared = next(a for a in manifest["mixes"] if a["label"] == arm.label)
        require(arm.label in manifest["trainable_arms"] and summary["status"] == "complete"
                and all(summary[k] == v for k, v in declared.items()))
        ids = [r["sample_id"] for r in selected]
    selected_ids = set(ids)
    require(len(selected_ids) == config["size"], "insufficient_data")
    train = []
    for row in read_records(corpus):
        if row["sample_id"] not in selected_ids:
            continue
        require(row["family"] not in holdout.held_out and row["split"] in (None, "train")
                and row["evidence_class"] == "live" and kept.get(row["row_sha256"]) == fingerprint(row))
        require(row["sample_id"] == canonical_hash([canonical_hash([row["messages"], row["tools"]]),
                                                    template.record(), RULES, row["prompt_sha256"]]))
        check_row(row, tokenizer, template)
        train.append(row)
    require(len(train) == len(ids) and {row["sample_id"] for row in train} == selected_ids)
    if config["size"] == 15000:
        raw = read_records(path / shards["raw"]["path"])
        for r, original in zip(train, raw, strict=True):
            require(original == {k: r[k] for k in ("sample_id", "input_ids", "labels")})
    validation = []
    if config["phase"] == "main":
        public = root / f"ws3-public-{gpu}"
        index = verify_public(public)
        require(index["sha256"] == manifest["public"]["sha256"])
        for source in index["sources"].values():
            if not source.get("records"):
                continue
            for r in read_records(public / "public" / source["records"]["path"]):
                if r.get("reject_code") or r["split"] != "validation" or r["family"] not in holdout.held_out:
                    continue
                require(holdout.public_role(r["source"], r["source_id"], r["family"]) == "validation")
                sample = next(render_samples([r], tokenizer, template))
                require(not sample.get("ledger") and sample["sample_id"] not in selected_ids, "validation_missing")
                validation.append(sample)
        require({r["family"] for r in validation} == set(holdout.held_out), "validation_missing")
    if config["packed"]:
        require(decision["packed"] and decision["packing"] == "bfd" and decision["probe"]["safe"]
                and decision["trl"]["ok"] and decision["attention_implementation"] == "flash_attention_2",
                "unsafe_packing")
        packing = PackingConfig.from_declaration(mix)
        if config["size"] == 15000:
            bins = list(read_records(path / shards["packed"]["path"]))
        else:
            bins, _ = pack(train, packing)
        require(not check_bins(bins, train, packing), "unsafe_packing")
        by_id = {r["sample_id"]: r["messages"] for r in train}
        for item in bins:
            item["messages"] = [m for key in item["sample_ids"] for m in by_id[key]]
        train = bins
    return train, validation
