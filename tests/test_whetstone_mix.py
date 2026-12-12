"""Part 3 deterministic no-upsampling mixes: allocation, abstention and data-size arms, caps and priorities, explicit
insufficient data, prefix subsets, run labels, and the versioned data manifest."""

from fractions import Fraction

import pytest

from whetstone.decontaminate import load_mix
from whetstone.mix import (
    CATEGORY_ORDER, MixConfig, MixError, WHETSTONE_DATA_VERSION, category_of, data_manifest, declared_arms, eligible,
    largest_remainder, run_label, select,
)


@pytest.fixture(scope="module")
def declaration():
    return load_mix()


@pytest.fixture(scope="module")
def document(declaration):
    return declaration.section("mix")


def arm(declaration, name="mix", abstention="a10", size=1000, subset=None):
    return MixConfig(declaration.section("mix"), declaration.file_sha256, name, abstention, size, subset=subset)


def rows(count, *, category="public_function_calling", source="xlam_fc_60k", label="tool_call", split="train",
         provenance=None, prefix=None):
    out = []
    for index in range(count):
        out.append({"sample_id": f"{prefix or source}-{index:04d}", "source": source, "category": category, "label": label,
                    "split": split, "provenance": provenance or f"public:{source}", "reject_code": None})
    return out


def pool():
    return (rows(700, category=None, source="rejection_sampled", provenance="rejection_sampled") +
            rows(30, category=None, source="journal", provenance="journal") +
            rows(200, source="xlam_fc_60k") + rows(80, source="toolace") + rows(3000, source="glaive_fc_v2") +
            rows(80, category="abstention", source="xlam_irrelevance", label="no_tool_call") +
            rows(40, category="abstention", source="when2call_train", label="request_for_info") +
            rows(60, category="general_replay", source="ultrachat_200k", label="general_replay"))


def test_largest_remainder_sums_exactly_with_declared_tie_order():
    shares = {"verified_own": Fraction(6, 10), "public_function_calling": Fraction(25, 100), "abstention": Fraction(1, 10),
              "general_replay": Fraction(5, 100)}
    assert largest_remainder(15000, shares) == {"verified_own": 9000, "public_function_calling": 3750, "abstention": 1500,
                                                "general_replay": 750}
    assert sum(largest_remainder(7, shares).values()) == 7
    assert largest_remainder(2, {"verified_own": Fraction(1, 2), "abstention": Fraction(1, 2)}) == {"verified_own": 1, "abstention": 1}
    assert largest_remainder(1, {"abstention": Fraction(1, 2), "verified_own": Fraction(1, 2)}) == {"abstention": 0, "verified_own": 1}


def test_abstention_arms_scale_the_other_categories_and_own_only_allows_none(declaration):
    assert arm(declaration).shares() == {"verified_own": Fraction(6, 10), "public_function_calling": Fraction(1, 4),
                                         "abstention": Fraction(1, 10), "general_replay": Fraction(1, 20)}
    zero = arm(declaration, abstention="a0").shares()
    assert "abstention" not in zero and zero["verified_own"] == Fraction(2, 3) and sum(zero.values()) == 1
    assert arm(declaration, "public_only").shares()["public_function_calling"] == Fraction(85, 100)
    assert arm(declaration, "own_only", "a0").shares() == {"verified_own": 1}
    with pytest.raises(MixError, match="allows no abstention"):
        arm(declaration, "own_only", "a10")
    with pytest.raises(MixError, match="declared size"):
        arm(declaration, size=1234)
    assert arm(declaration, size=1234, subset="review").label == "ws3-corpus-mix-1234-a10-review"
    with pytest.raises(MixError, match="arm"):
        arm(declaration, "public_first")


def test_the_declared_arms_and_run_labels(declaration):
    labels = [item.label for item in declared_arms(declaration)]
    assert len(labels) == 16 and len(set(labels)) == 16
    assert labels[-1] == "ws3-corpus-mix-15k-a10" == run_label("mix", 15000, "a10")
    assert MixConfig.main(declaration).epochs == 2
    assert {"ws3-corpus-ownonly-1k-a0", "ws3-corpus-publiconly-16k-a0", "ws3-corpus-mix-4k-a10"} <= set(labels)
    assert not any("ownonly" in label and label.endswith("a10") for label in labels)


def test_selection_is_deterministic_without_replacement_and_respects_caps_priorities_and_eligibility(declaration, document):
    data = pool() + rows(5, split="validation", prefix="val") + rows(5, source="apigen_mt_5k", prefix="nc") + \
        [dict(rows(1, prefix="rejected")[0], reject_code="over_context")]
    selected, manifest = select(data, arm(declaration, size=1000))
    assert manifest == select(list(reversed(data)), arm(declaration, size=1000))[1]
    ids = [row["sample_id"] for row in selected]
    assert len(ids) == len(set(ids)) == 1000 and manifest["status"] == "complete"
    assert manifest["targets"] == {"verified_own": 600, "public_function_calling": 250, "abstention": 100, "general_replay": 50}
    assert manifest["actual"] == manifest["targets"] and manifest["shortfalls"] == {}
    assert not any(row["sample_id"].startswith(("val", "nc", "rejected")) for row in selected)
    public = [row for row in selected if category_of(row) == "public_function_calling"]
    assert {row["source"] for row in public} == {"xlam_fc_60k", "toolace"}  # priority 1 and 2 fill before glaive
    assert manifest["available"]["public_function_calling"] == 200 + 80 + 2000  # glaive capped before ordering
    harvested = {"sample_id": "h1", "provenance": "journal", "reject_code": None}  # part 2 samples have no split
    assert eligible(harvested, document) and not eligible(dict(harvested, split="validation"), document)
    assert eligible(rows(1, category="abstention", source="when2call_train", label="request_for_info")[0], document)
    assert not eligible(rows(1, category="abstention", source="when2call_train", label="tool_call")[0], document)


def test_a_shortfall_is_explicit_and_never_filled_by_duplicates(declaration):
    data = pool()
    selected, manifest = select(data + data, arm(declaration, size=4000))
    assert manifest["status"] == "insufficient_data"
    assert manifest["reason"] == "insufficient_data:abstention+general_replay+verified_own"
    assert manifest["targets"] == {"verified_own": 2400, "public_function_calling": 1000, "abstention": 400, "general_replay": 200}
    assert manifest["actual"] == {"verified_own": 730, "public_function_calling": 1000, "abstention": 120, "general_replay": 60}
    assert manifest["shortfalls"] == {"verified_own": 1670, "abstention": 280, "general_replay": 140}
    assert manifest["rows"] == len(selected) == 1910 and len({row["sample_id"] for row in selected}) == 1910
    assert manifest["duplicates_refused"] == len([row for row in data if eligible(row, declaration.section("mix"))])
    assert manifest["no_upsampling"] is True


def test_smaller_arms_are_prefix_subsets_of_larger_arms(declaration):
    data = pool()
    small, small_manifest = select(data, arm(declaration, size=40, subset="a"))
    large, large_manifest = select(data, arm(declaration, size=400, subset="b"))
    assert all(small_manifest["actual"][name] <= large_manifest["actual"][name] for name in small_manifest["actual"])
    assert {row["sample_id"] for row in small} <= {row["sample_id"] for row in large}
    own, _ = select(data, arm(declaration, "own_only", "a0", 1000))
    assert {category_of(row) for row in own} == {"verified_own"} and len(own) == 730


def test_the_data_manifest_blocks_training_on_contamination_or_shortfall(declaration):
    _, complete = select(pool(), arm(declaration, size=1000, subset="x"))
    _, short = select(pool(), arm(declaration, size=16000))
    common = dict(public={"sha256": "p"}, teacher={"config_sha256": "t"}, templates={"source": "s"}, holdout={"sha256": "h"},
                  packing=None, ledgers={"over_context": {"rows": 0}}, shards={}, evidence_class="cpu_control")
    clean = data_manifest(decontamination={"verdict": "zero", "sha256": "d"}, mixes=[complete, short], **common)
    assert clean["version"] == WHETSTONE_DATA_VERSION and clean["trainable_arms"] == [complete["label"]]
    assert clean["blocking"] == [short["reason"]] and clean["sha256"]
    dirty = data_manifest(decontamination={"verdict": "insufficient_evidence", "sha256": "d"}, mixes=[complete], **common)
    assert dirty["trainable_arms"] == [] and dirty["blocking"] == ["decontamination:insufficient_evidence"]
    with pytest.raises(MixError, match="verdict"):
        data_manifest(decontamination={}, mixes=[complete], **common)
    with pytest.raises(MixError, match="evidence_class"):
        data_manifest(decontamination={"verdict": "zero"}, mixes=[], **{**common, "evidence_class": "hosted"})
    assert CATEGORY_ORDER == ("verified_own", "public_function_calling", "abstention", "general_replay")
