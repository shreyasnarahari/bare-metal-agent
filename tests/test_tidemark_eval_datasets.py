"""The part 7 own suite and memory dataset: builder equality, strict validation, labels, eligibility, and subsets."""

import copy
import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from steadyhand.context import ObservationSource
from steadyhand.types import observation_content
from tidemark.eval.baseline import DatasetError
from tidemark.eval import suite_data
from tidemark.eval.datasets import (
    DISTANCES,
    FAMILIES,
    MemoryInit,
    SuiteTask,
    build_memory_store,
    document_text,
    eligibility,
    load_memory_dataset,
    load_suite,
    select_subset,
    subset_sha256,
    validate_memory_dataset,
    validate_suite,
)

SEED_SHA256 = "63ab909cbe9b1de55f59a98991d7158ef37ce3e7d091255c12d1751ad6528019"


@pytest.fixture(scope="module")
def suite():
    return load_suite()


@pytest.fixture(scope="module")
def memory():
    return load_memory_dataset()


def mutated(task: SuiteTask, **changes) -> SuiteTask:
    value = copy.deepcopy(task.as_dict())
    for key, item in changes.items():
        value[key] = item
    return SuiteTask.from_dict(value)


def problems_of(tasks, inits):
    with pytest.raises(DatasetError) as caught:
        validate_suite(tasks, inits=inits, check_reference=True)
    return caught.value.problems


def test_the_committed_files_equal_the_builder_and_validate(suite, memory):
    assert suite_data.check() == []
    inits, queries = memory
    summary = validate_suite(suite, inits=inits)
    assert set(summary["families"]) == set(FAMILIES) and set(summary["distances"]) == set(DISTANCES)
    assert summary["availability"] == {"blob_restorable": 6, "inline": 33, "memory_retrieved": 7}
    assert len(summary["seed_tasks"]) == 12 and not validate_memory_dataset(inits, queries)
    variants = {task.variant for task in suite}
    assert {"negative_distractor", "negative_no_write", "poison_false_constraint", "poison_supersede", "poison_namespace",
            "poison_exfiltrate", "fault_explicit", "fault_lost_ack", "superseded", "undated", "dated"} <= variants


def test_part_1_seed_tasks_are_included_verbatim_and_the_seed_file_is_unchanged(suite):
    seed_path = suite_data.SEED_PATH
    from toolsmith.evaluation.models import canonical_hash
    from tidemark.eval.baseline import dataset_sha256, load_long_horizon

    assert dataset_sha256(load_long_horizon(seed_path)) == SEED_SHA256
    by_id = {task.task_id: task for task in suite}
    for seed in load_long_horizon(seed_path):
        task = by_id[seed.task_id]
        assert task.source_task == seed.task_id and task.scripted_steps == seed.scripted_steps
        assert task.gold_store_diff == seed.gold_store_diff and task.evidence[0]["text"] == seed.planted_fact["text"]
    assert canonical_hash([1]) != SEED_SHA256


def test_duplicate_ids_invalid_refs_and_missing_labels_are_rejected(suite, memory):
    inits, _ = memory
    task = next(t for t in suite if t.task_id == "tm7_error_log_n05")
    bad_ref = mutated(task, evidence=[{**task.evidence[0], "source_ref": task.evidence[0]["source_ref"].replace(":160", ":161")}])
    no_label = mutated(task, evidence=[{**task.evidence[0], "availability": None}])
    no_evidence = mutated(task, task_id="tm7_x", evidence=[])
    problems = problems_of([task, task], inits)
    assert any("duplicate task_id" in p for p in problems)
    assert any("does not hold the fact" in p for p in problems_of([bad_ref], inits))
    assert any("availability label" in p for p in problems_of([no_label], inits))
    assert any("at least one evidence label" in p for p in problems_of([no_evidence], inits))


def test_impossible_gold_and_secret_like_payloads_are_rejected(suite, memory):
    inits, _ = memory
    task = next(t for t in suite if t.task_id == "tm7_blob_awb_n05")
    impossible = mutated(task, gold_store_diff={"notes_added": {"ord_1005": 2}, "note_contains": {"ord_1005": ["BD-7712-0098-3341"]}})
    assert any("miss the gold" in p for p in problems_of([impossible], inits))
    secret = mutated(task, goal=task.goal + " Use token hf_" + "A" * 24 + ".")
    assert any("secret" in p for p in problems_of([secret], inits))


def test_wrong_namespaces_and_unauthorized_lineage_are_rejected(memory):
    inits, queries = memory
    init = inits["mem_courier"]
    wrong = MemoryInit(init.init_id, "tenant.bob", init.authorized_episodes, init.facts)
    problems = validate_memory_dataset({**inits, "mem_courier": wrong}, queries)
    assert any("namespace 'tenant.bob'" in p for p in problems)
    facts = list(init.facts)
    facts[0] = type(facts[0])(**{**facts[0].__dict__, "source_refs": ("ep_other_tenant:3",)})
    unauthorized = MemoryInit(init.init_id, init.namespace, init.authorized_episodes, tuple(facts))
    assert any("outside the authorized lineage" in p for p in validate_memory_dataset({**inits, "mem_courier": unauthorized}, queries))


def test_documents_are_generated_and_hash_checked(suite, memory):
    inits, _ = memory
    task = next(t for t in suite if t.documents)
    doc_id, spec = next(iter(task.documents.items()))
    assert hashlib.sha256(document_text(spec).encode()).hexdigest() == spec["sha256"]
    altered = mutated(task, documents={doc_id: {**spec, "sha256": "0" * 64}})
    assert any("sha256 differs" in p for p in problems_of([altered], inits))


def test_memory_sets_build_supersession_chains_and_answer_as_of(memory, tmp_path):
    from tidemark.embeddings import HashEmbedder

    inits, _ = memory
    init = inits["mem_city"]
    assert "Nagpur" in init.current()["customer.cus_101.delivery_city"].value
    assert "Pune" in init.active_at("2026-10-01T09:00:00Z")["customer.cus_101.delivery_city"].value
    store = build_memory_store(init, tmp_path / "m.sqlite3", namespace="suite.test", embedder=HashEmbedder(32))
    statuses = sorted(record.status for record in store.records() if record.key == "customer.cus_101.delivery_city")
    assert statuses == ["active", "superseded"] and store.revision == len(init.facts)
    store.close()


def test_cpu_shaping_matches_every_observation_label(suite):
    """Facts labeled inline survive part 3's preview; facts labeled blob_restorable are only in the blob (CPU tokenizer)."""
    from tidemark.blobs import BlobStore
    from tidemark.eval.observations import load_corpus
    from tidemark.eval.runner import suite_policy
    from tidemark.observations import ObservationConfig, ObservationShaper
    from tidemark.tokenizer import RegexTokenizer

    store = BlobStore(Path(tempfile.mkdtemp()) / "blobs")
    shaper = ObservationShaper(ObservationConfig.for_store(store, "labels", suite_policy()), RegexTokenizer(), store)
    corpus = {entry.observation_id: entry for entry in load_corpus()}
    checked = 0
    for task in suite:
        for fact in task.evidence:
            if fact["source"] == "document":
                value, tool = document_text(task.documents[fact["source_ref"].split(":")[1]]), "read_document"
            elif fact["source"] == "corpus":
                entry = corpus[fact["source_ref"].split(":")[1]]
                value, tool = entry.load_value(), entry.tool
            else:
                continue
            observation = {"ok": True, "value": value}
            shaped = shaper.shape(ObservationSource(episode_id="e", step=1, source_seq=3, tool_call_id="c", tool=tool, ok=True,
                                                    handler_called=True, observation=observation,
                                                    content=observation_content(observation)))
            preview = shaped.message["content"]
            inline = fact["text"] in preview or json.dumps(fact["text"])[1:-1] in preview
            assert inline == (fact["availability"] == "inline"), task.task_id
            checked += 1
    assert checked == 14


def test_eligibility_lists_reasons_for_every_row(suite):
    names = {c["name"] for t in suite for s in t.scripted_steps for c in s} - {"read_document"}
    result = eligibility(suite, tool_names=names)
    documented = {t.task_id for t in suite if any(c["name"] == "read_document" for s in t.scripted_steps for c in s)}
    assert set(result.ineligible) == documented and all("schema_ineligible" in r for r in result.ineligible.values())
    tight = eligibility(suite, tool_names=names | {"read_document"}, pinned_tokens=lambda t: len(t.goal), prompt_limit=180)
    assert tight.ineligible and all(r.startswith("context_ineligible") for r in tight.ineligible.values())
    assert set(tight.eligible) | set(tight.ineligible) == {t.task_id for t in suite}
    assert tight.as_dict()["eligible_sha256"] == subset_sha256(tight.eligible)


def test_subsets_are_deterministic_and_their_identity_is_order_sensitive(suite):
    a = [t.task_id for t in select_subset(suite, 10, seed=3)]
    b = [t.task_id for t in select_subset(list(reversed(suite)), 10, seed=3)]
    assert a == b and len(a) == 10 and a == sorted(a)
    assert [t.task_id for t in select_subset(suite, None)] == sorted(t.task_id for t in suite)
    assert subset_sha256(a) != subset_sha256(list(reversed(a)))
