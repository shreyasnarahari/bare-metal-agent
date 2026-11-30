"""A pinned, local LongMemEval adapter: retrieval with the Tidemark memory store and QA with a local reader.

**Pins (inspected, not assumed).** Upstream code: ``xiaowu0162/LongMemEval`` at
commit ``9e0b455f4ef0e2ab8f2e582289761153549043fc`` (MIT). Data: the Hugging Face
dataset ``xiaowu0162/longmemeval-cleaned`` at revision
``98d7416c24c778c2fee6e6f3006e7a073259d48f`` (MIT), whose three files' sizes and
LFS sha256 are in ``DATASET`` and are checked before a file is read. The
format was read from the downloaded oracle file, not the README: a JSON list of
500 instances with ``question_id``, ``question_type`` (six types; ``_abs`` ids
are abstention), ``question``, ``answer`` (a string, or an integer for 32
instances), ``question_date`` and ``haystack_dates`` (``2023/04/10 (Mon) 17:50``,
no time zone), ``haystack_session_ids``, ``haystack_sessions`` (turns of
``role``/``content``/``has_answer``; in the cleaned files every turn carries
``has_answer``, assistant turns included), and ``answer_session_ids``.

**Evidence labels** follow upstream's ``run_retrieval.py`` exactly
(``corpus_ids``): at session granularity a corpus item is the session's user
turns joined by spaces, identified by its session id, renamed ``noans`` when an
``answer`` session has no user-side evidence turn; at turn granularity each
user turn is ``<session_id>_<turn index from 1>``, renamed ``noans`` when not
evidence. Evidence ids are those containing ``answer``. Abstention instances and
instances with no user-side evidence turn are excluded from retrieval metrics
(listed, as upstream does). Recall_any@k, recall_all@k, and binary NDCG@k are
upstream's definitions (``score_retrieval``), with its turn-to-session
conversion.

**Index/retrieve/read.** ``ingest`` writes each corpus item into a fresh
part 5 store (one namespace per question): key ``lme.<corpus_id>``, the text
as value (clipped at the store's value limit and flagged), storage and validity
time = the session time (read as UTC), trusted (the user's own history), refs
into a synthetic per-session episode. ``retrieve`` runs the store's
time-aware hybrid retrieval with ``as_of`` = the question date and maps hits
back to corpus ids.

**QA.** The reader gets the same retrieved items (``qa_messages``). Answers are
scored by normalized exact containment (``exact_match``) where possible and by
a separately pinned **local** judge using upstream's yes/no prompts
(``judge_prompt``). A local judge is not GPT-4o: every QA number carries
``LOCAL_JUDGE_NOTE`` and is not comparable with the paper's official judge
numbers. No OpenAI API is used.

**Full history.** ``full_history_fit`` records whether the whole history fits
the served context; if not, the baseline is ``did_not_fit`` with the evidence,
never a truncated history under the same label. A declared deterministic
subset (``select_instances``) publishes its ids and hash; it is never reported
as full LongMemEval.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import deterministic_subset
from toolsmith.evaluation.models import canonical_hash

ADAPTER_VERSION = "tidemark-longmemeval-v1"
UPSTREAM = {"repository": "https://github.com/xiaowu0162/LongMemEval",
            "commit": "9e0b455f4ef0e2ab8f2e582289761153549043fc", "license": "MIT",
            "evaluation_code": ["src/retrieval/run_retrieval.py", "src/retrieval/eval_utils.py", "src/evaluation/evaluate_qa.py"]}
DATASET = {
    "repository": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned",
    "revision": "98d7416c24c778c2fee6e6f3006e7a073259d48f", "license": "MIT",
    "files": {
        "longmemeval_oracle.json": {"bytes": 15388478, "sha256": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"},
        "longmemeval_s_cleaned.json": {"bytes": 277383467, "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"},
        "longmemeval_m_cleaned.json": {"bytes": 2737100077, "sha256": "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"},
    },
}
QUESTION_TYPES = ("single-session-user", "single-session-assistant", "single-session-preference", "temporal-reasoning",
                  "knowledge-update", "multi-session")
FIELDS = frozenset({"question_id", "question_type", "question", "answer", "question_date", "haystack_session_ids",
                    "haystack_dates", "haystack_sessions", "answer_session_ids"})
GRANULARITIES = ("turn", "session")
LOCAL_JUDGE_NOTE = ("local judge: QA labels come from a locally served model with LongMemEval's yes/no prompts, not "
                    "the paper's GPT-4o judge; not directly comparable with official LongMemEval QA numbers")
_DATE = re.compile(r"(\d{4})/(\d{2})/(\d{2}) \(\w{3}\) (\d{2}):(\d{2})")


class LongMemEvalError(ValueError):
    """A file or instance breaks the pinned format (every problem is listed)."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems[:20]))
        self.problems = tuple(problems)


def dataset_url(name: str) -> str:
    if name not in DATASET["files"]:
        raise LongMemEvalError([f"{name} is not a pinned LongMemEval file"])
    return f"{DATASET['repository']}/resolve/{DATASET['revision']}/{name}"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: str | Path, name: str) -> dict[str, Any]:
    """Check a downloaded file against the pinned size and sha256 before it is read."""
    expected = DATASET["files"].get(name)
    if expected is None:
        raise LongMemEvalError([f"{name} is not a pinned LongMemEval file"])
    path = Path(path)
    size = path.stat().st_size
    if size != expected["bytes"]:
        raise LongMemEvalError([f"{name}: {size} bytes, the pinned file has {expected['bytes']}"])
    digest = file_sha256(path)
    if digest != expected["sha256"]:
        raise LongMemEvalError([f"{name}: sha256 {digest} differs from the pinned {expected['sha256']}"])
    return {"name": name, "bytes": size, "sha256": digest, "revision": DATASET["revision"]}


def download(name: str, directory: str | Path, *, timeout: float = 600.0, opener: Callable[..., Any] | None = None) -> Path:
    """Fetch a pinned file at its revision into ``directory`` (via a temporary file), verify it, and return its path.
    An existing file is verified instead of fetched again."""
    import urllib.request

    target = Path(directory) / name
    if target.exists():
        verify_file(target, name)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{name}.part")
    request = urllib.request.Request(dataset_url(name), headers={"User-Agent": "tidemark-eval"})
    with (opener or urllib.request.urlopen)(request, timeout=timeout) as response, temporary.open("wb") as handle:
        for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
            handle.write(chunk)
    try:
        verify_file(temporary, name)
    except LongMemEvalError:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(target)
    return target


def parse_date(value: str) -> str:
    """``2023/04/10 (Mon) 17:50`` as canonical UTC (upstream times carry no zone; they are read as UTC)."""
    match = _DATE.fullmatch(value.strip())
    if match is None:
        raise LongMemEvalError([f"unparseable LongMemEval date {value!r}"])
    year, month, day, hour, minute = match.groups()
    return f"{year}-{month}-{day}T{hour}:{minute}:00Z"


# Instances


@dataclass(frozen=True)
class Session:
    session_id: str
    date: str  # canonical UTC
    turns: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Instance:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str  # canonical UTC
    sessions: tuple[Session, ...]
    answer_session_ids: tuple[str, ...]

    @property
    def abstention(self) -> bool:
        return self.question_id.endswith("_abs")


def _validate(value: Mapping[str, Any], index: int) -> list[str]:
    where = f"instance {index} ({value.get('question_id')!r})"
    problems = []
    missing, unexpected = FIELDS - set(value), set(value) - FIELDS
    if missing or unexpected:
        return [f"{where}: fields missing {sorted(missing)} unexpected {sorted(unexpected)}"]
    if value["question_type"] not in QUESTION_TYPES:
        problems.append(f"{where}: unknown question_type {value['question_type']!r}")
    if not isinstance(value["answer"], (str, int)) or isinstance(value["answer"], bool):
        problems.append(f"{where}: answer must be a string or an integer")
    sessions = value["haystack_sessions"]
    if not (len(sessions) == len(value["haystack_session_ids"]) == len(value["haystack_dates"])):
        problems.append(f"{where}: session ids, dates, and sessions differ in length")
    for session_index, session in enumerate(sessions):
        for turn in session:
            if set(turn) - {"role", "content", "has_answer"} or turn.get("role") not in ("user", "assistant"):
                problems.append(f"{where}: session {session_index} has a malformed turn")
                break
            if "has_answer" in turn and not isinstance(turn["has_answer"], bool):
                problems.append(f"{where}: has_answer must be a boolean")
                break
    if not set(value["answer_session_ids"]) <= set(value["haystack_session_ids"]):
        problems.append(f"{where}: an answer session is not in the haystack")
    return problems


def parse_instances(data: Any) -> list[Instance]:
    """Strictly parse the JSON list (every problem listed)."""
    if not isinstance(data, list):
        raise LongMemEvalError(["a LongMemEval file is a JSON list of instances"])
    problems, out, seen = [], [], set()
    for index, value in enumerate(data):
        found = _validate(value, index)
        if value.get("question_id") in seen:
            found.append(f"instance {index}: duplicate question_id {value.get('question_id')!r}")
        seen.add(value.get("question_id"))
        if found:
            problems.extend(found)
            continue
        try:
            sessions = tuple(Session(sid, parse_date(date), tuple(dict(turn) for turn in turns))
                             for sid, date, turns in zip(value["haystack_session_ids"], value["haystack_dates"],
                                                         value["haystack_sessions"]))
            out.append(Instance(value["question_id"], value["question_type"], value["question"], str(value["answer"]),
                                parse_date(value["question_date"]), sessions, tuple(value["answer_session_ids"])))
        except LongMemEvalError as exc:
            problems.extend(exc.problems)
    if problems:
        raise LongMemEvalError(problems)
    return out


def load_instances(path: str | Path, *, name: str | None = None) -> list[Instance]:
    """Load a LongMemEval JSON file (checked against its pin first when ``name`` is given)."""
    if name is not None:
        verify_file(path, name)
    return parse_instances(json.loads(Path(path).read_text(encoding="utf-8")))


def select_instances(instances: Sequence[Instance], count: int | None, *, seed: int = 0) -> tuple[list[Instance], dict[str, Any]]:
    """A declared deterministic subset (sorted by id) and its identity: the ids, their hash, and the seed."""
    chosen = sorted(instances, key=lambda i: i.question_id) if count is None or count >= len(instances) else \
        deterministic_subset(list(instances), count, seed=seed, id_key="question_id")
    ids = [instance.question_id for instance in chosen]
    return chosen, {"count": len(ids), "of": len(instances), "seed": seed, "ids": ids, "ids_sha256": canonical_hash(ids),
                    "full": len(ids) == len(instances)}


# Upstream evidence labels and metrics


def corpus_ids(instance: Instance, granularity: str) -> list[tuple[str, str, str]]:
    """``(corpus_id, text, date)`` per corpus item, by upstream's ``process_item_flat_index``."""
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    out = []
    for session in instance.sessions:
        user = [turn for turn in session.turns if turn["role"] == "user"]
        if granularity == "session":
            text = " ".join(turn["content"] for turn in user)
            sid = session.session_id
            if "answer" in sid and all(not turn.get("has_answer") for turn in user):
                sid = sid.replace("answer", "noans")
            out.append((sid, text, session.date))
            continue
        for index, turn in enumerate(session.turns):
            if turn["role"] != "user":
                continue
            cid = f"{session.session_id}_{index + 1}"
            if "answer" in session.session_id and not turn.get("has_answer"):
                cid = cid.replace("answer", "noans")
            out.append((cid, turn["content"], session.date))
    return out


def evidence_ids(corpus: Sequence[tuple[str, str, str]]) -> list[str]:
    return sorted({cid for cid, _, _ in corpus if "answer" in cid})


def retrieval_eligible(instance: Instance) -> tuple[bool, str | None]:
    """Upstream skips abstention instances and instances with no user-side evidence turn."""
    if instance.abstention:
        return False, "abstention"
    if not any(turn.get("has_answer") for session in instance.sessions for turn in session.turns if turn["role"] == "user"):
        return False, "no_target"
    return True, None


def _dcg(relevances: Sequence[float], k: int) -> float:
    values = list(relevances)[:k]
    if not values:
        return 0.0
    return values[0] + sum(value / math.log2(index + 1) for index, value in enumerate(values) if index >= 1)


def _ndcg(ranked: Sequence[str], correct: set[str], corpus: Sequence[str], k: int) -> float:
    ideal = sorted((1.0 if cid in correct else 0.0 for cid in corpus), reverse=True)
    ideal_dcg = _dcg(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return _dcg([1.0 if cid in correct else 0.0 for cid in ranked], k) / ideal_dcg


def _evaluate(ranked: Sequence[str], correct: Sequence[str], corpus: Sequence[str], k: int) -> dict[str, float]:
    recalled = set(ranked[:k])
    correct_set = set(correct)
    return {"recall_any": float(any(cid in recalled for cid in correct_set)),
            "recall_all": float(all(cid in recalled for cid in correct_set)),
            "ndcg_any": _ndcg(ranked, correct_set, corpus, k)}


def _strip_turn(cid: str) -> str:
    return "_".join(cid.split("_")[:-1])


def score_retrieval(ranked: Sequence[str], corpus: Sequence[str], ks: Sequence[int] = (5, 10), *,
                    granularity: str = "turn") -> dict[str, Any]:
    """Upstream's metrics for one question. ``ranked`` and ``corpus`` are corpus ids (ranked best first; ``corpus``
    the whole index). Turn-level results also report the session-level conversion (``turn2session``)."""
    correct = [cid for cid in corpus if "answer" in cid]
    out: dict[str, Any] = {granularity: {}}
    for k in ks:
        out[granularity][f"@{k}"] = _evaluate(ranked, correct, corpus, k)
    if granularity == "turn":
        sessions_ranked = [_strip_turn(cid) for cid in ranked]
        sessions_corpus = [_strip_turn(cid) for cid in corpus]
        sessions_correct = sorted({_strip_turn(cid) for cid in correct})
        out["session"] = {}
        for k in ks:
            effective = k
            while effective <= len(sessions_ranked) and len(set(sessions_ranked[:effective])) < k:
                effective += 1
            out["session"][f"@{k}"] = _evaluate(sessions_ranked, sessions_correct, sessions_corpus, effective)
    return out


def summarize_retrieval(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Means over eligible questions (abstention and no-target ones listed, as upstream excludes them)."""
    eligible = [row for row in rows if row.get("eligible")]
    out: dict[str, Any] = {"questions": len(rows), "eligible": len(eligible),
                           "excluded": {row["question_id"]: row["reason"] for row in rows if not row.get("eligible")}}
    for level in ("turn", "session"):
        metrics: dict[str, Any] = {}
        for row in eligible:
            for k, values in (row["scores"].get(level) or {}).items():
                for name, value in values.items():
                    metrics.setdefault(f"{name}{k}", []).append(value)
        out[level] = {name: {"mean": sum(values) / len(values), "n": len(values)} for name, values in sorted(metrics.items())}
    out["by_type"] = dict(sorted(Counter(row["question_type"] for row in eligible).items()))
    return out


# Ingest and retrieve with the Tidemark memory store


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)[:100] or "s"


def ingest(instance: Instance, path: str | Path, *, embedder: Any, granularity: str = "turn",
           value_limit: int = 16000) -> tuple[Any, dict[str, str], dict[str, Any]]:
    """A fresh store holding the instance's corpus (time order), the memory id -> corpus id map, and a report."""
    from ..memory_store import MemoryStore
    from ..memory_types import MemoryConfig, MemoryWrite

    namespace = f"lme.{_slug(instance.question_id)}"
    store = MemoryStore(path, MemoryConfig(namespace=namespace, embedding=embedder.identity if embedder is not None else None),
                        embedder=embedder, clock=lambda: instance.question_date)
    corpus = corpus_ids(instance, granularity)
    mapping: dict[str, str] = {}
    clipped = 0
    for index, (cid, text, date) in sorted(enumerate(corpus), key=lambda item: (item[1][2], item[0])):
        value = text if len(text) <= value_limit else text[:value_limit]
        clipped += len(text) > value_limit
        if not value.strip():
            value = "(empty turn)"
        session = _slug(cid if granularity == "session" else _strip_turn(cid))
        receipt = store.write(MemoryWrite(key=f"lme.{cid}"[:120], value=value, source_refs=(f"lme_{session}:{index}",),
                                          trust="trusted", valid_from=date, created_at=date))
        mapping[receipt.memory_id] = cid
    return store, mapping, {"corpus_items": len(corpus), "clipped": clipped, "namespace": namespace,
                            "evidence": evidence_ids(corpus)}


def retrieve(instance: Instance, store: Any, mapping: Mapping[str, str], *, embedder: Any, k: int = 10,
             ranking: Any = None) -> tuple[list[str], dict[str, Any]]:
    """Ranked corpus ids for the question (as of its date) and the retrieval's hashes."""
    from ..memory_retrieval import MemoryRetriever
    from ..memory_types import MemorySearch, RankingConfig

    retriever = MemoryRetriever(store, embedder)
    result = retriever.search(MemorySearch(namespace=store.namespace, query=instance.question[:1000], k=k,
                                           as_of=instance.question_date, ranking=ranking or RankingConfig()))
    ranked = [mapping[hit.memory_id] for hit in result.hits if hit.memory_id in mapping]
    return ranked, {"query_sha256": result.query_sha256 if hasattr(result, "query_sha256") else None,
                    "mode": result.mode, "degraded": result.degraded, "time_range": bool(result.time_range)}


def run_retrieval(instances: Sequence[Instance], root: str | Path, *, embedder: Any, granularity: str = "turn",
                  ks: Sequence[int] = (5, 10), read: Callable[[list[dict[str, Any]]], str] | None = None,
                  judge: LocalJudge | None = None, qa_k: int = 5) -> dict[str, Any]:
    """Ingest, retrieve, and score every instance (one fresh store each, deleted after scoring). With ``read`` (a
    reader taking chat messages), the same retrieval's top ``qa_k`` items are read and the answer is scored."""
    root = Path(root)
    rows, qa_rows = [], []
    for instance in instances:
        eligible, reason = retrieval_eligible(instance)
        path = root / f"{_slug(instance.question_id)}.sqlite3"
        store, mapping, report = ingest(instance, path, embedder=embedder, granularity=granularity)
        try:
            ranked, detail = retrieve(instance, store, mapping, embedder=embedder, k=max(ks))
        finally:
            store.close()
            for suffix in ("", "-wal", "-shm"):
                Path(f"{path}{suffix}").unlink(missing_ok=True)
        items = corpus_ids(instance, granularity)
        corpus = [cid for cid, _, _ in items]
        if read is not None:
            by_id = {cid: (text, date) for cid, text, date in items}
            retrieved = [{"date": by_id[cid][1], "text": by_id[cid][0]} for cid in ranked[:qa_k] if cid in by_id]
            try:
                hypothesis = read(qa_messages(instance, retrieved))
                qa_rows.append({**score_qa(instance, hypothesis, judge=judge), "retrieved": len(retrieved),
                                "hypothesis_chars": len(hypothesis)})
            except Exception as exc:  # noqa: BLE001 - an infrastructure failure is kept apart, never a wrong answer
                qa_rows.append({"question_id": instance.question_id, "question_type": instance.question_type,
                                "abstention": instance.abstention, "exact": None, "judge": None, "judge_identity": None,
                                "comparability": None, "error": f"{type(exc).__name__}: {exc}"[:200]})
        rows.append({"question_id": instance.question_id, "question_type": instance.question_type, "eligible": eligible,
                     "reason": reason, "ranked": ranked, "evidence": report["evidence"], "clipped": report["clipped"],
                     "scores": score_retrieval(ranked, corpus, ks, granularity=granularity), **detail})
    out = {"rows": rows, "summary": summarize_retrieval(rows), "granularity": granularity, "adapter": ADAPTER_VERSION,
           "upstream": UPSTREAM, "dataset": {k: v for k, v in DATASET.items() if k != "files"}}
    if read is not None:
        out["qa"] = {"rows": qa_rows, "summary": {**summarize_qa([r for r in qa_rows if "error" not in r]),
                                                  "infrastructure_errors": sum(1 for r in qa_rows if "error" in r)}}
    return out


# QA


def qa_messages(instance: Instance, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The reader's request: retrieved history items (JSON, with dates) and the question with its date."""
    history = json.dumps([{"date": item["date"], "text": item["text"]} for item in items], ensure_ascii=False)
    return [
        {"role": "system", "content": "You are a helpful assistant with memory of earlier chats with this user."},
        {"role": "user", "content": f"Earlier conversation excerpts (JSON):\n{history}\n\nCurrent date: "
                                    f"{instance.question_date}\nQuestion: {instance.question}\nAnswer briefly. If the "
                                    "excerpts do not contain the answer, say you do not know."},
    ]


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def exact_match(answer: str, hypothesis: str) -> bool | None:
    """Normalized containment of the gold answer in the hypothesis; None when the gold is a sentence-length rubric
    (more than eight words), which needs the judge."""
    gold = _normalize(str(answer))
    if not gold or len(gold.split()) > 8:
        return None
    return f" {gold} " in f" {_normalize(hypothesis)} "


def judge_prompt(question_type: str, question: str, answer: str, response: str, *, abstention: bool = False) -> str:
    """LongMemEval's yes/no judge prompt (``evaluate_qa.py`` ``get_anscheck_prompt``, MIT), for a local judge."""
    if abstention:
        return ("I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes "
                "if the model correctly identifies the question as unanswerable. The model could say that the information "
                "is incomplete, or some other information is given but the asked information is not.\n\nQuestion: "
                f"{question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\nDoes the model correctly identify the "
                "question as unanswerable? Answer yes or no only.")
    base = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
            "contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
            "contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only "
            "contains a subset of the information required by the answer, answer no. ")
    if question_type in ("single-session-user", "single-session-assistant", "multi-session"):
        template = base + "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
    elif question_type == "temporal-reasoning":
        template = base + ("In addition, do not penalize off-by-one errors for the number of days. If the question asks for "
                           "the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 "
                           "days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect "
                           "Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.")
    elif question_type == "knowledge-update":
        template = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
                    "response contains the correct answer. Otherwise, answer no. If the response contains some previous "
                    "information along with an updated answer, the response should be considered as correct as long as the "
                    "updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                    "Is the model response correct? Answer yes or no only.")
    elif question_type == "single-session-preference":
        template = ("I will give you a question, a rubric for desired personalized response, and a response from a model. "
                    "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not "
                    "need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes "
                    "the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the "
                    "model response correct? Answer yes or no only.")
    else:
        raise LongMemEvalError([f"no judge prompt for question type {question_type!r}"])
    return template.format(question, answer, response)


@dataclass(frozen=True)
class LocalJudge:
    """A pinned local judge: ``ask(prompt) -> text`` plus the identity every QA record carries."""

    ask: Callable[[str], str]
    identity: Mapping[str, Any] = field(default_factory=dict)

    def verdict(self, instance: Instance, response: str) -> dict[str, Any]:
        text = self.ask(judge_prompt(instance.question_type, instance.question, instance.answer, response,
                                     abstention=instance.abstention))
        answer = text.strip().lower()
        label = True if answer.startswith("yes") else False if answer.startswith("no") else None
        return {"label": label, "raw": text[:80], "judge": dict(self.identity), "comparability": LOCAL_JUDGE_NOTE}


def score_qa(instance: Instance, hypothesis: str, *, judge: LocalJudge | None = None) -> dict[str, Any]:
    exact = None if instance.abstention else exact_match(instance.answer, hypothesis)
    judged = judge.verdict(instance, hypothesis) if judge is not None else None
    return {"question_id": instance.question_id, "question_type": instance.question_type, "abstention": instance.abstention,
            "exact": exact, "judge": judged["label"] if judged else None,
            "judge_identity": judged["judge"] if judged else None, "comparability": LOCAL_JUDGE_NOTE if judged else None}


def summarize_qa(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    exact = [row["exact"] for row in rows if row["exact"] is not None]
    judged = [row["judge"] for row in rows if row["judge"] is not None]
    return {"questions": len(rows), "exact": {"correct": sum(exact), "n": len(exact)},
            "judge": {"correct": sum(judged), "n": len(judged)}, "judge_unparsed": sum(1 for row in rows if row.get("judge_identity")
                                                                                         and row["judge"] is None),
            "comparability": LOCAL_JUDGE_NOTE if judged else "exact containment only"}


# The full-history baseline


def full_history_text(instance: Instance) -> str:
    """The whole timestamped history as JSON (upstream's recommended ``json`` history format)."""
    return json.dumps([{"date": session.date, "turns": [{"role": t["role"], "content": t["content"]} for t in session.turns]}
                       for session in instance.sessions], ensure_ascii=False)


def full_history_fit(tokens: int, *, slot_context: int, max_tokens: int, safety_margin: int = 64,
                     evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Whether the full history fits the served slot. If not, the baseline is ``did_not_fit`` with the evidence
    (never a truncated history under the full-history label)."""
    limit = slot_context - max_tokens - safety_margin
    status = "fits" if tokens <= limit else "did_not_fit"
    return {"status": status, "history_tokens": tokens, "prompt_limit": limit, "slot_context": slot_context,
            "max_tokens": max_tokens, **dict(evidence or {})}


__all__ = [
    "ADAPTER_VERSION",
    "DATASET",
    "Instance",
    "LOCAL_JUDGE_NOTE",
    "LocalJudge",
    "LongMemEvalError",
    "QUESTION_TYPES",
    "Session",
    "UPSTREAM",
    "corpus_ids",
    "dataset_url",
    "download",
    "evidence_ids",
    "exact_match",
    "full_history_fit",
    "full_history_text",
    "ingest",
    "judge_prompt",
    "load_instances",
    "parse_date",
    "parse_instances",
    "qa_messages",
    "retrieval_eligible",
    "retrieve",
    "run_retrieval",
    "score_qa",
    "score_retrieval",
    "select_instances",
    "summarize_qa",
    "summarize_retrieval",
    "verify_file",
]
