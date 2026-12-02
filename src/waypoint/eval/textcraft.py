"""TextCraft (ADaPT) through Waypoint's ``adapt`` strategy: the pinned environment decides; the model only acts.

**Environment.** ``prepare_source`` copies the three pinned ``TextCraft/*.py``
files (hash-checked against ``evaluation/locks/waypoint.json``) unchanged into
a lowercase ``textcraft`` package, and ``verify_recipes`` checks the pinned
recipe tree hash. ``EnvClient`` runs ``drivers/textcraft_env.py`` in the
isolated interpreter, one process per seed, with ``PYTHONHASHSEED=0`` and
``-s -P`` (``-I`` would ignore the hash seed; the upstream observation depends
on string-set order) and a sorted recipe listing
(upstream's goal-per-seed depends on directory order). Upstream
``run_textcraft.py`` is never run: it reads ``KEY.txt`` and calls OpenAI.

**Episode.** ``run_episode`` drives one seed. The executor makes one model call
per action (purpose ``agent``); the first line of the reply (at most
``MAX_ACTION_CHARS``) is sent to the environment, which alone decides inventory,
reward, and termination. An attempt ends when its target is in the inventory
(a read of the environment's state, not an action), at the top goal's reward,
or when its step allowance is spent. ``adapt`` at depth ``d`` follows ADaPT:
try the target directly; on failure, and while the depth allows, one planner
call returns a closed AND decomposition (``DECOMPOSE_SCHEMA``: 2-5
``{item, count}`` subgoals, each checked by inventory), every child is solved
recursively in order, and the target is then retried. The total action budget
is ``max_steps * max_depth`` (depth 1 is exactly one direct executor budget),
the same rule as the own-suite ``adapt`` mode. Success is the environment's
reward for the goal, never prose.

**Evidence.** Every action, observation, inventory read, decomposition, and
model call (hashes and usage) goes to the run-owned evidence file in order,
with the goal and initial observation hashes. CPU tests use a tiny synthetic
stand-in package with the same contract and a scripted model; that is plumbing
evidence, never a TextCraft score.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .drivers import DRIVER_FLAGS

DRIVER = Path(__file__).resolve().parent / "drivers" / "textcraft_env.py"
SOURCE_FILES = ("TextCraft/env.py", "TextCraft/utils.py", "TextCraft/crafting_tree.py")
ACTION_PATTERNS = (re.compile(r"craft (.*) using (.*)"), re.compile(r"get ([0-9]+) (.*)"), re.compile(r"inventory"))
MAX_ACTION_CHARS = 200
PROMPT_VERSION = "textcraft-adapt-v1"
EXECUTOR_SYSTEM = (
    "You are playing a text crafting game. Each turn, reply with exactly one action on one line: "
    "'get <count> <item>' to fetch a base item, 'craft <count> <item> using <count> <item>, <count> <item>' to craft "
    "with one of the listed crafting commands, or 'inventory'. Use only the crafting commands you are given."
)
DECOMPOSE_INSTRUCTION = (
    "The direct attempt did not finish. Split the target into 2 to 5 intermediate items to obtain first, in order, as "
    "JSON {\"children\": [{\"item\": <item name>, \"count\": <number>}]}."
)
DECOMPOSE_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["children"],
    "properties": {"children": {"type": "array", "minItems": 2, "maxItems": 5, "items": {
        "type": "object", "additionalProperties": False, "required": ["item", "count"],
        "properties": {"item": {"type": "string", "minLength": 1, "maxLength": 60, "pattern": "^[a-z0-9 _]+$"},
                       "count": {"type": "integer", "minimum": 1, "maximum": 64}}}}},
}


class TextCraftError(RuntimeError):
    """The pinned TextCraft source or recipes are not what the lock names."""


class EnvironmentUnavailable(RuntimeError):
    """The environment driver failed or stopped answering: an infrastructure outcome, never a task failure."""


class ModelUnavailable(RuntimeError):
    """The model backend did not answer: an infrastructure outcome."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_source(checkout: str | Path, destination: str | Path, expected: Mapping[str, str]) -> Path:
    """Copy the pinned ``TextCraft/*.py`` files unchanged into ``destination/textcraft/``; refuse other bytes."""
    checkout, destination = Path(checkout), Path(destination)
    package = destination / "textcraft"
    package.mkdir(parents=True, exist_ok=True)
    for relative in SOURCE_FILES:
        source = checkout / relative
        if not source.is_file() or _sha256(source) != expected.get(relative):
            raise TextCraftError(f"{relative} is missing or differs from the pinned commit")
        shutil.copyfile(source, package / Path(relative).name)
    (package / "__init__.py").write_text("", encoding="utf-8")
    return destination


def recipe_tree_sha256(recipes: str | Path) -> tuple[int, str]:
    """``(file count, tree hash)``: sha256 over ``<name>\\t<sha256>\\n`` for every file, names sorted."""
    recipes = Path(recipes)
    names = sorted(path.name for path in recipes.iterdir())
    if any(not (recipes / name).is_file() or (recipes / name).is_symlink() for name in names):
        raise TextCraftError("the recipe directory may hold regular files only")
    lines = "".join(f"{name}\t{_sha256(recipes / name)}\n" for name in names)
    return len(names), hashlib.sha256(lines.encode("utf-8")).hexdigest()


def verify_recipes(minecraft_dir: str | Path, *, files: int, tree_sha256: str) -> dict[str, Any]:
    count, digest = recipe_tree_sha256(Path(minecraft_dir) / "recipes")
    if (count, digest) != (files, tree_sha256):
        raise TextCraftError(f"the recipe tree ({count} files, {digest[:12]}) is not the pinned tree")
    return {"files": count, "tree_sha256": digest}


def item_id(name: str) -> str:
    return "minecraft:" + name.strip().replace(" ", "_")


def item_name(identifier: str) -> str:
    return identifier.replace("minecraft:", "").replace("_", " ")


def parse_action(text: str | None) -> tuple[str | None, bool]:
    """``(the line sent to the environment, whether it matches an upstream action form)``."""
    if not text:
        return None, False
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    line = line.lstrip("> ").strip()[:MAX_ACTION_CHARS]
    if not line:
        return None, False
    return line, any(pattern.match(line) for pattern in ACTION_PATTERNS)


# The environment process


class EnvClient:
    """One seed's environment in its own isolated process (see ``drivers/textcraft_env.py``)."""

    def __init__(self, python: str | Path, source_dir: str | Path, minecraft_dir: str | Path, seed: int, *,
                 timeout_s: float = 60.0) -> None:
        self.args = [str(python), *DRIVER_FLAGS, str(DRIVER), str(Path(source_dir).resolve()),
                     str(Path(minecraft_dir).resolve()), str(int(seed))]
        self.timeout_s, self.process, self.reset_record = timeout_s, None, None

    def start(self) -> dict[str, Any]:
        keep = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "TMPDIR") if name in os.environ}
        try:
            self.process = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True, env={**keep, "PYTHONHASHSEED": "0"})
        except OSError as exc:
            raise EnvironmentUnavailable(f"cannot start the environment driver: {exc}") from exc
        self.reset_record = self._read("reset")
        return self.reset_record

    def _read(self, expected: str) -> dict[str, Any]:
        assert self.process is not None and self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise EnvironmentUnavailable(f"the environment driver stopped before answering {expected!r}")
        record = json.loads(line)
        if record.get("event") != expected:
            raise EnvironmentUnavailable(f"the environment driver answered {record.get('event')!r}, not {expected!r}")
        return record

    def _send(self, request: Mapping[str, Any], expected: str) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None or self.process.poll() is not None:
            raise EnvironmentUnavailable("the environment driver is not running")
        try:
            self.process.stdin.write(json.dumps(dict(request)) + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise EnvironmentUnavailable(f"the environment driver closed: {exc}") from exc
        return self._read(expected)

    def step(self, action: str) -> dict[str, Any]:
        return self._send({"op": "step", "action": action}, "step")

    def inventory(self) -> dict[str, int]:
        return dict(self._send({"op": "inventory"}, "inventory")["inventory"])

    def close(self) -> None:
        if self.process is not None:
            try:
                if self.process.poll() is None and self.process.stdin is not None:
                    self.process.stdin.write(json.dumps({"op": "close"}) + "\n")
                    self.process.stdin.flush()
                self.process.wait(timeout=self.timeout_s)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
            self.process = None

    def __enter__(self) -> EnvClient:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# The episode


@dataclass(frozen=True)
class TextCraftConfig:
    """Everything that shapes an episode; hashed into the run manifest."""

    max_depth: int = 1
    max_steps: int = 40  # per executor attempt (upstream's max_runs); the total is max_steps * max_depth
    max_tokens: int = 64
    history: int = 8
    decompose_max_tokens: int = 256

    def __post_init__(self) -> None:
        if not 1 <= self.max_depth <= 4 or not 1 <= self.max_steps <= 200 or self.history < 1:
            raise ValueError("max_depth is 1-4, max_steps 1-200, history at least 1")

    @property
    def total_steps(self) -> int:
        return self.max_steps * self.max_depth

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "prompt_version": PROMPT_VERSION,
                "prompt_sha256": canonical_hash({"system": EXECUTOR_SYSTEM, "decompose": DECOMPOSE_INSTRUCTION}),
                "decompose_schema_sha256": canonical_hash(DECOMPOSE_SCHEMA), "driver_sha256": _sha256(DRIVER)}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


class Evidence:
    """The run-owned ordered evidence of one episode (JSON lines, hashed at the end)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.seq = 0

    def add(self, kind: str, **fields: Any) -> None:
        self.seq += 1
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"seq": self.seq, "kind": kind, **fields}, sort_keys=True) + "\n")

    @property
    def sha256(self) -> str:
        return _sha256(self.path)


def split_observation(observation: str) -> tuple[str, str]:
    commands, _, goal = observation.partition("Goal: ")
    return commands.strip(), goal.strip()


def run_episode(seed: int, *, env_factory: Callable[[int], EnvClient], model: Any, config: TextCraftConfig, owner: str,
                evidence_path: str | Path) -> dict[str, Any]:
    """One seed under ``adapt`` at ``config.max_depth`` (module docstring). Raises the ``*Unavailable`` errors for
    infrastructure; every other ending is an agent outcome decided by the environment."""
    evidence = Evidence(evidence_path)
    calls: Counter = Counter()
    usage = Counter()
    state = {"steps": 0, "success": False, "depth": 1, "decompositions": 0, "invalid_actions": 0}
    with env_factory(seed) as env:
        reset = env.reset_record
        commands, goal_text = split_observation(reset["observation"])
        goal = reset["goal"]
        evidence.add("reset", seed=seed, goal=goal, observation_sha256=canonical_hash(reset["observation"]),
                     commands_sha256=canonical_hash(commands))

        def ask(purpose: str, messages: list[dict[str, str]], schema: Mapping[str, Any] | None, max_tokens: int) -> str | None:
            reply = model.call(purpose, messages, dict(schema) if schema is not None else None, owner=owner,
                               max_tokens=max_tokens)
            status = reply.get("status")
            if status == "unavailable":
                raise ModelUnavailable(str(reply.get("error") or "unavailable"))
            calls[purpose] += 1
            for key, value in (reply.get("usage") or {}).items():
                usage[key] += int(value or 0)
            evidence.add("model_call", purpose=purpose, status=status,
                         request_sha256=canonical_hash({"messages": messages, "schema": schema}),
                         response_sha256=canonical_hash(reply.get("content")), usage=dict(reply.get("usage") or {}))
            return reply.get("content") if status == "ok" else None

        def executor(target: str, count: int, top: bool) -> bool:
            allowance = min(config.max_steps, config.total_steps - state["steps"])
            history: list[str] = []
            label = f"craft {item_name(target)}" if top else f"obtain {count} {item_name(target)}"
            for _ in range(allowance):
                messages = [{"role": "system", "content": EXECUTOR_SYSTEM},
                            {"role": "user", "content": f"Crafting commands:\n{commands}\n\nGoal: {label}.\n\n"
                                                        + ("Recent turns:\n" + "\n".join(history[-config.history:])
                                                           if history else "No actions yet.")}]
                action, well_formed = parse_action(ask("agent", messages, None, config.max_tokens))
                state["steps"] += 1
                if action is None:
                    state["invalid_actions"] += 1
                    evidence.add("action", target=target, action=None, well_formed=False, observation=None)
                    history.append("> (no action)")
                    continue
                state["invalid_actions"] += 0 if well_formed else 1
                result = env.step(action)
                evidence.add("action", target=target, action=action, well_formed=well_formed,
                             observation=result["observation"], reward=result["reward"],
                             terminated=result["terminated"], inventory=result["inventory"])
                history.append(f"> {action}\n{result['observation']}")
                if top and result["reward"] == 1:
                    state["success"] = True
                    return True
                if not top:
                    inventory = env.inventory()
                    evidence.add("inventory_read", target=target, inventory=inventory)
                    if inventory.get(target, 0) >= count:
                        return True
            return False

        def solve(target: str, count: int, depth: int, top: bool) -> bool:
            state["depth"] = max(state["depth"], depth)
            if executor(target, count, top) or state["success"]:
                return True
            if depth >= config.max_depth or state["steps"] >= config.total_steps:
                return False
            inventory = env.inventory()
            messages = [{"role": "system", "content": EXECUTOR_SYSTEM},
                        {"role": "user", "content": f"Crafting commands:\n{commands}\n\nTarget: {count} {item_name(target)}."
                                                    f"\nInventory: {json.dumps(inventory, sort_keys=True)}\n\n"
                                                    + DECOMPOSE_INSTRUCTION}]
            text = ask("planner", messages, DECOMPOSE_SCHEMA, config.decompose_max_tokens)
            children = _parse_children(text)
            evidence.add("decomposition", target=target, depth=depth, valid=children is not None,
                         children=children or [])
            if children is None:
                return False
            state["decompositions"] += 1
            for child in children:
                if not solve(item_id(child["item"]), child["count"], depth + 1, False):
                    return False
                if state["steps"] >= config.total_steps:
                    return False
            return executor(target, count, top) or state["success"]

        solve(goal, 1, 1, True)
    if state["success"]:
        outcome = "success"
    elif state["steps"] >= config.total_steps:
        outcome = "budget_exhausted"
    else:
        outcome = "failure"
    evidence.add("finished", outcome=outcome, steps=state["steps"])
    return {"seed": seed, "goal": goal, "goal_sha256": canonical_hash(goal_text),
            "initial_sha256": canonical_hash(reset["observation"]), "outcome": outcome, "task_success": state["success"],
            "steps": state["steps"], "max_depth": config.max_depth, "depth_reached": state["depth"],
            "decompositions": state["decompositions"], "invalid_actions": state["invalid_actions"],
            "model_calls": sum(calls.values()), "purposes": dict(sorted(calls.items())),
            "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
            "evidence_sha256": evidence.sha256}


def _parse_children(text: str | None) -> list[dict[str, Any]] | None:
    import jsonschema

    if text is None:
        return None
    try:
        value = json.loads(text)
        jsonschema.validate(value, DECOMPOSE_SCHEMA)
    except (TypeError, ValueError, jsonschema.ValidationError):
        return None
    return [{"item": child["item"].strip(), "count": child["count"]} for child in value["children"]]


def depth_points(records: Mapping[int, list[Mapping[str, Any]]]) -> dict[str, Any]:
    """The TextCraft depth curve from episode records only; every depth must hold the same seeds."""
    from toolsmith.evaluation.metrics import wilson_interval

    seeds = None
    points = []
    for depth, episodes in sorted(records.items()):
        ids = sorted(e["seed"] for e in episodes)
        if seeds is None:
            seeds = ids
        elif ids != seeds:
            raise ValueError(f"depth {depth} holds other seeds than the first depth; the curve needs identical seeds")
        scored = [e for e in episodes if e.get("task_success") is not None]
        successes = sum(1 for e in scored if e["task_success"])
        points.append({"max_depth": depth, "episodes": len(episodes), "scored": len(scored), "successes": successes,
                       "interval": wilson_interval(successes, len(scored)) if scored else None,
                       "decomposed": sum(1 for e in scored if e.get("decompositions")),
                       "model_calls": sum(int(e.get("model_calls") or 0) for e in episodes),
                       "steps": sum(int(e.get("steps") or 0) for e in episodes),
                       "infrastructure": sorted(e["seed"] for e in episodes if e.get("task_success") is None)})
    return {"seeds": seeds or [], "points": points}


__all__ = [
    "DECOMPOSE_SCHEMA",
    "DRIVER",
    "EnvClient",
    "EnvironmentUnavailable",
    "Evidence",
    "ModelUnavailable",
    "SOURCE_FILES",
    "TextCraftConfig",
    "TextCraftError",
    "depth_points",
    "item_id",
    "item_name",
    "parse_action",
    "prepare_source",
    "recipe_tree_sha256",
    "run_episode",
    "split_observation",
    "verify_recipes",
]
