"""Small scripted actors and team builders shared by the Switchboard tests (CPU only; no model, no network)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from switchboard.agents import AgentBudget
from switchboard.kernel import Actor, ActorRegistry, ChildLink, Step
from switchboard.mailbox import MailboxBounds
from switchboard.manifest import AgentSpec, InitialMessage, TeamSpec, build_team_manifest, suite_identity

FAKE_HF = "hf_" + "Q" * 30
FAKE_LOCAL = "local-key-" + "z" * 24


class Lead(Actor):
    """Briefs every child, waits for one result each, then completes (children complete on their own)."""

    kind = "lead"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.results: list[str] = []

    def handle(self, ctx, message):
        if message.sender == "kernel":
            briefs = [ctx.send(child, "brief", {"n": index, **self.config.get("brief", {})})
                      for index, child in enumerate(ctx.children)]
            return Step.wait(ctx.children, *briefs)
        if message.kind == "result":
            self.results.append(message.sender)
            if len(self.results) >= len(ctx.children):
                return Step.complete(reason="all results")
            return Step.wait(ctx.children)
        if message.kind == "failure":
            return Step.fail(self.config.get("on_child_failure", "child_failed"), "a child failed")
        return Step.wait(ctx.children)

    def snapshot(self):
        return {"results": list(self.results)}

    def restore(self, state):
        self.results = list(state.get("results", []))


class Echo(Actor):
    """Replies with one result to its parent and completes; config can make it fail, raise, or send many."""

    kind = "echo"

    def handle(self, ctx, message):
        mode = self.config.get("mode", "ok")
        if mode == "raise":
            raise ValueError("scripted handler error with a secret-free message")
        if mode == "fail":
            return Step.fail("failure", "scripted failure")
        if mode == "flood":
            target = self.config["target"]
            return Step.complete(*[ctx.send(target, "brief", {"i": index}) for index in range(self.config["count"])],
                                 ctx.send(ctx.parent_id, "result", {"done": True}))
        if mode == "link":
            link = self.config["link"]
            return Step(sends=(ctx.send(ctx.parent_id, "result", {"linked": True}),), then="complete",
                        links=(ChildLink(link["kind"], link["path"], link["sha256"], link["bytes"]),))
        return Step.complete(ctx.send(ctx.parent_id, "result", {"echo": message.payload.get("n")}, retries=1))


class Sink(Actor):
    """Never answers ordinary messages (it only idles); records how many it handled."""

    kind = "sink"

    def __init__(self, config=None):
        super().__init__(config)
        self.handled = 0

    def handle(self, ctx, message):
        self.handled += 1
        if message.payload.get("stop"):
            return Step.complete()
        return Step()

    def snapshot(self):
        return {"handled": self.handled}

    def restore(self, state):
        self.handled = int(state.get("handled", 0))


class Waiter(Actor):
    """Waits on a configured agent after its first message (a dependency that may never be satisfied)."""

    kind = "waiter"

    def handle(self, ctx, message):
        return Step.wait([self.config["on"]], *([ctx.send(self.config["ask"], "question", {"q": 1})]
                                                if self.config.get("ask") and message.sender != self.config["ask"]
                                                and message.kind != "question" else []))


class Pusher(Actor):
    """On its first message, sends ``count`` briefs to ``target`` (a backpressure source); later messages idle."""

    kind = "pusher"

    def __init__(self, config=None):
        super().__init__(config)
        self.pushed = False

    def handle(self, ctx, message):
        if self.pushed or message.kind != "brief":
            return Step()
        self.pushed = True
        timeout = self.config.get("send_timeout_s")
        return Step(sends=tuple(ctx.send(self.config["target"], "brief", {"i": index})
                                for index in range(self.config["count"])), send_timeout_s=timeout)

    def snapshot(self):
        return {"pushed": self.pushed}

    def restore(self, state):
        self.pushed = bool(state.get("pushed", False))


ACTORS = {"lead": Lead, "echo": Echo, "sink": Sink, "waiter": Waiter, "pusher": Pusher}


def registry(extra: Mapping[str, type[Actor]] | None = None) -> ActorRegistry:
    return ActorRegistry({**ACTORS, **(extra or {})})


def team(agents: Sequence[AgentSpec], *, initial: Sequence[InitialMessage] | None = None, **options: Any) -> TeamSpec:
    root = next(agent.agent_id for agent in agents if agent.parent_id is None)
    return TeamSpec(tuple(agents), tuple(initial or (InitialMessage(root, "brief", {"task": "go"}),)), **options)


def lead_team(children: int = 2, *, child_config: Mapping[str, Any] | None = None, **options: Any) -> TeamSpec:
    agents = [AgentSpec("lead", "lead", None, "lead")]
    agents += [AgentSpec(f"w{index}", "worker", "lead", "echo", dict(child_config or {})) for index in range(children)]
    return team(agents, **options)


def manifest_for(spec: TeamSpec, *, run_id: str = "sb-test", task_id: str = "kernel_test", **fields: Any):
    reg = fields.pop("registry", None) or registry()
    return build_team_manifest(run_id, suite=suite_identity("switchboard_test", {"t": 1}), task_id=task_id, team=spec,
                               adapters=reg.identity(), code={"switchboard": "test"}, **fields)


def journal_events(path: Path) -> list[dict[str, Any]]:
    import json

    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def small_bounds(messages: int = 1, control: int = 2) -> MailboxBounds:
    return MailboxBounds(max_messages=messages, max_bytes=messages * 2048, control_messages=control,
                         control_bytes=control * 2048)


__all__ = [
    "ACTORS",
    "AgentBudget",
    "AgentSpec",
    "Echo",
    "FAKE_HF",
    "FAKE_LOCAL",
    "InitialMessage",
    "Lead",
    "Pusher",
    "Sink",
    "Waiter",
    "journal_events",
    "lead_team",
    "manifest_for",
    "registry",
    "small_bounds",
    "team",
]
