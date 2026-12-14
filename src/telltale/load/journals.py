"""Read explicitly approved local chains. Keep private text out of record identities."""

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.replay import replay_episode

from ..processes import digest
from .spec import ToolTimingProfile, number


@dataclass(frozen=True)
class JournalWorkload:
    journal_sha256: str
    manifest_sha256: str
    message_hashes: tuple
    prompt_hashes: tuple
    delays: tuple
    prompts: tuple = field(repr=False)
    opening: tuple = field(repr=False)

    @classmethod
    def read(
        cls, path, *, approved_root, journal_sha256, manifest_sha256, rendered, context=None, guards=None
    ):
        path = Path(path).resolve()
        manifest = manifest_path_for(path).resolve()
        if not all(p.is_relative_to(Path(approved_root).resolve()) for p in (path, manifest)):
            raise ValueError("external_content")
        if digest(path) != journal_sha256 or digest(manifest) != manifest_sha256:
            raise ValueError("source_sha256")
        records = read_journal(path)
        if not records or records[-1]["event"] != "episode_finished":
            raise ValueError("unfinished")
        replay_episode(path, context=context, guards=guards)
        turns, hashes, prompts, delays = [], [], [], []
        counts = Counter()
        last = None
        for r in records:
            if r["event"] == "context_render":
                last = r
            elif r["event"] == "model_turn":
                if len(turns) >= len(rendered):
                    raise ValueError("missing_rendered_prompt")
                item = rendered[len(turns)]
                text = item["prompt"]
                if (
                    not isinstance(text, str)
                    or not text
                    or any(x in text.lower() for x in ("[redacted]", "<redacted", "blob://", "file://"))
                ):
                    raise ValueError("redacted_or_unresolved")
                sha = hashlib.sha256(text.encode()).hexdigest()
                if (
                    item["messages_sha256"] != r["messages_sha256"]
                    or item["prompt_sha256"] != sha
                    or last
                    and (last["prompt_sha256"] != sha or last["messages_sha256"] != r["messages_sha256"])
                ):
                    raise ValueError("changed_context")
                turns.append(r["messages_sha256"])
                hashes.append(sha)
                prompts.append(text)
                delays.append([])
                last = None
            elif r["event"] == "tool_result" and r["handler_called"]:
                tool = r["tool"]
                counts[tool] += 1
                delays[-1].append((tool, counts[tool], number(r["elapsed_s"])))
        if not turns or len(turns) != len(rendered):
            raise ValueError("missing_rendered_prompt")
        return cls(
            journal_sha256,
            manifest_sha256,
            tuple(turns),
            tuple(hashes),
            tuple(map(tuple, delays)),
            tuple(prompts),
            tuple(records[0]["messages"]),
        )


@dataclass(frozen=True)
class WorkloadEligibility:
    workloads: tuple
    omitted: tuple
    scope: str

    @classmethod
    def extract(cls, sources, *, expected):
        accepted, omitted = [], []
        for key in expected:
            if key not in sources:
                omitted.append((key, "ineligible:omitted"))
                continue
            try:
                accepted.append(JournalWorkload.read(**sources[key]))
            except Exception as exc:
                reason = str(exc)
                if reason not in {
                    "source_sha256",
                    "external_content",
                    "unfinished",
                    "missing_rendered_prompt",
                    "redacted_or_unresolved",
                    "changed_context",
                }:
                    reason = "replay_mismatch"
                omitted.append((key, "ineligible:" + reason))
        return cls(tuple(accepted), tuple(omitted), "declared_subset" if omitted else "full_suite")

    def profiles(self):
        samples = defaultdict(list)
        for work in self.workloads:
            for row in work.delays:
                for name, index, value in row:
                    samples[name, index].append(value)
        return tuple(ToolTimingProfile(*key, tuple(values)) for key, values in sorted(samples.items()))
