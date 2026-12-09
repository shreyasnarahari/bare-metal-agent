"""MARBLE pins, the isolated driver's helpers and shims, strict verdicts, manifests, the broker, sandbox, and stand-in runs."""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from switchboard.eval.marble import (
    DATABASE_REASON,
    NETWORK_REASON,
    NO_EVALUATOR,
    PROTOCOLS,
    MarbleError,
    MarbleRunner,
    PathMap,
    driver_problems,
    load_cases,
    load_lock,
    marble_manifest,
    marble_provision_commands,
    marble_summary,
    marble_units,
    recompute,
    select_cases,
    strict_scores,
)
from switchboard.eval.public_broker import (
    SandboxSpec,
    SandboxUnsupported,
    SwitchboardPublicBroker,
    local_profiles,
    marble_driver_environment,
    marble_fleet,
    profile_names,
    sandbox_argv,
    sandbox_spec,
)

ROOT = Path(__file__).parent.parent
DRIVER = ROOT / "src" / "switchboard" / "eval" / "drivers" / "marble_driver.py"
STANDIN = ROOT / "tests" / "fixtures" / "switchboard" / "public" / "marble_standin"
PLAN_PINS = {"pyproject.toml": "642b91ab2d862a258126694d6cf86255c102bee962c9cc8e4fc47b723a17ccce",
             "marble/main.py": "e9807d339dccb0f3c9d87cb0700142767c1b91c7fc094fc1eb5927121a4c7392",
             "marble/engine/engine.py": "649867349144d057db96638275568186b67d379d3b07b5a1b4884d17e94c7c52",
             "marble/graph/agent_graph.py": "ea4940c352ebeefe477e134fa1d27b2353a5d14de92875a2fda3481e5cf383a6",
             "marble/llms/model_prompting.py": "1d0a860256239876f2c4bfdae32dd0cd9be62315ffcbca88b751ea0fa8033de5",
             "marble/evaluator/evaluator.py": "cc9234a9003792538acc5e01579f484d16446da696319cb0c34a7f3466990ad8",
             "marble/environments/research_env.py": "24d65b9ff111b7309e7ce37e4114799eed6efe78225f414c0943a8bca203b0d8",
             "marble/configs/coding_config/coding_config.yaml": "307431797921821c802b8d85a37e192cb81411a8e28db6294a1d317da9a88995",
             "marble/configs/test_config_research/profile_1.yaml":
                 "59b9ec14332c48dfbe7bd88b667f3f898f951e50e311e86b9efa2e0e5f6d48b0"}


def load_driver():
    spec = importlib.util.spec_from_file_location("sb_marble_driver_under_test", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def driver():
    return load_driver()


@pytest.fixture(scope="module")
def lock():
    from switchboard.eval.gates import fixture_lock

    return fixture_lock()


def test_the_lock_pins_the_inspected_marble_commit_files_data_and_driver():
    lock = load_lock()
    marble = lock["marble"]
    assert marble["source"]["commit"] == "8892e9cfb69282db568e6b018f2b1cd8eec31ba6"
    assert {name: pin["sha256"] for name, pin in marble["source"]["files"].items() if name in PLAN_PINS} == PLAN_PINS
    assert marble["data"]["research"] == {"path": "multiagentbench/research/research_main.jsonl", "bytes": 1791147,
                                          "rows": 100,
                                          "sha256": "1c7583f1ee0583ac12a625fb5c19de7b5983344dde89a2254c1782d6309310e9"}
    assert marble["data"]["coding"]["sha256"] == "5b2165d9ca80758c58cd42d889d3c4b8c6f658770652578bb81583a1ae65e90f"
    assert marble["data"]["coding"]["bytes"] == 186473 and marble["data"]["coding"]["rows"] == 100
    assert tuple(marble["protocols"]) == PROTOCOLS and marble["database"]["status"] == DATABASE_REASON
    assert marble["package"]["python"] == "3.11" and marble["package"]["requires_python"] == ">=3.9,<3.12"
    assert marble["package"]["direct"]["litellm"] == "1.53.1" and "1.52.1" in marble["package"]["deviation"]
    assert marble["launcher"]["argv"][1] == "--config_path"
    shim = marble["shims"]["evaluator_parse_research_ratings_syntax_v1"]
    assert shim["approved"] is False and shim["file_sha256"] == PLAN_PINS["marble/evaluator/evaluator.py"]
    assert any("does not parse" in item for item in marble["upstream_findings"])
    assert driver_problems(lock) == []
    assert lock["drivers"]["marble_driver.py"] == hashlib.sha256(DRIVER.read_bytes()).hexdigest()
    assert lock["heterogeneous"]["gguf"]["bytes"] == 2497280256 and lock["heterogeneous"]["primary"] is False
    edited = {**lock, "drivers": {"marble_driver.py": "0" * 64}}
    assert driver_problems(edited) == ["driver marble_driver.py: sha256 differs from the lock"]
    bad = json.loads(json.dumps(lock))
    bad["marble"]["source"]["commit"] = "short"
    path = ROOT / "tests" / "fixtures" / "switchboard" / "public"
    (tmp := path.parent / "bad-lock.json").write_text(json.dumps(bad), encoding="utf-8")
    try:
        with pytest.raises(MarbleError, match="full git sha"):
            load_lock(tmp)
    finally:
        tmp.unlink()


def test_the_driver_imports_only_the_standard_library_at_module_level():
    import ast

    tree = ast.parse(DRIVER.read_text(encoding="utf-8"))
    top = {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    top |= {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom) and node.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}
    assert "switchboard" not in DRIVER.read_text(encoding="utf-8").split('"""', 2)[2].split("def ")[0]


def test_refusals_are_base_exceptions_that_upstream_retries_cannot_swallow(driver):
    assert issubclass(driver.DriverInfrastructure, BaseException) and not issubclass(driver.DriverInfrastructure, Exception)
    assert issubclass(driver.ModelRefused, BaseException) and not issubclass(driver.ModelRefused, Exception)

    def retrying(call):
        for _ in range(5):
            try:
                return call()
            except Exception:  # what MARBLE's api_calling_error_exponential_backoff does
                continue
        return None

    def refuse():
        raise driver.ModelRefused("profile_not_allowed", "hosted")

    with pytest.raises(driver.ModelRefused):
        retrying(refuse)


def test_configs_route_every_model_to_local_profiles_and_keep_upstream_task_text(driver):
    profiles = {"agent": "local-agent", "judge": "local-judge"}
    template = {"llm": "gpt-4o-mini", "environment": {"type": "Coding", "workspace_dir": "workspace"},
                "task": {"content": "Software Development Task:\n\nOld program.\n1. Implementation requirements:\n   - old\n"
                                    "\n\n2. Project structure:\n   - solution.py"},
                "agents": [{"agent_id": "a1", "llm": "gpt-3.5-turbo"}], "metrics": {"evaluate_llm": "gpt-4o"},
                "output": {"file_path": "x"}}
    row = {"content": "New program.", "requirements": ["first", "second"]}
    base = driver.base_config("coding", row, template=template, research_defaults={})
    assert base["task"]["content"] == ("Software Development Task:\n\nNew program.\n1. Implementation requirements:\n"
                                       "   - first\n   - second\n\n\n2. Project structure:\n   - solution.py")
    assert base["environment"]["workspace_dir"] == "marble/workspace"
    assert driver.hosted_routes(base, set(profiles.values())) == ["/llm=gpt-4o-mini", "/agents/0/llm=gpt-3.5-turbo",
                                                                  "/metrics/evaluate_llm=gpt-4o"]
    config = driver.protocol_config(base, protocol="tree", profiles=profiles, output_path="result/tree.jsonl")
    assert config["coordinate_mode"] == "tree" and config["llm"] == "local-agent"
    assert config["agents"][0]["llm"] == "local-agent" and config["metrics"]["evaluate_llm"] == "local-judge"
    assert driver.hosted_routes(config, set(profiles.values())) == []
    assert driver.hosted_routes({"metrics": {"evaluate_llm": {"model": "gpt-4o"}}}, set()) == ["/metrics/evaluate_llm/model=gpt-4o"]
    with pytest.raises(ValueError):
        driver.protocol_config(base, protocol="debate", profiles=profiles, output_path="x")
    research = driver.base_config("research", {"task_id": 1, "scenario": "R", "environment": {"type": "", "name": ""},
                                               "memory": {"type": ""}, "llm": ""},
                                  template=None, research_defaults={"environment": {"type": "Research", "name": "N",
                                                                                    "max_iterations": 5},
                                                                    "memory": {"type": "BaseMemory"}})
    assert research["environment"] == {"type": "Research", "name": "N", "max_iterations": 5}
    assert research["memory"] == {"type": "BaseMemory"} and "task_id" not in research


def test_sampling_and_the_shim_refuse_anything_undeclared(driver):
    assert driver.sampling_from({"temperature": 0.0, "max_tokens": 512, "n": 1, "stream": None, "base_url": None},
                                {"seed": 0}) == {"temperature": 0.0, "max_tokens": 512, "seed": 0}
    for bad in ({"n": 2}, {"stream": True}, {"base_url": "https://api.example"}, {"logprobs": True}):
        with pytest.raises(driver.ModelRefused):
            driver.sampling_from(bad, {})
    shim = driver.Shim(None, "e", {"profiles": {"agent": "a", "judge": "j"}})
    with pytest.raises(driver.ModelRefused, match="profile_not_allowed"):
        shim(model="gpt-4o-mini", messages=[])
    with pytest.raises(driver.ModelRefused, match="only inside an evaluator"):
        shim(model="j", messages=[])
    shim.phase = "evaluate_task_research"
    with pytest.raises(driver.ModelRefused, match="agent profile"):
        shim(model="a", messages=[])
    assert shim.refused == ["gpt-4o-mini"] and len(shim.errors) == 3
    with pytest.raises(driver.ModelRefused, match="must differ"):
        driver.Shim(None, "e", {"profiles": {"agent": "x", "judge": "x"}})


def test_the_source_shim_applies_only_to_the_pinned_file_and_is_never_on_by_default(driver, tmp_path):
    spec = driver.SOURCE_SHIMS["evaluator_parse_research_ratings_syntax_v1"]
    assert spec["old"].count("except json.JSONDecodeError") == 1 and spec["new"].count("try:") == 1
    import ast

    ast.parse("class E:\n    def parse_research_ratings(self, assistant_answer):\n" + spec["new"])
    with pytest.raises(SyntaxError):
        ast.parse("class E:\n    def parse_research_ratings(self, assistant_answer):\n" + spec["old"])
    (tmp_path / "marble" / "evaluator").mkdir(parents=True)
    (tmp_path / "marble" / "evaluator" / "evaluator.py").write_text("x = 1\n", encoding="utf-8")
    shim = driver.SourceShim("evaluator_parse_research_ratings_syntax_v1", str(tmp_path))
    module = SimpleNamespace(__dict__={})
    with pytest.raises(ImportError, match="not the pinned file"):
        shim.exec_module(module)
    with pytest.raises(driver.ModelRefused, match="unknown source shims"):
        driver.install_shims(["anything_else"], str(tmp_path))


@pytest.mark.skipif(not os.environ.get("SWITCHBOARD_EVAL_CACHE"), reason="needs SWITCHBOARD_EVAL_CACHE with the pinned MARBLE checkout")
def test_the_source_shim_patches_the_real_pinned_evaluator_to_parse(driver):
    from switchboard.eval.marble import marble_cache_layout

    checkout = marble_cache_layout(os.environ["SWITCHBOARD_EVAL_CACHE"], load_lock())["checkout"]
    path = checkout / "marble" / "evaluator" / "evaluator.py"
    if not path.is_file():
        pytest.skip("the pinned checkout is not in the cache")
    import ast

    source = path.read_text(encoding="utf-8")
    with pytest.raises(SyntaxError):
        ast.parse(source)
    spec = driver.SOURCE_SHIMS["evaluator_parse_research_ratings_syntax_v1"]
    patched = source.replace(spec["old"], spec["new"])
    ast.parse(patched)
    assert driver.sha256_text(patched) == spec["patched_sha256"]


def evidence(**changes):
    value = {"scenario": "research", "protocol": "star", "case_id": "research-1", "status": "completed",
             "calls": [{"purpose": "agent", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
                       {"purpose": "judge", "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}],
             "evaluator": [{"method": "evaluate_task_research", "request_id": "r2",
                            "content": '{"innovation": 4, "safety": 5, "feasibility": 3}'}],
             "output": {"summary": {"task_evaluation": {"innovation": 4, "safety": 5, "feasibility": 3}}},
             "launcher": {"flag": "--config_path"}, "network_attempts": [], "files": []}
    value.update(changes)
    return value


def test_verdicts_are_recomputed_strictly_from_retained_evidence():
    scored = recompute(evidence())
    assert scored["outcome"] == "scored" and scored["score"] == 4.0 and scored["comparison"] == "match"
    assert scored["usage"] == {"prompt_tokens": 17, "completion_tokens": 8, "total_tokens": 25}
    assert scored["calls_by_purpose"] == {"agent": 1, "judge": 1} and scored["usage_source"] == "broker"
    invalid = recompute(evidence(evaluator=[{"method": "evaluate_task_research", "content": "great idea"}],
                                 output={"summary": {"task_evaluation": {}}}))
    assert invalid["outcome"] == "invalid_prediction" and invalid["reason"] == "judge_invalid:no_json_object"
    assert invalid["upstream_default_on_parse_failure"] is True and invalid["score"] is None
    mismatch = recompute(evidence(output={"summary": {"task_evaluation": {"innovation": 1, "safety": 5, "feasibility": 3}}}))
    assert mismatch["outcome"] == "harness_failure" and mismatch["reason"] == "harness_failure:replay_mismatch"
    chain = recompute(evidence(protocol="chain", output={"summary": {}}))
    assert chain["outcome"] == "scored" and chain["comparison"] == "upstream_not_written"
    coding = recompute(evidence(scenario="coding", protocol="graph", files=[{"path": "marble/workspace/solution.py"}]))
    assert coding["outcome"] == "not_applicable" and coding["reason"] == NO_EVALUATOR
    assert coding["artifacts"] == ["marble/workspace/solution.py"]
    defaults = recompute(evidence(scenario="coding", protocol="star", evaluator=[
        {"method": "evaluate_code_quality", "content": "nope"}], output={"summary": {"code_quality": {
            "instruction_following": 1, "executability": 1, "consistency": 1, "quality": 1}}}))
    assert defaults["outcome"] == "invalid_prediction" and defaults["upstream_default_on_parse_failure"] is True
    assert recompute(evidence(status=NETWORK_REASON))["outcome"] == "unsupported"
    refused = recompute(evidence(status="refused", error={"code": "profile_not_allowed"}))
    assert refused["outcome"] == "harness_failure" and "profile_not_allowed" in refused["reason"]
    assert recompute(evidence(status="engine_error", evaluator=[]))["reason"] == "engine_error_before_evaluation"
    assert strict_scores("evaluate_code_quality", '{"instruction_following": 9, "executability": 3, "consistency": 2, '
                                                   '"quality": 2}') == (None, "out_of_range:instruction_following")
    assert strict_scores("evaluate_task_research", '{"innovation": "4", "safety": 5.0, "feasibility": 2}')[0] == {
        "innovation": 4, "safety": 5, "feasibility": 2}
    assert strict_scores("evaluate_task_research", '{"innovation": true, "safety": 5, "feasibility": 2}')[0] is None


def test_manifests_declare_subsets_exclusions_and_refusals(lock):
    names = profile_names(local_profiles())
    cases = load_cases(STANDIN, lock, "coding")
    assert [case.case_id for case in cases] == ["coding-1", "coding-2", "coding-3"]
    chosen = select_cases(cases, count=2, seed=0)
    assert [case.case_id for case in chosen] == sorted(case.case_id for case in chosen) and len(chosen) == 2
    assert select_cases(cases, count=2, seed=0) == chosen and select_cases(cases, count=10, seed=0) == cases
    manifest = marble_manifest("coding", cases, count=2, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                               sandbox={"profile": "x"}, evidence_class="cpu_control")
    assert manifest.official is False and manifest.kind == "requested_scope_subset" and manifest.unit_exclusion is None
    assert len(marble_units(manifest)) == 8 and {unit.protocol for unit in marble_units(manifest)} == set(PROTOCOLS)
    research = marble_manifest("research", load_cases(STANDIN, lock, "research"), count=2, seed=0, profiles=names,
                               lock=lock, lock_digest="0" * 64, sandbox={"profile": "x"})
    assert research.unit_exclusion == NETWORK_REASON
    unsandboxed = marble_manifest("coding", cases, count=2, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                                  sandbox=None, sandbox_reason="unsupported:sandbox:bwrap.netns")
    assert unsandboxed.unit_exclusion == "unsupported:sandbox:bwrap.netns"
    database = marble_manifest("database", [], count=5, seed=0, profiles=names, lock=lock, lock_digest="0" * 64)
    assert database.unit_exclusion == DATABASE_REASON and database.selected == () and database.population == 100
    with pytest.raises(MarbleError, match="not in the lock"):
        marble_manifest("coding", cases, count=1, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                        sandbox={"profile": "x"}, shims=["made_up"])
    approved = marble_manifest("coding", cases, count=1, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                               sandbox={"profile": "x"}, shims=["evaluator_parse_research_ratings_syntax_v1"])
    assert approved.shims == ("evaluator_parse_research_ratings_syntax_v1",) and approved.sha256 != manifest.sha256
    bad = json.loads(json.dumps(lock))
    bad["marble"]["data"]["coding"]["sha256"] = "0" * 64
    with pytest.raises(MarbleError, match="differs from the lock"):
        load_cases(STANDIN, bad, "coding")


def test_the_broker_serves_only_two_purposes_on_their_own_local_profiles():
    from plumbline.eval.broker import BrokerError, ScriptedChatService

    profiles = local_profiles()
    names = profile_names(profiles)
    service = ScriptedChatService(lambda request: {"content": "ok"})
    broker = SwitchboardPublicBroker(lambda _: service, None, profiles=profiles)
    request = {"request_id": "r", "episode_id": "e", "call_name": "c", "purpose": "agent", "model_profile": names["agent"],
               "messages": [{"role": "user", "content": "hi"}], "tools": [], "sampling": {}, "schema": None}
    assert broker.handle(request)["choices"][0]["message"]["content"] == "ok"
    for change, code in (({"purpose": "user_simulator"}, "invalid_request"), ({"model_profile": "gpt-4o"}, "profile_not_allowed"),
                         ({"model_profile": names["judge"]}, "invalid_request")):
        with pytest.raises(BrokerError) as caught:
            broker.handle({**request, **change})
        assert caught.value.code == code
    with pytest.raises(ValueError, match="exactly one"):
        profile_names({"a": {"purpose": "agent"}})
    environment = marble_driver_environment(home="/tmp/h", threads=2, marble_root="/opt/marble")
    assert environment["PYTHONPATH"] == "/opt/marble" and environment["HF_HUB_OFFLINE"] == "1"
    assert not any(name in environment for name in ("HF_TOKEN", "LOCAL_KEY", "OPENAI_API_KEY"))
    with pytest.raises(ValueError):
        marble_driver_environment(home="/tmp/h", threads=1, marble_root="/m", extra={"OPENAI_API_KEY": "x"})


def test_a_driver_runs_only_in_a_proven_sandbox(tmp_path):
    class Report:
        probe_sha256 = "p" * 64

        def __init__(self, missing):
            self.missing = missing

        def capability(self, name):
            return SimpleNamespace(ok=name not in self.missing)

    with pytest.raises(SandboxUnsupported) as caught:
        sandbox_spec(None, bwrap="/usr/bin/bwrap", read_only=[], workspace=tmp_path)
    assert caught.value.reason == "unsupported:sandbox:no_probe_report"
    with pytest.raises(SandboxUnsupported) as caught:
        sandbox_spec(Report({"bwrap.netns"}), bwrap="/usr/bin/bwrap", read_only=[], workspace=tmp_path)
    assert caught.value.reason == "unsupported:sandbox:bwrap.netns"
    spec = sandbox_spec(Report(set()), bwrap="/usr/bin/bwrap", read_only=[tmp_path], workspace=tmp_path / "ws")
    argv = sandbox_argv(spec, ["/env/bin/python", "-s", "-P", "driver.py", "serve"], seccomp_fd=9)
    assert argv[0] == "/usr/bin/bwrap" and "--unshare-net" in argv and "--die-with-parent" in argv
    assert argv[argv.index("--seccomp") + 1] == "9" and argv[argv.index("--bind") + 2] == "/workspace"
    assert argv[-5:] == ["/env/bin/python", "-s", "-P", "driver.py", "serve"] and argv[-6] == "--"
    with pytest.raises(SandboxUnsupported):
        sandbox_argv(spec, ["x"], seccomp_fd=None)
    with pytest.raises(SandboxUnsupported):
        marble_fleet(python=sys.executable, marble_root=STANDIN, work=tmp_path, size=1, spec=None)
    assert isinstance(spec, SandboxSpec) and spec.as_dict()["network"].startswith("none")


def test_standin_units_run_seal_resume_replay_and_refuse_tampering(tmp_path, lock):
    from plumbline.eval.broker import ScriptedChatService
    from tidemark.scheduler import SchedulerPlan

    from switchboard.eval.gates import marble_script
    from switchboard.runtime import SwitchboardRuntime

    profiles = local_profiles()
    service = ScriptedChatService(marble_script)
    cases = load_cases(STANDIN, lock, "coding")
    manifest = marble_manifest("coding", cases, count=2, seed=1, profiles=profile_names(profiles), lock=lock,
                               lock_digest="0" * 64, sandbox={"profile": "cpu_standin"}, evidence_class="cpu_control")
    fleet = marble_fleet(python=sys.executable, marble_root=STANDIN, work=tmp_path / "fleet", size=1, spec=None,
                         allow_unsandboxed_standin=True)
    try:
        with SwitchboardRuntime(SchedulerPlan(2)) as runtime:
            broker = SwitchboardPublicBroker(lambda _: service, runtime, profiles=profiles)
            runner = MarbleRunner(tmp_path / "units", manifest, {case.case_id: case for case in cases}, fleet, broker,
                                  str(STANDIN), PathMap(tmp_path, str(tmp_path)))
            records = runner.run()
            calls, episodes = len(service.calls), fleet.stats()["episodes"]
            again = runner.run()
    finally:
        fleet.close()
    assert [row["record_sha256"] for row in again] == [row["record_sha256"] for row in records]
    assert len(service.calls) == calls and fleet.stats()["episodes"] == episodes == 8
    by_protocol = {protocol: [row for row in records if row["protocol"] == protocol] for protocol in PROTOCOLS}
    assert all(row["outcome"] in ("scored", "invalid_prediction") for protocol in ("star", "tree") for row in by_protocol[protocol])
    assert all(row["outcome"] == "not_applicable" for protocol in ("chain", "graph") for row in by_protocol[protocol])
    summary = marble_summary(records, manifest)
    assert summary["status"] == "complete" and summary["scope"]["official"] is False
    assert summary["protocols"]["graph"]["denominator"] == 0 and summary["protocols"]["graph"]["listed"]["not_applicable"]
    evidence_path = tmp_path / "units" / records[0]["evidence"]["path"]
    data = json.loads(evidence_path.read_text())
    assert data["launcher"]["argv"] == ["marble/main.py", "--config_path", data["launcher"]["argv"][2]]
    assert data["config"]["coordinate_mode"] == records[0]["protocol"] and data["shims"] == []
    evidence_path.write_text(evidence_path.read_text().replace('"completed"', '"tampered"', 1))
    with pytest.raises(MarbleError, match="evidence differs"):
        runner.replay()


def test_provisioning_fetches_only_pinned_inputs_and_builds_python_311(tmp_path):
    lock = load_lock()
    commands = marble_provision_commands(tmp_path, lock)
    argvs = [command.get("argv") for command in commands if "argv" in command]
    assert ["git", "-C", str(tmp_path / "MARBLE" / lock["marble"]["source"]["commit"]), "checkout", "-q",
            "FETCH_HEAD"] in argvs
    assert any(argv[:5] == ["uv", "venv", "-q", "--python", "3.11"] for argv in argvs)
    write = next(command for command in commands if "write" in command)
    assert "litellm==1.53.1" in write["lines"] and "pydantic==2.9.2" in write["lines"]
    assert any("MAD_human_labelled_dataset.json" in " ".join(argv) and "95118ac9" in " ".join(argv) for argv in argvs)
    assert marble_provision_commands(tmp_path, lock, present=lambda path: True) == []


@pytest.mark.skipif(not (os.environ.get("SWITCHBOARD_MARBLE_PYTHON") and os.environ.get("SWITCHBOARD_EVAL_CACHE")),
                    reason="needs SWITCHBOARD_MARBLE_PYTHON and SWITCHBOARD_EVAL_CACHE (the locked Python 3.11 environment)")
def test_the_real_isolated_environment_probe_reports_support_or_an_exact_reason(tmp_path):
    from switchboard.eval.marble import marble_cache_layout, probe_marble_environment

    lock = load_lock()
    checkout = marble_cache_layout(os.environ["SWITCHBOARD_EVAL_CACHE"], lock)["checkout"]
    probe = probe_marble_environment(os.environ["SWITCHBOARD_MARBLE_PYTHON"], lock, marble_root=checkout, work_dir=tmp_path)
    assert probe["supported"] or probe["reason"].startswith("unsupported:")
    assert probe["python"].startswith("3.11")
