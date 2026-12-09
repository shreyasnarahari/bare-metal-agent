"""Stand-in of MARBLE's Engine: the four protocols, the output file, and upstream's evaluator asymmetries."""

import json
import os

from marble.evaluator.evaluator import Evaluator
from marble.llms.model_prompting import model_prompting


class Engine:
    def __init__(self, config):
        self.config = config
        self.environment = config.environment
        if self.environment.get("type") not in ("Research", "Coding"):
            raise ValueError(f"Unsupported environment type: {self.environment.get('type')}")
        if self.environment.get("type") == "Coding":
            os.makedirs(self.environment.get("workspace_dir", "workspace"), exist_ok=True)
        self.evaluator = Evaluator(metrics_config=config.metrics)
        self.task = config.task.get("content", "")
        self.coordinate_mode = config.coordination_mode
        self.agents = [agent.get("agent_id", f"agent{index}") for index, agent in enumerate(config.agents)]

    def _agent_turns(self, order):
        outputs = []
        for agent in order:
            message = model_prompting(llm_model=self.config.llm, messages=[
                {"role": "system", "content": f"You are {agent} in a {self.coordinate_mode} team."},
                {"role": "user", "content": self.task}])
            if message is None:
                raise RuntimeError("model_prompting returned None after its retries")
            outputs.append(message[0].content or "")
        return outputs

    def _run(self, order):
        summary = {"coordination_mode": self.coordinate_mode, "iterations": [], "token_usage": 123}
        outputs = self._agent_turns(order)
        summary["iterations"].append({"agents": list(order), "outputs": outputs})
        final = outputs[-1]
        if self.environment["type"] == "Coding":
            path = os.path.join(self.environment.get("workspace_dir", "workspace"), "solution.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(final)
        return summary, final

    def _finish(self, summary, final, *, research_written=True, coding_evaluated=False):
        if self.environment["type"] == "Research":
            self.evaluator.evaluate_task_research(self.task, final)
            if research_written:
                summary["task_evaluation"] = self.evaluator.metrics["task_evaluation"]
        if self.environment["type"] == "Coding" and coding_evaluated:
            code = open("MARBLE/marble/workspace/solution.py").read() if os.path.exists(
                "MARBLE/marble/workspace/solution.py") else ""
            if code:
                self.evaluator.evaluate_code_quality(task=self.task, code_result=code)
                summary["code_quality"] = self.evaluator.metrics["code_quality"]
        path = self.config.output.get("file_path", "result/discussion_output.jsonl")
        with open(path, "a") as handle:
            handle.write(json.dumps(summary) + "\n")

    def star_coordinate(self):
        summary, final = self._run(self.agents)
        self._finish(summary, final, coding_evaluated=True)

    def tree_coordinate(self):
        summary, final = self._run(list(reversed(self.agents)))
        self._finish(summary, final, coding_evaluated=True)

    def chain_coordinate(self):
        summary, final = self._run(self.agents)
        self._finish(summary, final, research_written=False)

    def graph_coordinate(self):
        summary, final = self._run(self.agents[:2])
        self._finish(summary, final)

    def start(self):
        if self.coordinate_mode == "star":
            self.star_coordinate()
        elif self.coordinate_mode == "graph":
            self.graph_coordinate()
        elif self.coordinate_mode == "chain":
            self.chain_coordinate()
        elif self.coordinate_mode == "tree":
            self.tree_coordinate()
        else:
            raise ValueError(f"Unsupported coordinate mode: {self.coordinate_mode}")
