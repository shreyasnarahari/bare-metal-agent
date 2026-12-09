"""Stand-in of MARBLE's Evaluator: relative paths and parse-failure defaults as upstream."""

import json
import os

import yaml

from marble.llms.model_prompting import model_prompting


class Evaluator:
    def __init__(self, metrics_config):
        self.metrics_config = metrics_config
        self.metrics = {"task_evaluation": {}, "code_quality": {}, "planning_score": [], "communication_score": []}
        with open("evaluator/evaluator_prompts.json", "r", encoding="utf-8") as handle:
            self.evaluation_prompts = json.load(handle)
        config = self.metrics_config.get("evaluate_llm", {})
        self.llm = config.get("model", "gpt-3.5-turbo") if isinstance(config, dict) else config

    def evaluate_task_research(self, task, result):
        prompt = self.evaluation_prompts["research"]["task_evaluation"]["prompt"].format(task=task, result=result)
        reply = model_prompting(llm_model=self.llm, messages=[{"role": "user", "content": prompt}], return_num=1,
                                max_token_num=512, temperature=0.0, top_p=None, stream=None)[0]
        ratings = self.parse_research_ratings(reply.content)
        if ratings:
            self.metrics["task_evaluation"] = ratings

    def parse_research_ratings(self, answer):
        start, end = answer.find("{"), answer.rfind("}") + 1
        if start < 0 or end <= start:
            return {}
        try:
            return {key: int(value) for key, value in json.loads(answer[start:end]).items()}
        except (ValueError, TypeError):
            return {}

    def evaluate_code_quality(self, task, code_result):
        config_path = "marble/configs/coding_config/coding_config.yaml"
        if not os.path.exists(config_path):
            return
        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        solution = ""
        if os.path.exists("marble/workspace/solution.py"):
            solution = open("marble/workspace/solution.py", encoding="utf-8").read()
        prompt = self.evaluation_prompts["coding"]["code_quality"]["prompt"].format(
            task_description=config["task"]["content"], solution=solution)
        reply = model_prompting(llm_model=self.llm, messages=[{"role": "user", "content": prompt}], return_num=1,
                                max_token_num=4096, temperature=0.0, top_p=None, stream=None)[0]
        self.metrics["code_quality"] = self.parse_code_quality_scores(reply.content)

    def parse_code_quality_scores(self, answer):
        keys = ("instruction_following", "executability", "consistency", "quality")
        try:
            start, end = answer.find("{"), answer.rfind("}") + 1
            scores = json.loads(answer[start:end])
            if all(key in scores for key in keys):
                return {key: int(scores[key]) if 1 <= int(scores[key]) <= 5 else 1 for key in keys}
        except Exception:
            pass
        return {key: 1 for key in keys}  # upstream's default on any parse failure

    def finalize(self):
        return None
