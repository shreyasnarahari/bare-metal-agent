"""Stand-in of MARBLE's Config (same fields the Engine reads)."""

import yaml


class Config:
    def __init__(self, data):
        self.environment = data.get("environment", {})
        self.agents = data.get("agents", [])
        self.metrics = data.get("metrics", {})
        self.llm = data.get("llm", "")
        self.task = data.get("task", {})
        self.coordination_mode = data.get("coordinate_mode", "centralized")
        self.output = data.get("output", {})

    @staticmethod
    def load(file_path):
        with open(file_path, "r") as handle:
            return Config(yaml.safe_load(handle))
