"""Fixed plan, execute, and review stages over the verified mailbox."""

from .orchestrator import Centralized


class Pipeline(Centralized):
    topology = "pipeline"
    fixed_pipeline = True
