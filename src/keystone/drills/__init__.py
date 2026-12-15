"""Keystone part 3 failure drills D1-D8: declarations, owned-fault runner, scenario adapters and record replay.

Importing this package starts no process, injects no fault and writes nothing. Drills run only through
``keystone.drills.runner.DrillRunner``; destructive live injection needs ``KEYSTONE_DRILL_OPT_IN=owned-fixture-only``.
"""

from .types import DRILL_IDS, DRILL_VERSION, VERDICTS

__all__ = ["DRILL_IDS", "DRILL_VERSION", "VERDICTS"]
