"""TextCraft environment driver: one pinned environment, one seed, JSON lines over stdin/stdout.

Usage (isolated interpreter only, ``PYTHONHASHSEED=0``)::

    python -s -P textcraft_env.py SOURCE_DIR MINECRAFT_DIR SEED

``SOURCE_DIR`` holds the lowercase ``textcraft`` package (the pinned
``TextCraft/*.py`` files copied unchanged); ``MINECRAFT_DIR`` holds
``recipes/``. The driver writes one line after ``reset(seed)``::

    {"event": "reset", "observation": ..., "goal": ..., "inventory": {...}}

and then answers each request line:

* ``{"op": "step", "action": "..."}`` -> ``{"event": "step", "observation", "reward", "terminated", "truncated",
  "inventory"}`` (upstream ``step``; the environment alone decides reward and termination)
* ``{"op": "inventory"}`` -> ``{"event": "inventory", "inventory": {...}}``: a read of the environment's state for
  scoring, not an agent action
* ``{"op": "close"}`` -> exit

Reviewed shim: ``textcraft.crafting_tree`` sees a sorted directory listing
(upstream's raw ``os.listdir`` order changes which goal a seed selects). One
process serves one seed, so upstream's global ``random`` state cannot leak
between episodes.
"""

from __future__ import annotations

import json
import os
import sys
import types

DRIVER_VERSION = 1


def _emit(value) -> None:
    sys.stdout.write(json.dumps(value, sort_keys=True) + "\n")
    sys.stdout.flush()


def main(argv) -> int:
    source_dir, minecraft_dir, seed = argv[1], argv[2], int(argv[3])
    sys.path.insert(0, source_dir)
    import textcraft.crafting_tree as crafting_tree

    crafting_tree.os = types.SimpleNamespace(listdir=lambda path: sorted(os.listdir(path)), path=os.path)
    from textcraft.env import TextCraft

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        env = TextCraft(minecraft_dir=minecraft_dir)
        observation, _ = env.reset(seed=seed)
    _emit({"event": "reset", "observation": observation, "goal": env.goal, "inventory": dict(env.inventory),
           "driver_version": DRIVER_VERSION})
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("op") == "step":
            with contextlib.redirect_stdout(io.StringIO()):
                observation, reward, terminated, truncated, _ = env.step(str(request["action"]))
            _emit({"event": "step", "observation": observation, "reward": reward, "terminated": bool(terminated),
                   "truncated": bool(truncated), "inventory": dict(env.inventory)})
        elif request.get("op") == "inventory":
            _emit({"event": "inventory", "inventory": dict(env.inventory)})
        elif request.get("op") == "close":
            return 0
        else:
            _emit({"event": "error", "error": "unknown_op"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
