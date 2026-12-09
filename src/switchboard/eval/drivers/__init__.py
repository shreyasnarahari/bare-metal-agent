"""Standalone Switchboard public-benchmark drivers, run by path in a pinned isolated interpreter (``python -s -P``).

A driver imports only the standard library at module level and the pinned
upstream benchmark code it is pointed at inside functions. It never imports
``switchboard`` (the core package is not installed in an evaluation
environment) and is never imported by the core process, except by tests that
load its pure helpers by path. ``evaluation/locks/switchboard.json`` pins every
driver's SHA-256 under ``drivers``; an edited driver is refused before it runs.

``marble_driver.py`` runs MARBLE's own launcher (``marble/main.py
--config_path <file>``) inside its process, with LiteLLM's completion route
replaced by a request to the parent's slot-leased recording broker over the
line-delimited JSON IPC of ``plumbline.eval.broker.DriverProcess``. It never
contacts a model itself, and it runs only inside a proven Bulkhead sandbox with
a private writable workspace (``switchboard.eval.public_broker``).
"""

# No user site-packages (-s) and no script/cwd path prepended (-P, Python 3.11+). Not -I: isolated mode implies -E,
# which would ignore the PYTHONHASHSEED and PYTHONPATH the driver environment pins.
DRIVER_FLAGS = ("-s", "-P")
# MARBLE declares Python >=3.9,<3.12; -P needs 3.11, so the locked interpreter is 3.11.
MIN_PYTHON = (3, 11)
MAX_PYTHON_EXCLUSIVE = (3, 12)
DRIVER_VERSION = 1
