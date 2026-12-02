"""Standalone benchmark drivers, run by path in the isolated evaluation interpreter (``python -s -P <driver>``).

A driver imports only the standard library and the pinned upstream benchmark code
it is pointed at; it never imports ``waypoint`` (the core package is not installed
in the evaluation environment) and is never imported by the core process. Each
driver applies only the reviewed compatibility shims named in
``evaluation/locks/waypoint.json``, and its own file hash is recorded in every
benchmark manifest.
"""

# Interpreter flags for every driver run: no user site-packages (-s) and no script/cwd path prepended (-P, Python 3.11+).
# Not -I: isolated mode implies -E, which ignores PYTHONHASHSEED, and the TextCraft observation depends on string-set
# order. Each driver's environment is built from scratch, so no other PYTHON* variable reaches it.
DRIVER_FLAGS = ("-s", "-P")
MIN_PYTHON = (3, 11)
