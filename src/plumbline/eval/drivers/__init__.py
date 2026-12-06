"""Standalone Plumbline benchmark drivers, run by path in pinned isolated interpreters (``python -s -P <driver>``).

A driver imports only the standard library at module level and the pinned
upstream benchmark code it is pointed at inside functions; it never imports
``plumbline`` (the core package is not installed in an evaluation environment)
and is never imported by the core process except by tests that load its pure
helpers by path. Each driver applies only the reviewed compatibility shims named
in ``evaluation/locks/plumbline.json``, whose ``drivers`` section pins every
driver's SHA-256; an edited driver is refused before it runs.

``bfcl_driver.py`` and ``tau2_driver.py`` speak the line-delimited JSON IPC of
``plumbline.eval.broker.DriverProcess`` (ready, episode, model_request /
model_response, episode_result, shutdown) and never contact a model or network
themselves: every model call is a request to the parent's slot-leased broker.
``vllm_driver.py`` is the separate vLLM serving/probe runtime for the
determinism experiment (request and response files, no broker).
"""

# Interpreter flags for every driver run: no user site-packages (-s) and no script/cwd path prepended (-P, Python 3.11+).
# Not -I: isolated mode implies -E, which would ignore the PYTHONHASHSEED the driver environment pins.
DRIVER_FLAGS = ("-s", "-P")
MIN_PYTHON = (3, 11)
