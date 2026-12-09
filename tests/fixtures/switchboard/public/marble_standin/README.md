# MARBLE CPU stand-in

Author-written stand-ins for Switchboard's MARBLE driver tests: plumbing evidence only, never a MARBLE result.

The `marble` package mirrors only the interfaces the driver relies on in the pinned upstream commit
`8892e9cfb69282db568e6b018f2b1cd8eec31ba6`: `marble/main.py --config_path`, `Config.load`, `Engine.start` dispatching
`star`/`chain`/`tree`/`graph`, `model_prompting` calling the module attribute `litellm.completion` behind a retry
decorator that catches every `Exception`, the evaluator's relative paths and parse-failure defaults, and the Engine's
star/tree-only coding evaluation. `litellm` provides `ModelResponse` and a `completion` that refuses to run. The rows
under `multiagentbench/` and `marble/environments/` are tiny synthetic cases, not upstream data.
