"""Telltale part 3: the local Guard Gateway (prompt injection, tri-class safety, PII redaction) as advisory signals.

Guards are probabilistic and never the security boundary: Bulkhead's policy, sandbox, approvals, egress and taint stay
the enforcement (``bulkhead.guardrails``). Importing this package has no side effects and loads no model; the model
hosts (``prompt_injection``, ``pii``) import Torch, Transformers or Presidio only when a model is actually built, inside
the separate guard environment.
"""

__all__: list[str] = []
