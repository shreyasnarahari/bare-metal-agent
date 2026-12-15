from __future__ import annotations

from typing import Any, Mapping

from steadyhand.client import SteadyhandClient, worker_service
from toolsmith.backends import LlamaCppClient


class SteadyhandServiceFactory:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        renderer: Any,
        profile: Any,
        model_identity: Mapping[str, Any],
        max_tokens: int,
        slot_context: int,
    ) -> None:
        if not 1 <= max_tokens <= 1_000_000 or not 1 <= slot_context <= 1_000_000:
            raise ValueError("invalid live client token or context bound")
        self.llama = LlamaCppClient(base_url, api_key, timeout=600.0)
        self.renderer = renderer
        self.profile = profile
        self.max_tokens = max_tokens
        self.slot_context = slot_context
        self.identity = {
            "client": "steadyhand.client.SteadyhandClient",
            **dict(model_identity),
            "max_tokens": max_tokens,
            "evidence": "live_unscored",
        }

    def __call__(self, task: Any, stage: str, key: Any) -> SteadyhandClient:
        client = SteadyhandClient(
            worker_service(self.llama, self.renderer, self.profile),
            max_tokens=self.max_tokens,
            seed=key.seed,
            slot_context=self.slot_context,
        )
        client.pass_slot = True
        return client


__all__ = ["SteadyhandServiceFactory"]
