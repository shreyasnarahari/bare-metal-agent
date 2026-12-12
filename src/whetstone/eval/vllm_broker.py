"""A recorded vLLM broker: Plumbline's ``BrokerRecorder`` and classification, with no llama.cpp slot forwarding.

``VllmBroker`` is ``PlumblineModelBroker`` with its slot runtime replaced by ``VllmAdmission``: a bounded request
semaphore sized to the fitted ``max_num_seqs`` whose leases are keyed by ``(server_id, request_seq)`` and always carry
``slot_id=None``, so ``ToolsmithService.chat(..., id_slot=None)`` is the only call it makes. Recorded replies are
served first (content hash and occurrence) and ``allow_live=False`` refuses any unrecorded request, exactly as for
llama.cpp brokers. Cache-pinned affinity is never claimed for vLLM; its work-conserving execution is its own cohort,
and the recorded metadata names the server and request sequence instead of a slot.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from plumbline.eval.broker import BrokerRecorder, BrokerRequest, PlumblineModelBroker


@dataclass(frozen=True)
class VllmLease:
    server_id: str
    request_seq: int
    slot_id: None = None


class VllmAdmission:
    """At most ``max_num_seqs`` concurrent requests on one vLLM server; no slot ids exist."""

    def __init__(self, server_id: str, max_num_seqs: int) -> None:
        if not server_id or type(max_num_seqs) is not int or max_num_seqs < 1:
            raise ValueError("a server id and a positive fitted max_num_seqs are required")
        self.server_id, self.max_num_seqs = server_id, max_num_seqs
        self._semaphore = threading.BoundedSemaphore(max_num_seqs)
        self._lock = threading.Lock()
        self._seq, self.active, self.peak = 0, 0, 0
        self._local = threading.local()

    @contextmanager
    def leased(self, owner: str, purpose: Any = None, **options: Any) -> Iterator[VllmLease]:
        with self._semaphore:
            with self._lock:
                self._seq += 1
                self.active += 1
                self.peak = max(self.peak, self.active)
                lease = VllmLease(self.server_id, self._seq)
            self._local.lease = lease
            try:
                yield lease
            finally:
                with self._lock:
                    self.active -= 1

    def last(self) -> VllmLease | None:
        return getattr(self._local, "lease", None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"server_id": self.server_id, "max_num_seqs": self.max_num_seqs, "requests": self._seq,
                    "peak_concurrency": self.peak, "affinity": "work_conserving"}


class VllmBroker(PlumblineModelBroker):
    """Plumbline's broker on a ``VllmAdmission`` (module docstring)."""

    def __init__(self, service_factory: Callable[[str], Any], admission: VllmAdmission, *,
                 profiles: Mapping[str, Mapping[str, Any]], recorder: BrokerRecorder | None = None,
                 max_tokens: int = 4096, secrets: tuple[str, ...] = ()) -> None:
        if not isinstance(admission, VllmAdmission):
            raise TypeError("a VllmBroker needs a VllmAdmission, never a llama.cpp slot runtime")
        super().__init__(service_factory, admission, profiles=profiles, recorder=recorder, max_tokens=max_tokens,
                         secrets=secrets)
        self.admission = admission

    def with_recorder(self, recorder: BrokerRecorder) -> VllmBroker:
        clone = VllmBroker(self.service_factory, self.admission, profiles=self.profiles, recorder=recorder,
                           max_tokens=self.max_tokens, secrets=self.secrets)
        clone.counts, clone._lock = self.counts, self._lock
        return clone

    def _live(self, request: BrokerRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        response, meta = super()._live(request)
        lease = self.admission.last()
        if meta.get("slot_id") is not None:
            raise AssertionError("a vLLM request carried a slot id")
        meta.update(engine="vllm", server_id=self.admission.server_id,
                    request_seq=lease.request_seq if lease is not None else None)
        return response, meta


__all__ = ["VllmAdmission", "VllmBroker", "VllmLease"]
