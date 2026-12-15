"""Keystone part 3 release gate: the sealed declaration, power plan, compatibility, quality/safety, performance,
supply-chain/egress barriers, resumable steps, final-signing barrier, clean-room records, scorecard and reports.

Importing this package runs nothing, approves nothing and writes no report. Only an ``accepted`` verdict on ``live``
evidence for the ``full_release`` scope with verified mirrors can authorize final signing.
"""

from .declaration import RELEASE_EVIDENCE_VERSION, RELEASE_GATE_VERSION

__all__ = ["RELEASE_EVIDENCE_VERSION", "RELEASE_GATE_VERSION"]
