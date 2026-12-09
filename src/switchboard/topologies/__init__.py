"""The five Switchboard adapters, independent of Waypoint's legacy mode enum."""

from .base import TeamRequest, TeamResult, TopologyAdapter
from .ensemble import Ensemble
from .orchestrator import Centralized
from .pipeline import Pipeline
from .sas import SAS
from .sas_roles import SASRoles

ADAPTERS: dict[str, TopologyAdapter] = {adapter.topology: adapter for adapter in
                                       (SAS(), SASRoles(), Centralized(), Pipeline(), Ensemble())}

__all__ = ["ADAPTERS", "TeamRequest", "TeamResult", "TopologyAdapter"]
