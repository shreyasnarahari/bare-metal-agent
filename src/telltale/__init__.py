"""Telltale: content-free, opt-in tracing for the existing agent stack (part 1: run contract, span model, instrumentation).

Importing this package has no side effects: no tracer, exporter, thread, socket, or environment change is created until a
caller builds one explicitly. Every existing component keeps its legacy behavior unless it is handed a Telltale tracing
object.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
