"""Default-off adapters that existing components accept as an optional ``tracing`` argument.

Existing packages never import Telltale: each adapter here satisfies the small duck-typed interface its component
calls when (and only when) a tracing object is passed. Without one, every component's legacy path runs unchanged.
"""
