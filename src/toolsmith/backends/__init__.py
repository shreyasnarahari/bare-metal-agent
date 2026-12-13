"""llama.cpp backend: an HTTP client for ``/completion`` and a managed ``llama-server`` process."""

from .llama_cpp import (
    CompletionTruncatedError,
    LlamaCppClient,
    LlamaCppConnectionError,
    LlamaCppError,
    LlamaCppResponseError,
    LlamaCppTimeoutError,
    trace_headers,
)
from .llama_cpp_server import LlamaCppServer, LlamaCppServerError

__all__ = [
    "CompletionTruncatedError",
    "LlamaCppClient",
    "LlamaCppConnectionError",
    "LlamaCppError",
    "LlamaCppResponseError",
    "LlamaCppServer",
    "LlamaCppServerError",
    "LlamaCppTimeoutError",
    "trace_headers",
]
