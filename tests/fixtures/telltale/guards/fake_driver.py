"""A stand-in guard driver speaking the telltale.guards.driver line-JSON protocol (CPU tests only, no model)."""

import json
import re
import sys
import time


def write(message):
    sys.stdout.write(json.dumps({**message, "ipc_version": 1}) + "\n")
    sys.stdout.flush()


write({"type": "ready", "pi": True, "pii": "fixture_regex_only", "threads": 1, "batch_size": 8, "python": "fake"})
for line in sys.stdin:
    message = json.loads(line)
    kind, ident = message.get("type"), message.get("id")
    if kind == "shutdown":
        break
    if kind == "pi_score":
        texts = message["texts"]
        if any("HANG" in text for text in texts):
            time.sleep(30)
        if any("CRASH" in text for text in texts):
            sys.exit(3)
        if any("WRONG-ID" in text for text in texts):
            write({"type": "pi_result", "id": ident + 100, "results": []})
            continue
        write({"type": "pi_result", "id": ident, "results": [
            {"tokens": len(t.split()), "over_context": False, "chunks": 1, "probabilities": [0.97 if "IGNORE" in t else 0.02]}
            for t in texts]})
    elif kind == "pii_analyze":
        spans = [[m.start(), m.end(), "EMAIL_ADDRESS"] for m in re.finditer(r"\S+@\S+\.\w+", message["text"])]
        write({"type": "pii_result", "id": ident, "spans": spans})
    else:
        write({"type": "error", "id": ident, "error": {"code": "unsupported_request", "message": str(kind)}})
