import json
import logging
import sys
import time

logger = logging.getLogger("agenteval.requests")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(event: str, **fields) -> None:
    logger.info(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}, default=str))
