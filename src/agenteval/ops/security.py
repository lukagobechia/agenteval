import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request

from agenteval.config import Settings, get_settings


def app_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _matches(candidate: str, allowed: list[str]) -> bool:
    return any(secrets.compare_digest(candidate.encode(), key.encode()) for key in allowed)


def require_api_key(request: Request, settings: Settings = Depends(app_settings)) -> str:
    allowed = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
    if not allowed:
        return f"ip:{request.client.host if request.client else 'unknown'}"
    key = request.headers.get("x-api-key", "")
    if not key or not _matches(key, allowed):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")
    return key


def require_admin(request: Request, settings: Settings = Depends(app_settings)) -> None:
    if not settings.admin_api_key:
        raise HTTPException(403, "Admin endpoints are disabled (ADMIN_API_KEY is not set).")
    if not _matches(request.headers.get("x-api-key", ""), [settings.admin_api_key]):
        raise HTTPException(401, "Invalid admin key.")


class RateLimiter:
    def __init__(self, window_seconds: float = 60.0):
        self.window = window_seconds
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, client: str, limit: int) -> None:
        now = time.monotonic()
        with self.lock:
            hits = self.hits[client]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= limit:
                retry = int(self.window - (now - hits[0])) + 1
                raise HTTPException(429, "Rate limit exceeded.", headers={"Retry-After": str(retry)})
            hits.append(now)


def rate_limited(
    request: Request,
    client: str = Depends(require_api_key),
    settings: Settings = Depends(app_settings),
) -> str:
    limiter: RateLimiter = request.app.state.rate_limiter
    limiter.check(client, settings.rate_limit_per_minute)
    return client
