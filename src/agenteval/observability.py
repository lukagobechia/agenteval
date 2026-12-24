import os

from langchain_core.callbacks import BaseCallbackHandler

from agenteval.config import Settings, get_settings


class UsageTracker(BaseCallbackHandler):
    def __init__(self, settings: Settings | None = None):
        s = settings or get_settings()
        self.price_in = s.price_input_per_m
        self.price_out = s.price_output_per_m
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.llm_calls += 1
        for generations in response.generations:
            for gen in generations:
                usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * self.price_in + self.output_tokens * self.price_out) / 1_000_000

    def summary(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


def get_langfuse_handler(settings: Settings | None = None):
    s = settings or get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", s.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", s.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", s.langfuse_host)
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler

            return CallbackHandler(
                public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key, host=s.langfuse_host
            )
        except ImportError:
            return None


def run_config(thread_id: str, settings: Settings | None = None) -> tuple[dict, UsageTracker]:
    s = settings or get_settings()
    tracker = UsageTracker(s)
    callbacks = [tracker]
    handler = get_langfuse_handler(s)
    if handler is not None:
        callbacks.append(handler)
    version = getattr(s, "app_version", "dev")
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": callbacks,
        "metadata": {"app_version": version, "chat_model": s.chat_model, "thread_id": thread_id},
        "tags": [f"version:{version}", f"model:{s.chat_model}"],
    }, tracker
