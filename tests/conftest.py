import hashlib
import math
import os
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from agenteval.agents.schemas import Critique, Plan

os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""


class _Runnable:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, messages, config=None, **kwargs):
        return self.fn(messages)


class FakeLLM:
    def __init__(self, plans=(), critiques=(), drafts=()):
        self.queues = {Plan: list(plans), Critique: list(critiques)}
        self.drafts = list(drafts)

    def with_structured_output(self, schema, **kwargs):
        return _Runnable(lambda _msgs: self.queues[schema].pop(0))

    def bind_tools(self, tools):
        def call(messages):
            query = messages[-1].content.removeprefix("Search query: ")
            return AIMessage(content="", tool_calls=[{"name": "search_docs", "args": {"query": query}, "id": "t1"}])

        return _Runnable(call)

    def invoke(self, messages, config=None, **kwargs):
        return AIMessage(content=self.drafts.pop(0))


class FakeEmbeddings:
    dim = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def fake_tools():
    def search_docs(query: str) -> list[dict]:
        """Fake knowledge-base search."""
        return [{"source": "rag_basics.md", "text": f"Evidence about {query}."}]

    return {"search_docs": StructuredTool.from_function(search_docs)}


@pytest.fixture(autouse=True)
def isolated_app():
    from agenteval.api import app
    from agenteval.config import Settings
    from agenteval.ops.security import RateLimiter
    from agenteval.ops.store import OpsStore

    app.state.settings = Settings(_env_file=None, api_keys="", admin_api_key="", ops_db=":memory:",
                                  app_version="test", langfuse_public_key="", langfuse_secret_key="")
    app.state.ops = OpsStore(":memory:")
    app.state.rate_limiter = RateLimiter()
    app.state.judge_llm = None
    yield app
    app.state.settings = None
    app.state.ops = None
