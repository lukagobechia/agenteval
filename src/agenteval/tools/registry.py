from collections.abc import Callable

from langchain_core.tools import StructuredTool

from agenteval.tools.retriever import HybridRetriever
from agenteval.tools.web_search import tavily_search


def build_tools(retriever: HybridRetriever, tavily_api_key: str = "") -> dict[str, StructuredTool]:
    def search_docs(query: str) -> list[dict]:
        """Search the internal knowledge base (course notes on RAG, LLM evaluation and agents).
        Use this first for any question about these topics."""
        return [{"source": h["source"], "text": h["text"]} for h in retriever.search(query)]

    def web_search(query: str) -> list[dict]:
        """Search the public web. Use only for recent events or facts that the
        internal knowledge base is unlikely to contain."""
        return tavily_search(query, api_key=tavily_api_key)

    tools: list[Callable] = [search_docs]
    if tavily_api_key:
        tools.append(web_search)
    return {fn.__name__: StructuredTool.from_function(fn) for fn in tools}