import json

import anyio
from mcp import Client

from agenteval import mcp_server
from agenteval.agents.graph import build_graph
from agenteval.agents.schemas import Critique, Plan

from conftest import FakeLLM


class FakeRetriever:
    def search(self, query, k):
        return [{"source": "rag_basics.md", "score": 0.03, "text": f"Passage about {query}."}] * k


def setup_fakes(fake_tools):
    llm = FakeLLM(
        plans=[Plan(standalone_question="What is RRF?", queries=["rrf"]),
               Plan(standalone_question="What k does RRF use?", queries=["rrf k"])],
        critiques=[Critique(approved=True), Critique(approved=True)],
        drafts=["RRF fuses rankings [1].", "k is usually 60 [1]."],
    )
    mcp_server._Components.graph = build_graph(llm, fake_tools)
    mcp_server._Components.retriever = FakeRetriever()


def call(client_fn):
    async def main():
        async with Client(mcp_server.server) as client:
            return await client_fn(client)

    return anyio.run(main)


def payload(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def test_lists_tools_and_resource(fake_tools):
    setup_fakes(fake_tools)

    async def run(client):
        tools = await client.list_tools()
        resources = await client.list_resources()
        return tools, resources

    tools, resources = call(run)
    names = {t.name for t in tools.tools}
    assert names == {"ask_research_assistant", "search_knowledge_base"}
    ask = next(t for t in tools.tools if t.name == "ask_research_assistant")
    assert ask.input_schema["required"] == ["question"]
    assert "agenteval://eval/latest" in {str(r.uri) for r in resources.resources}


def test_ask_and_follow_up_over_mcp(fake_tools):
    setup_fakes(fake_tools)

    async def run(client):
        first = payload(await client.call_tool("ask_research_assistant", {"question": "What is RRF?"}))
        second = payload(await client.call_tool(
            "ask_research_assistant",
            {"question": "What k does it use?", "conversation_id": first["conversation_id"]},
        ))
        return first, second

    first, second = call(run)
    assert first["answer"] == "RRF fuses rankings [1]."
    assert first["sources"] == ["rag_basics.md"]
    assert second["conversation_id"] == first["conversation_id"]
    assert second["understood_as"] == "What k does RRF use?"
    assert second["answer"] == "k is usually 60 [1]."


def test_search_knowledge_base_clamps_k(fake_tools):
    setup_fakes(fake_tools)

    async def run(client):
        return await client.call_tool("search_knowledge_base", {"query": "bm25", "k": 99})

    result = call(run)
    hits = result.structured_content["result"]
    assert len(hits) == 20
    assert hits[0]["source"] == "rag_basics.md"


def test_latest_eval_resource(fake_tools):
    setup_fakes(fake_tools)

    async def run(client):
        return await client.read_resource("agenteval://eval/latest")

    data = json.loads(call(run).contents[0].text)
    assert "summary" in data or "message" in data
