import json
import os
import uuid
from pathlib import Path

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if (PROJECT_ROOT / "pyproject.toml").exists():
    os.chdir(PROJECT_ROOT)

server = MCPServer(
    "agenteval",
    instructions=(
        "A research assistant that answers questions about RAG, LLM evaluation and AI agents "
        "from a curated knowledge base, with numbered citations. Use ask_research_assistant for "
        "answers; pass the returned conversation_id to ask follow-up questions. Use "
        "search_knowledge_base to see the raw source passages."
    ),
)


class _Components:
    graph = None
    retriever = None


def get_graph():
    if _Components.graph is None:
        from agenteval.agents import create_app_graph

        _Components.graph = create_app_graph()
    return _Components.graph


def get_retriever():
    if _Components.retriever is None:
        from agenteval.config import get_settings
        from agenteval.llm import get_embedding_model
        from agenteval.tools.ingest import ensure_index, get_qdrant_client
        from agenteval.tools.retriever import HybridRetriever

        s = get_settings()
        embeddings = get_embedding_model(s)
        client = get_qdrant_client(s)
        ensure_index(client, embeddings, s)
        _Components.retriever = HybridRetriever(client, embeddings, s.collection, top_k=s.top_k)
    return _Components.retriever


def _ask(question: str, conversation_id: str | None) -> dict:
    from agenteval.observability import run_config

    thread_id = conversation_id or f"mcp-{uuid.uuid4().hex}"
    config, tracker = run_config(thread_id)
    state = get_graph().invoke({"question": question, "require_human": False}, config)
    return {
        "answer": state.get("final_answer", ""),
        "conversation_id": thread_id,
        "understood_as": state.get("standalone_question", ""),
        "sources": sorted({e["source"] for e in state.get("evidence", [])}),
        "evidence": [
            {"id": e["id"], "source": e["source"], "excerpt": e["content"][:300]}
            for e in state.get("evidence", [])
        ],
        "blocked": bool(state.get("blocked")),
        "revisions": state.get("revisions", 0),
        "usage": tracker.summary(),
    }


@server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
async def ask_research_assistant(question: str, conversation_id: str | None = None) -> dict:
    """Answer a question about RAG, LLM evaluation or AI agents using the AgentEval
    multi-agent pipeline (planner, researcher, writer, critic). The answer cites its
    evidence as [n]. To ask a follow-up, pass the conversation_id from the previous answer."""
    return await anyio.to_thread.run_sync(_ask, question, conversation_id)


@server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
async def search_knowledge_base(query: str, k: int = 5) -> list[dict]:
    """Hybrid (vector + BM25) search over the AgentEval knowledge base. Returns the raw
    passages with their source file and fused score. No LLM is involved."""
    k = max(1, min(k, 20))
    hits = await anyio.to_thread.run_sync(lambda: get_retriever().search(query, k))
    return [{"source": h["source"], "score": h["score"], "text": h["text"]} for h in hits]


@server.resource("agenteval://eval/latest", mime_type="application/json")
def latest_eval() -> str:
    """Summary of the most recent evaluation run (python -m agenteval.eval.run)."""
    path = Path("reports/eval_results.json")
    if not path.exists():
        return json.dumps({"message": "No evaluation has been run yet."})
    report = json.loads(path.read_text(encoding="utf-8"))
    return json.dumps({"dataset": report.get("dataset"), "summary": report.get("summary")}, indent=2)


if __name__ == "__main__":
    server.run()
