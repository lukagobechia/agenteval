import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agenteval.agents.nodes import make_nodes
from agenteval.state import AgentState


def build_graph(llm, tools: dict, max_revisions: int = 2, checkpointer=None):
    nodes = make_nodes(llm, tools)
    g = StateGraph(AgentState)
    for name, fn in nodes.items():
        g.add_node(name, fn)

    g.add_edge(START, "guard")
    g.add_conditional_edges(
        "guard",
        lambda s: "blocked" if s.get("blocked") else "planner",
        {"blocked": "save_turn", "planner": "planner"},
    )
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")

    def after_critic(state: AgentState) -> str:
        if not state.get("critique") or state.get("revisions", 0) >= max_revisions:
            return "human_review"
        return "researcher" if state.get("pending_queries") else "writer"

    g.add_conditional_edges(
        "critic",
        after_critic,
        {"human_review": "human_review", "researcher": "researcher", "writer": "writer"},
    )
    g.add_edge("human_review", "save_turn")
    g.add_edge("save_turn", END)

    return g.compile(checkpointer=checkpointer or MemorySaver())


def make_checkpointer(db_path: str = ""):
    if not db_path:
        return MemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))


def create_app_graph(settings=None):
    from agenteval.config import get_settings
    from agenteval.llm import get_chat_model, get_embedding_model
    from agenteval.tools import build_tools
    from agenteval.tools.ingest import ensure_index, get_qdrant_client
    from agenteval.tools.retriever import HybridRetriever

    s = settings or get_settings()
    embeddings = get_embedding_model(s)
    client = get_qdrant_client(s)
    ensure_index(client, embeddings, s)
    retriever = HybridRetriever(client, embeddings, s.collection, top_k=s.top_k)
    tools = build_tools(retriever, tavily_api_key=s.tavily_api_key)
    return build_graph(
        get_chat_model(settings=s),
        tools,
        max_revisions=s.max_revisions,
        checkpointer=make_checkpointer(s.checkpoint_db),
    )
