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
        lambda s: "end" if s.get("blocked") else "planner",
        {"end": END, "planner": "planner"}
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
        {"human_review": "human_review", "researcher": "researcher", "writer": "writer"}
    )
    g.add_edge("human_review", END)

    return g.compile(checkpointer=checkpointer or MemorySaver())

def create_app_graph(settings=None):

    from agenteval.config import get_settings
    from agenteval.llm import  get_chat_model, get_embedding_model
    from agenteval.tools import build_tools
    from agenteval.tools.ingest import ensure_index, get_qdrant_client
    from agenteval.tools.retriever import HybridRetriever

    s = settings or get_settings()
    embeddings = get_embedding_model()
    client = get_qdrant_client()
    ensure_index(client, embeddings, s)
    retriever = HybridRetriever(client, embeddings, s.collection, top_k=s.top_k)
    tools = build_tools(retriever, tavily_api_key=s.tavily_api_key)
    return build_graph(get_chat_model(settings=s), tools, max_revisions=s.max_revisions)