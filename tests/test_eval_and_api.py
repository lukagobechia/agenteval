from fastapi.testclient import TestClient

from agenteval.agents.graph import build_graph
from agenteval.agents.schemas import Critique, Plan
from agenteval.api import app
from agenteval.eval.judges import tool_call_accuracy
from agenteval.eval.run import load_dataset

from conftest import FakeLLM


def test_tool_call_accuracy():
    assert tool_call_accuracy(["search_docs"], [{"name": "search_docs", "args": {}}]) == 1.0
    assert tool_call_accuracy(["search_docs"], []) == 0.0
    assert tool_call_accuracy(["search_docs"], [{"name": "search_docs"}, {"name": "web_search"}]) == 0.75
    assert tool_call_accuracy([], []) == 1.0


def test_dataset_is_valid():
    items = load_dataset("eval_data/v1.jsonl")
    assert len(items) >= 10
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert {"id", "question", "reference", "expected_tools"} <= item.keys()


def test_api_ask_and_review(fake_tools):
    llm = FakeLLM(
        plans=[Plan(queries=["q"]), Plan(queries=["q"])],
        critiques=[Critique(approved=True), Critique(approved=True)],
        drafts=["Answer [1]", "Draft for review"],
    )
    app.state.graph = build_graph(llm, fake_tools)
    client = TestClient(app)

    r = client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    assert r.json()["status"] == "done"
    assert r.json()["sources"] == ["rag_basics.md"]

    r = client.post("/ask", json={"question": "What is RAG?", "require_approval": True})
    body = r.json()
    assert body["status"] == "pending_review"

    r = client.post(f"/review/{body['thread_id']}", json={"approved": True})
    assert r.json()["answer"] == "Draft for review"

    assert client.post("/review/unknown", json={"approved": True}).status_code == 404
