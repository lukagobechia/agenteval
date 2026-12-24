import pytest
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


@pytest.mark.parametrize("path", ["eval_data/v1.jsonl", "eval_data/v2.jsonl"])
def test_dataset_is_valid(path):
    items = load_dataset(path)
    assert len(items) >= 10
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert {"id", "question", "reference", "expected_tools"} <= item.keys()
        assert isinstance(item.get("history_questions", []), list)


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


def test_multi_turn_eval_item_asks_earlier_questions_first(fake_tools):
    from conftest import _Runnable
    from agenteval.eval.judges import Judgement
    from agenteval.eval.run import evaluate_item

    llm = FakeLLM(
        plans=[Plan(standalone_question="What is RRF?", queries=["rrf"]),
               Plan(standalone_question="What k does RRF use?", queries=["rrf k"])],
        critiques=[Critique(approved=True), Critique(approved=True)],
        drafts=["RRF fuses rankings [1].", "k is 60 [1]."],
    )
    seen_questions = []

    class Judge:
        def with_structured_output(self, schema, **kwargs):
            def grade(messages):
                seen_questions.append(messages[-1].content)
                return Judgement(reasoning="ok", score=1.0)
            return _Runnable(grade)

    item = {"id": "m01", "category": "multi-turn", "history_questions": ["What is RRF?"],
            "question": "What k does it use?", "reference": "60", "expected_tools": ["search_docs"]}
    row = evaluate_item(build_graph(llm, fake_tools), Judge(), item)

    assert row["answer"] == "k is 60 [1]."
    assert row["standalone_question"] == "What k does RRF use?"
    assert row["tool_calls"] == [{"name": "search_docs", "args": {"query": "rrf k"}}]
    assert any("Earlier questions" in q for q in seen_questions)
