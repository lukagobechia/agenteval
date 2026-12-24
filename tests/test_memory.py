from fastapi.testclient import TestClient

from agenteval.agents.graph import build_graph, make_checkpointer
from agenteval.agents.schemas import Critique, Plan
from agenteval.api import app

from conftest import FakeLLM


class RecordingLLM(FakeLLM):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.planner_inputs: list[str] = []

    def with_structured_output(self, schema, **kwargs):
        runnable = super().with_structured_output(schema, **kwargs)
        if schema is Plan:
            original = runnable.fn

            def record(messages):
                self.planner_inputs.append(messages[-1].content)
                return original(messages)

            runnable.fn = record
        return runnable


def two_turn_llm():
    return RecordingLLM(
        plans=[
            Plan(standalone_question="What is RRF?", queries=["what is rrf"]),
            Plan(standalone_question="What value of k is used in RRF?", queries=["rrf k value"]),
        ],
        critiques=[Critique(approved=True), Critique(approved=True)],
        drafts=["RRF fuses rankings [1].", "k is usually 60 [1]."],
    )


def test_follow_up_sees_history_and_starts_with_fresh_evidence(fake_tools):
    llm = two_turn_llm()
    graph = build_graph(llm, fake_tools)
    config = {"configurable": {"thread_id": "conv-1"}}

    graph.invoke({"question": "What is RRF?"}, config)
    state = graph.invoke({"question": "What value of k is used in it?"}, config)

    assert "Conversation so far" in llm.planner_inputs[1]
    assert "RRF fuses rankings" in llm.planner_inputs[1]
    assert state["standalone_question"] == "What value of k is used in RRF?"

    assert [c["args"]["query"] for c in state["tool_calls"]] == ["rrf k value"]
    assert [e["id"] for e in state["evidence"]] == [1]
    assert state["revisions"] == 1

    assert [t["role"] for t in state["history"]] == ["user", "assistant", "user", "assistant"]
    assert state["history"][-1]["content"] == "k is usually 60 [1]."


def test_separate_threads_do_not_share_memory(fake_tools):
    llm = two_turn_llm()
    graph = build_graph(llm, fake_tools)
    graph.invoke({"question": "What is RRF?"}, {"configurable": {"thread_id": "a"}})
    graph.invoke({"question": "What value of k?"}, {"configurable": {"thread_id": "b"}})
    assert "Conversation so far" not in llm.planner_inputs[1]


def test_sqlite_memory_survives_a_restart(fake_tools, tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")
    config = {"configurable": {"thread_id": "persist"}}

    first = build_graph(two_turn_llm(), fake_tools, checkpointer=make_checkpointer(db))
    first.invoke({"question": "What is RRF?"}, config)

    restarted = build_graph(two_turn_llm(), fake_tools, checkpointer=make_checkpointer(db))
    history = restarted.get_state(config).values["history"]
    assert history[0] == {"role": "user", "content": "What is RRF?"}


def test_api_follow_up_and_history_endpoint(fake_tools):
    app.state.graph = build_graph(two_turn_llm(), fake_tools)
    client = TestClient(app)

    first = client.post("/ask", json={"question": "What is RRF?"}).json()
    second = client.post("/ask", json={"question": "What value of k is used in it?", "thread_id": first["thread_id"]}).json()
    assert second["thread_id"] == first["thread_id"]
    assert second["standalone_question"] == "What value of k is used in RRF?"

    history = client.get(f"/threads/{first['thread_id']}/history").json()["history"]
    assert len(history) == 4
    assert client.get("/threads/does-not-exist/history").status_code == 404


def test_api_refuses_new_question_while_review_is_pending(fake_tools):
    llm = FakeLLM(plans=[Plan(queries=["q"])], critiques=[Critique(approved=True)], drafts=["Draft"])
    app.state.graph = build_graph(llm, fake_tools)
    client = TestClient(app)

    pending = client.post("/ask", json={"question": "Q?", "require_approval": True}).json()
    assert pending["status"] == "pending_review"
    r = client.post("/ask", json={"question": "Another?", "thread_id": pending["thread_id"]})
    assert r.status_code == 409
