import json
import logging

from fastapi.testclient import TestClient

from agenteval.agents.graph import build_graph
from agenteval.agents.schemas import Critique, Plan
from agenteval.api import app
from agenteval.eval.judges import Judgement
from agenteval.observability import run_config
from agenteval.ops.logs import logger
from agenteval.ops.online_eval import run_online_eval

from conftest import FakeLLM, _Runnable


def answering_graph(fake_tools, n: int = 1):
    llm = FakeLLM(plans=[Plan(queries=["q"])] * n, critiques=[Critique(approved=True)] * n,
                  drafts=[f"Answer {i} [1]." for i in range(n)])
    return build_graph(llm, fake_tools)


def configure(**overrides):
    for key, value in overrides.items():
        setattr(app.state.settings, key, value)


class FixedJudge:
    def __init__(self, score: float):
        self.score = score

    def with_structured_output(self, schema, **kwargs):
        return _Runnable(lambda _msgs: Judgement(reasoning="test", score=self.score))


def test_health_is_open_and_reports_version(fake_tools):
    configure(api_keys="secret-key")
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "test"}
    assert r.headers["X-App-Version"] == "test" and r.headers["X-Request-Id"]


def test_api_key_required_when_configured(fake_tools):
    configure(api_keys="key-a, key-b")
    app.state.graph = answering_graph(fake_tools)
    client = TestClient(app)
    assert client.post("/ask", json={"question": "Q?"}).status_code == 401
    assert client.post("/ask", json={"question": "Q?"}, headers={"X-API-Key": "wrong"}).status_code == 401
    r = client.post("/ask", json={"question": "Q?"}, headers={"X-API-Key": "key-b"})
    assert r.status_code == 200 and r.json()["app_version"] == "test"
    assert client.post("/ask/stream", json={"question": "Q?"}).status_code == 401


def test_rate_limit_returns_429_with_retry_after(fake_tools):
    configure(rate_limit_per_minute=2)
    app.state.graph = answering_graph(fake_tools, n=2)
    client = TestClient(app)
    assert client.post("/ask", json={"question": "Q1?"}).status_code == 200
    assert client.post("/ask", json={"question": "Q2?"}).status_code == 200
    r = client.post("/ask", json={"question": "Q3?"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_admin_endpoints_need_admin_key(fake_tools):
    client = TestClient(app)
    assert client.get("/admin/metrics").status_code == 403
    configure(admin_api_key="admin-secret")
    assert client.get("/admin/metrics", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/admin/metrics", headers={"X-API-Key": "admin-secret"}).status_code == 200


def test_traces_are_tagged_with_version_and_model():
    config, _ = run_config("t-1", app.state.settings)
    assert config["metadata"]["app_version"] == "test"
    assert "version:test" in config["tags"]


def test_answers_are_recorded_and_accept_feedback(fake_tools):
    app.state.graph = answering_graph(fake_tools)
    client = TestClient(app)
    answer = client.post("/ask", json={"question": "What is RRF?"}).json()
    assert isinstance(answer["interaction_id"], int)

    ok = client.post("/feedback", json={"interaction_id": answer["interaction_id"], "score": 1, "comment": "great"})
    assert ok.json() == {"status": "recorded"}
    assert client.post("/feedback", json={"interaction_id": 9999, "score": 1}).status_code == 404
    assert client.post("/feedback", json={"interaction_id": answer["interaction_id"], "score": 5}).status_code == 422

    configure(admin_api_key="admin")
    m = client.get("/admin/metrics", headers={"X-API-Key": "admin"}).json()
    assert m["requests"] == 1 and m["feedback"] == {"count": 1, "positive_rate": 1.0}
    assert m["by_version"][0]["app_version"] == "test"


def test_streamed_answers_are_recorded_too(fake_tools):
    app.state.graph = answering_graph(fake_tools)
    body = TestClient(app).post("/ask/stream", json={"question": "What is RRF?"}).text
    done = json.loads(body.strip().split("\n\n")[-1].split("data: ", 1)[1])
    assert isinstance(done["interaction_id"], int)
    assert app.state.ops.metrics()["requests"] == 1


def test_pending_review_is_recorded_only_when_finished(fake_tools):
    app.state.graph = answering_graph(fake_tools)
    client = TestClient(app)
    pending = client.post("/ask", json={"question": "Q?", "require_approval": True}).json()
    assert app.state.ops.metrics()["requests"] == 0
    done = client.post(f"/review/{pending['thread_id']}", json={"approved": True}).json()
    assert isinstance(done["interaction_id"], int)
    assert app.state.ops.metrics()["requests"] == 1


def test_structured_request_logs(fake_tools):
    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            lines.append(json.loads(record.getMessage()))

    handler = Collect()
    logger.addHandler(handler)
    try:
        app.state.graph = answering_graph(fake_tools)
        TestClient(app).post("/ask", json={"question": "Q?"})
    finally:
        logger.removeHandler(handler)

    events = {line["event"]: line for line in lines}
    assert events["request"]["path"] == "/ask" and events["request"]["status"] == 200
    assert events["interaction"]["app_version"] == "test"
    assert "cost_usd" in events["interaction"]


def test_online_eval_scores_real_traffic_and_alerts_on_low_quality(fake_tools, monkeypatch):
    app.state.graph = answering_graph(fake_tools, n=3)
    client = TestClient(app)
    for q in ["A?", "B?", "C?"]:
        client.post("/ask", json={"question": q})

    sent = []
    monkeypatch.setattr("agenteval.ops.online_eval.httpx.post", lambda url, json, timeout: sent.append(json))
    result = run_online_eval(app.state.ops, FixedJudge(0.4), sample=10, threshold=0.7,
                             alert_webhook_url="https://hooks.example/x")
    assert result["scored"] == 3 and result["passed"] is False
    assert sent and "quality alert" in sent[0]["text"]

    assert run_online_eval(app.state.ops, FixedJudge(0.4), sample=10)["scored"] == 0


def test_online_eval_endpoint_runs_in_background(fake_tools):
    configure(admin_api_key="admin")
    app.state.judge_llm = FixedJudge(0.9)
    app.state.graph = answering_graph(fake_tools)
    client = TestClient(app)
    client.post("/ask", json={"question": "What is RRF?"})

    r = client.post("/admin/online-eval?sample=5", headers={"X-API-Key": "admin"})
    assert r.status_code == 202
    m = client.get("/admin/metrics", headers={"X-API-Key": "admin"}).json()
    assert m["online_eval"] == {"scored": 1, "faithfulness": 0.9, "relevance": 0.9}
