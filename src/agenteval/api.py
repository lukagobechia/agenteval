import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

from agenteval.observability import run_config
from agenteval.ops.logs import log_event
from agenteval.ops.security import RateLimiter, rate_limited, require_admin
from agenteval.ops.store import OpsStore
from agenteval.streaming import router as stream_router


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    require_approval: bool = False
    thread_id: str | None = Field(default=None, description="Send the thread_id from an earlier answer to ask a follow-up")


class ReviewRequest(BaseModel):
    approved: bool
    edited_answer: str | None = None


class FeedbackRequest(BaseModel):
    interaction_id: int
    score: Literal[-1, 1] = Field(description="1 = thumbs up, -1 = thumbs down")
    comment: str = Field(default="", max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app_settings_for(app)
    if getattr(app.state, "graph", None) is None:
        from agenteval.agents import create_app_graph

        app.state.graph = create_app_graph(settings)
    ops_store(app)
    log_event("startup", app_version=settings.app_version, model=settings.chat_model)
    yield


app = FastAPI(title="AgentEval", version="0.1.0", lifespan=lifespan)
app.include_router(stream_router)
app.state.rate_limiter = RateLimiter()


def app_settings_for(app: FastAPI):
    from agenteval.config import get_settings

    return getattr(app.state, "settings", None) or get_settings()


def ops_store(app: FastAPI) -> OpsStore:
    if getattr(app.state, "ops", None) is None:
        app.state.ops = OpsStore(app_settings_for(app).ops_db)
    return app.state.ops


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    version = app_settings_for(request.app).app_version
    response.headers["X-App-Version"] = version
    response.headers["X-Request-Id"] = request_id
    log_event("request", request_id=request_id, method=request.method, path=request.url.path,
              status=response.status_code, duration_ms=round((time.perf_counter() - start) * 1000, 1),
              app_version=version)
    return response


def start_turn(graph, thread_id: str | None) -> str:
    if thread_id is None:
        return uuid.uuid4().hex
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if snapshot.next:
        raise HTTPException(409, "This conversation has an answer waiting for review. Call /review first.")
    return thread_id


def record_interaction(app: FastAPI, state: dict, thread_id: str, latency_s: float, usage: dict) -> int:
    s = app_settings_for(app)
    interaction_id = ops_store(app).log_interaction(
        thread_id=thread_id, app_version=s.app_version, model=s.chat_model,
        state=state, latency_s=latency_s, usage=usage,
    )
    log_event("interaction", interaction_id=interaction_id, thread_id=thread_id, app_version=s.app_version,
              blocked=bool(state.get("blocked")), revisions=state.get("revisions", 0),
              latency_s=round(latency_s, 2), **usage)
    return interaction_id


def _response(state: dict, thread_id: str, usage: dict, interaction_id: int | None, version: str) -> dict:
    interrupts = state.get("__interrupt__")
    if interrupts:
        return {"status": "pending_review", "thread_id": thread_id, "draft": interrupts[0].value["draft"],
                "app_version": version}
    return {
        "status": "blocked" if state.get("blocked") else "done",
        "thread_id": thread_id,
        "interaction_id": interaction_id,
        "answer": state.get("final_answer", ""),
        "standalone_question": state.get("standalone_question", ""),
        "sources": sorted({e["source"] for e in state.get("evidence", [])}),
        "tool_calls": state.get("tool_calls", []),
        "revisions": state.get("revisions", 0),
        "usage": usage,
        "app_version": version,
    }


def _run(request: Request, graph_input, thread_id: str) -> dict:
    config, tracker = run_config(thread_id, app_settings_for(request.app))
    start = time.perf_counter()
    state = request.app.state.graph.invoke(graph_input, config)
    latency = time.perf_counter() - start
    usage = tracker.summary()
    interaction_id = None
    if not state.get("__interrupt__"):
        interaction_id = record_interaction(request.app, state, thread_id, latency, usage)
    return _response(state, thread_id, usage, interaction_id, app_settings_for(request.app).app_version)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "version": app_settings_for(request.app).app_version}


@app.post("/ask")
def ask(body: AskRequest, request: Request, _client: str = Depends(rate_limited)) -> dict:
    thread_id = start_turn(request.app.state.graph, body.thread_id)
    return _run(request, {"question": body.question, "require_human": body.require_approval}, thread_id)


@app.post("/review/{thread_id}")
def review(thread_id: str, body: ReviewRequest, request: Request, _client: str = Depends(rate_limited)) -> dict:
    if not request.app.state.graph.get_state({"configurable": {"thread_id": thread_id}}).next:
        raise HTTPException(404, "No answer is waiting for review on this thread.")
    return _run(request, Command(resume=body.model_dump()), thread_id)


@app.get("/threads/{thread_id}/history")
def history(thread_id: str, request: Request, _client: str = Depends(rate_limited)) -> dict:
    state = request.app.state.graph.get_state({"configurable": {"thread_id": thread_id}}).values
    if not state:
        raise HTTPException(404, "Unknown thread.")
    return {"thread_id": thread_id, "history": state.get("history", [])}


@app.post("/feedback")
def feedback(body: FeedbackRequest, request: Request, _client: str = Depends(rate_limited)) -> dict:
    if not ops_store(request.app).add_feedback(body.interaction_id, body.score, body.comment):
        raise HTTPException(404, "Unknown interaction_id.")
    log_event("feedback", interaction_id=body.interaction_id, score=body.score)
    return {"status": "recorded"}


@app.get("/admin/metrics", dependencies=[Depends(require_admin)])
def metrics(request: Request, hours: float = 24) -> dict:
    return ops_store(request.app).metrics(hours)


@app.post("/admin/online-eval", status_code=202, dependencies=[Depends(require_admin)])
def online_eval(request: Request, background: BackgroundTasks, sample: int = 20) -> dict:
    from agenteval.ops.online_eval import run_online_eval

    s = app_settings_for(request.app)
    judge = getattr(request.app.state, "judge_llm", None)
    if judge is None:
        from agenteval.llm import get_judge_model

        judge = get_judge_model(s)
    background.add_task(run_online_eval, ops_store(request.app), judge, max(1, min(sample, 200)),
                        s.online_eval_threshold, s.alert_webhook_url)
    return {"status": "started", "sample": sample}
