import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

from agenteval.observability import run_config
from agenteval.streaming import router as stream_router


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    require_approval: bool = False
    thread_id: str | None = Field(default=None, description="Send the thread_id from an earlier answer to ask a follow-up")


class ReviewRequest(BaseModel):
    approved: bool
    edited_answer: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "graph", None) is None:
        from agenteval.agents import create_app_graph

        app.state.graph = create_app_graph()
    yield


app = FastAPI(title="AgentEval", version="0.1.0", lifespan=lifespan)
app.include_router(stream_router)


def start_turn(graph, thread_id: str | None) -> str:
    if thread_id is None:
        return uuid.uuid4().hex
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if snapshot.next:
        raise HTTPException(409, "This conversation has an answer waiting for review. Call /review first.")
    return thread_id


def _response(state: dict, thread_id: str, usage: dict) -> dict:
    interrupts = state.get("__interrupt__")
    if interrupts:
        return {"status": "pending_review", "thread_id": thread_id, "draft": interrupts[0].value["draft"]}
    return {
        "status": "blocked" if state.get("blocked") else "done",
        "thread_id": thread_id,
        "answer": state.get("final_answer", ""),
        "standalone_question": state.get("standalone_question", ""),
        "sources": sorted({e["source"] for e in state.get("evidence", [])}),
        "tool_calls": state.get("tool_calls", []),
        "revisions": state.get("revisions", 0),
        "usage": usage,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> dict:
    thread_id = start_turn(request.app.state.graph, body.thread_id)
    config, tracker = run_config(thread_id)
    state = request.app.state.graph.invoke(
        {"question": body.question, "require_human": body.require_approval}, config
    )
    return _response(state, thread_id, tracker.summary())


@app.post("/review/{thread_id}")
def review(thread_id: str, body: ReviewRequest, request: Request) -> dict:
    graph = request.app.state.graph
    config, tracker = run_config(thread_id)
    if not graph.get_state(config).next:
        raise HTTPException(404, "No answer is waiting for review on this thread.")
    state = graph.invoke(Command(resume=body.model_dump()), config)
    return _response(state, thread_id, tracker.summary())


@app.get("/threads/{thread_id}/history")
def history(thread_id: str, request: Request) -> dict:
    state = request.app.state.graph.get_state({"configurable": {"thread_id": thread_id}}).values
    if not state:
        raise HTTPException(404, "Unknown thread.")
    return {"thread_id": thread_id, "history": state.get("history", [])}
