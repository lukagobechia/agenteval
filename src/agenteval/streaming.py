import json
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agenteval.observability import run_config
from agenteval.ops.security import rate_limited

router = APIRouter()
DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"


class StreamRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str, ensure_ascii=False)}\n\n"


def summarize_update(node: str, update: dict) -> dict:
    if node == "planner":
        return {"standalone_question": update.get("standalone_question", ""), "queries": update.get("plan", [])}
    if node == "researcher":
        evidence = update.get("evidence", [])
        return {
            "tool_calls": update.get("tool_calls", []),
            "new_evidence": len(evidence),
            "sources": sorted({e["source"] for e in evidence}),
        }
    if node == "save_turn":
        return {}
    if node == "writer":
        return {"draft": update.get("draft", "")}
    if node == "critic":
        return {
            "approved": not update.get("critique"),
            "issues": update.get("critique", ""),
            "revisions": update.get("revisions"),
        }
    if node == "guard":
        return {"blocked": update.get("blocked", False), "final_answer": update.get("final_answer", "")}
    return update


def stream_events(graph, question: str, config: dict, tracker, on_done: Callable | None = None):
    yield sse("start", {"thread_id": config["configurable"]["thread_id"]})
    start = time.perf_counter()
    try:
        for mode, chunk in graph.stream(
            {"question": question, "require_human": False},
            config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "updates":
                for node, update in chunk.items():
                    yield sse("step", {"node": node, **summarize_update(node, update or {})})
            elif mode == "messages":
                token, meta = chunk
                if meta.get("langgraph_node") == "writer" and isinstance(token.content, str) and token.content:
                    yield sse("token", {"text": token.content})
    except Exception as exc:
        yield sse("error", {"message": str(exc)})
        return

    state = graph.get_state(config).values
    usage = tracker.summary()
    interaction_id = on_done(state, time.perf_counter() - start, usage) if on_done else None
    yield sse(
        "done",
        {
            "status": "blocked" if state.get("blocked") else "done",
            "thread_id": config["configurable"]["thread_id"],
            "interaction_id": interaction_id,
            "answer": state.get("final_answer", ""),
            "sources": sorted({e["source"] for e in state.get("evidence", [])}),
            "tool_calls": state.get("tool_calls", []),
            "revisions": state.get("revisions", 0),
            "usage": usage,
        },
    )


@router.post("/ask/stream")
def ask_stream(body: StreamRequest, request: Request, _client: str = Depends(rate_limited)) -> StreamingResponse:
    from agenteval.api import app_settings_for, record_interaction, start_turn

    thread_id = start_turn(request.app.state.graph, body.thread_id)
    config, tracker = run_config(thread_id, app_settings_for(request.app))

    def on_done(state: dict, latency_s: float, usage: dict) -> int:
        return record_interaction(request.app, state, thread_id, latency_s, usage)

    return StreamingResponse(
        stream_events(request.app.state.graph, body.question, config, tracker, on_done),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/demo", response_class=HTMLResponse)
def demo() -> str:
    return DEMO_PAGE.read_text(encoding="utf-8")
