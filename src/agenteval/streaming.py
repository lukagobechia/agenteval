import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agenteval.observability import run_config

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


def stream_events(graph, question: str, config: dict, tracker):
    yield sse("start", {"thread_id": config["configurable"]["thread_id"]})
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
    yield sse(
        "done",
        {
            "status": "blocked" if state.get("blocked") else "done",
            "thread_id": config["configurable"]["thread_id"],
            "answer": state.get("final_answer", ""),
            "sources": sorted({e["source"] for e in state.get("evidence", [])}),
            "tool_calls": state.get("tool_calls", []),
            "revisions": state.get("revisions", 0),
            "usage": tracker.summary(),
        },
    )


@router.post("/ask/stream")
def ask_stream(body: StreamRequest, request: Request) -> StreamingResponse:
    from agenteval.api import start_turn

    config, tracker = run_config(start_turn(request.app.state.graph, body.thread_id))
    return StreamingResponse(
        stream_events(request.app.state.graph, body.question, config, tracker),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/demo", response_class=HTMLResponse)
def demo() -> str:
    return DEMO_PAGE.read_text(encoding="utf-8")
