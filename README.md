# AgentEval

![CI](https://github.com/lukagobechia/agenteval/actions/workflows/ci.yml/badge.svg)

A **multi-agent research assistant** built with LangGraph, plus an **automated evaluation harness** that scores every answer and blocks regressions in CI.

## Demo

![Live demo page showing each agent step and the cited answer](assets/demo.png)

## Architecture

```mermaid
flowchart LR
    Q([Question]) --> G{Guardrail}
    G -- blocked --> X([Refusal])
    G --> P[Planner]
    P --> R[Researcher]
    R -- tool calls --> T[(search_docs<br/>hybrid RAG)]
    R -- tool calls --> W[(web_search<br/>Tavily)]
    R --> WR[Writer]
    WR --> C{Critic}
    C -- needs evidence --> R
    C -- fix wording --> WR
    C -- approved / max revisions --> H[Human review<br/>interrupt]
    H --> A([Answer + citations])
```

| Component | What it does |
|---|---|
| **Planner** | Splits the question into 1-4 search queries (structured output) |
| **Researcher** | Uses tool calling to pick `search_docs` or `web_search` per query |
| **Hybrid RAG** | Qdrant dense vectors + BM25, merged with Reciprocal Rank Fusion |
| **Writer** | Answers only from evidence, with `[n]` citations, or says "I don't know" |
| **Critic** | Checks faithfulness and relevance; loops back at most `MAX_REVISIONS` times |
| **Human review** | Optional LangGraph `interrupt`: approve or edit the draft via the API |
| **Guardrails** | Blocks prompt injection; retrieved text is treated as data |
| **Observability** | Token, cost and latency per request; full traces in Langfuse |
| **Live streaming** | `/ask/stream` sends each agent step and the answer token by token (SSE); demo page at `/demo` |
| **Conversation memory** | One LangGraph thread per conversation; follow-ups are rewritten into standalone questions; SQLite checkpoints |
| **MCP server** | Exposes the assistant and the raw hybrid search as tools for any MCP client |
| **Operations** | API keys, rate limiting, JSON logs, feedback, per-version metrics and online evaluation |

## Evaluation

`eval_data/` holds versioned test sets. `v1.jsonl` has factual, comparison, multi-hop, unanswerable and prompt-injection questions; `v2.jsonl` adds multi-turn follow-ups. Each answer is scored on:

| Metric | How |
|---|---|
| Faithfulness | LLM-as-judge: are all claims supported by the retrieved evidence? |
| Relevance | LLM-as-judge: does it answer the question? |
| Correctness | LLM-as-judge against a human reference answer |
| Tool-call accuracy | Deterministic: expected tools vs. tools actually called |

CI runs offline unit tests on every PR. On `main` it also runs the full evaluation and **fails the build if the mean score drops below 0.75**.

Results on `v2.jsonl` (18 questions including 4 multi-turn follow-ups, `gpt-4.1-mini` as both agent and judge):

| Faithfulness | Relevance | Correctness | Tool accuracy | Overall | Mean latency | Total cost |
|---|---|---|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 11.19 s | $0.0287 |

Latency was measured with four questions running concurrently. Cost covers the agent's scored answers, not the judge calls or the unscored earlier turns.

The test set is small and the judge is the same model as the agent, so treat this as a regression baseline rather than a benchmark.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,tracing,mcp]"
cp .env.example .env            # add OPENAI_API_KEY
docker compose up -d            # Qdrant; or set QDRANT_URL=:memory:
python -m agenteval.tools.ingest
uvicorn agenteval.api:app --reload
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How does Reciprocal Rank Fusion work?"}'

curl -N -X POST localhost:8000/ask/stream -H "Content-Type: application/json" \
     -d '{"question": "Compare dense and sparse retrieval"}'

python -m agenteval.eval.run      # run the evaluation
pytest -q                         # offline tests, no API key needed
```

To run the API in Docker as well: `docker compose --profile app up --build`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /ask` | Ask a question; send `thread_id` to follow up, `require_approval` to pause for review |
| `POST /ask/stream` | The same pipeline as Server-Sent Events |
| `POST /review/{thread_id}` | Approve, edit or reject a paused draft |
| `GET /threads/{thread_id}/history` | Conversation so far |
| `POST /feedback` | Thumbs up or down on an answer |
| `GET /admin/metrics` | Traffic, latency, cost, feedback and quality per version |
| `POST /admin/online-eval` | Grade recent real answers in the background |
| `GET /health`, `GET /demo` | Liveness and version, live demo page |

Set `API_KEYS` to require an `X-API-Key` header and `ADMIN_API_KEY` to enable `/admin/*`. With `API_KEYS` empty, authentication is off.

## MCP server

`python -m agenteval.mcp_server` speaks MCP over stdio. It offers the tools `ask_research_assistant` and `search_knowledge_base`, and the resource `agenteval://eval/latest`.

```json
{
  "mcpServers": {
    "agenteval": {
      "command": "/absolute/path/to/agenteval/.venv/bin/python",
      "args": ["-m", "agenteval.mcp_server"]
    }
  }
}
```

## Deployment

`deploy.yml` runs after CI passes on `main`: it builds an image tagged with the commit SHA, pushes it to GHCR, triggers Render, waits until `/health` reports the new version and asks a smoke-test question. `online-eval.yml` grades a sample of production answers every day.

| GitHub setting | Kind |
|---|---|
| `OPENAI_API_KEY`, `RENDER_DEPLOY_HOOK_URL`, `PROD_API_KEY`, `PROD_ADMIN_KEY` | Secrets |
| `PROD_URL` | Variable |

The evaluation gate is skipped when `OPENAI_API_KEY` is not configured. Roll back with `gh workflow run deploy.yml -f image_tag=<commit SHA>`.

The rate limiter and SQLite stores live in the process, so the API runs a single worker.

## Tech stack

Python, LangGraph, LangChain, OpenAI, Qdrant, BM25, FastAPI, Pydantic, Langfuse, MCP, SQLite, Docker Compose, Pytest, GitHub Actions
