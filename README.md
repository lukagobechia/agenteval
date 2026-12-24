# AgentEval

A **multi-agent research assistant** built with LangGraph, plus an **automated evaluation harness** that scores every answer and blocks regressions in CI.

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

## Evaluation

`eval_data/v1.jsonl` is a versioned test set with factual, comparison, multi-hop, unanswerable and prompt-injection questions. Each answer is scored on:

| Metric | How |
|---|---|
| Faithfulness | LLM-as-judge: are all claims supported by the retrieved evidence? |
| Relevance | LLM-as-judge: does it answer the question? |
| Correctness | LLM-as-judge against a human reference answer |
| Tool-call accuracy | Deterministic: expected tools vs. tools actually called |

CI runs offline unit tests on every PR. On `main` it also runs the full evaluation and **fails the build if the mean score drops below 0.75**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,tracing]"
cp .env.example .env            # add OPENAI_API_KEY
docker compose up -d            # Qdrant; or set QDRANT_URL=:memory:
python -m agenteval.tools.ingest
uvicorn agenteval.api:app --reload
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How does Reciprocal Rank Fusion work?"}'

python -m agenteval.eval.run      # run the evaluation
pytest -q                         # offline tests, no API key needed
```

## Tech stack

Python, LangGraph, LangChain, OpenAI, Qdrant, BM25, FastAPI, Pydantic, Langfuse, Docker Compose, Pytest, GitHub Actions
