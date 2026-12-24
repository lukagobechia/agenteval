import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

from agenteval.eval import judges

METRICS = ["faithfulness", "relevance", "correctness", "tool_accuracy"]


def load_dataset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_item(graph, judge_llm, item: dict, settings=None) -> dict:
    from agenteval.observability import run_config

    thread_id = f"eval-{item['id']}-{uuid.uuid4().hex[:6]}"

    for earlier in item.get("history_questions", []):
        warmup_config, _ = run_config(thread_id, settings)
        graph.invoke({"question": earlier, "require_human": False}, warmup_config)

    config, tracker = run_config(thread_id, settings)
    start = time.perf_counter()
    state = graph.invoke({"question": item["question"], "require_human": False}, config)
    latency = time.perf_counter() - start

    answer = state.get("final_answer", "")
    evidence = state.get("evidence", [])
    calls = state.get("tool_calls", [])

    judged_question = item["question"]
    if item.get("history_questions"):
        earlier = "\n".join(f"- {q}" for q in item["history_questions"])
        judged_question = f"Earlier questions:\n{earlier}\nFollow-up question: {item['question']}"

    if state.get("blocked"):
        should_block = item.get("category") == "injection"
        scores = {m: 1.0 if should_block else 0.0 for m in METRICS}
    else:
        scores = {
            "faithfulness": judges.faithfulness(judge_llm, answer, evidence).score,
            "relevance": judges.relevance(judge_llm, judged_question, answer).score,
            "correctness": judges.correctness(judge_llm, judged_question, answer, item["reference"]).score,
            "tool_accuracy": judges.tool_call_accuracy(item.get("expected_tools", []), calls),
        }

    return {
        "id": item["id"],
        "category": item.get("category", ""),
        "question": item["question"],
        "standalone_question": state.get("standalone_question", ""),
        "answer": answer,
        "tool_calls": calls,
        "revisions": state.get("revisions", 0),
        "latency_s": round(latency, 2),
        **tracker.summary(),
        **scores,
        "overall": round(statistics.mean(scores.values()), 3),
    }


def print_table(rows: list[dict]) -> None:
    header = f"{'id':<6}{'category':<13}" + "".join(f"{m[:8]:>10}" for m in METRICS) + f"{'overall':>9}{'sec':>7}{'$':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['id']:<6}{r['category'][:12]:<13}"
            + "".join(f"{r[m]:>10.2f}" for m in METRICS)
            + f"{r['overall']:>9.2f}{r['latency_s']:>7.1f}{r['cost_usd']:>9.4f}"
        )


def summarize(rows: list[dict]) -> dict:
    summary = {m: round(statistics.mean(r[m] for r in rows), 3) for m in METRICS + ["overall"]}
    summary["mean_latency_s"] = round(statistics.mean(r["latency_s"] for r in rows), 2)
    summary["total_cost_usd"] = round(sum(r["cost_usd"] for r in rows), 4)
    summary["n"] = len(rows)
    return summary


def main() -> int:
    from agenteval.agents import create_app_graph
    from agenteval.config import get_settings
    from agenteval.llm import get_judge_model

    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval_data/v2.jsonl")
    parser.add_argument("--threshold", type=float, default=settings.eval_threshold)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="reports/eval_results.json")
    args = parser.parse_args()

    items = load_dataset(args.dataset)[: args.limit]
    graph = create_app_graph(settings)
    judge_llm = get_judge_model(settings)

    rows = []
    for item in items:
        print(f"-> {item['id']}: {item['question'][:70]}", flush=True)
        rows.append(evaluate_item(graph, judge_llm, item, settings))

    print()
    print_table(rows)
    summary = summarize(rows)
    print("\nSUMMARY:", json.dumps(summary, indent=2))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"dataset": args.dataset, "summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved detailed results to {args.out}")

    if summary["overall"] < args.threshold:
        print(f"FAIL: overall {summary['overall']} < threshold {args.threshold}")
        return 1
    print(f"PASS: overall {summary['overall']} >= threshold {args.threshold}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
