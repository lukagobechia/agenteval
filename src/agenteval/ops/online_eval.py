import argparse
import statistics
import sys

import httpx

from agenteval.eval import judges
from agenteval.ops.logs import log_event
from agenteval.ops.store import OpsStore


def run_online_eval(store: OpsStore, judge_llm, sample: int = 20, threshold: float = 0.7,
                    alert_webhook_url: str = "") -> dict:
    items = store.unscored_interactions(sample)
    rows = []
    for item in items:
        faith = judges.faithfulness(judge_llm, item["answer"], item["evidence"]).score
        rel = judges.relevance(judge_llm, item["standalone_question"] or item["question"], item["answer"]).score
        store.save_online_score(item["id"], faith, rel)
        rows.append({"id": item["id"], "faithfulness": faith, "relevance": rel})

    if not rows:
        result = {"scored": 0, "message": "No new interactions to score."}
        log_event("online_eval", **result)
        return result

    result = {
        "scored": len(rows),
        "faithfulness": round(statistics.mean(r["faithfulness"] for r in rows), 3),
        "relevance": round(statistics.mean(r["relevance"] for r in rows), 3),
        "worst": sorted(rows, key=lambda r: r["faithfulness"])[:3],
    }
    result["passed"] = min(result["faithfulness"], result["relevance"]) >= threshold
    log_event("online_eval", **result)

    if not result["passed"] and alert_webhook_url:
        text = (f"AgentEval quality alert: faithfulness {result['faithfulness']}, relevance "
                f"{result['relevance']} on {result['scored']} recent answers (threshold {threshold}).")
        try:
            httpx.post(alert_webhook_url, json={"text": text, "content": text}, timeout=10)
        except httpx.HTTPError as exc:
            log_event("alert_failed", error=str(exc))
    return result


def main() -> int:
    from agenteval.config import get_settings
    from agenteval.llm import get_judge_model

    s = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=s.online_eval_threshold)
    args = parser.parse_args()

    result = run_online_eval(OpsStore(s.ops_db), get_judge_model(s), args.sample, args.threshold,
                             s.alert_webhook_url)
    print(result)
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
