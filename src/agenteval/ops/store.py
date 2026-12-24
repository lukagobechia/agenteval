import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    thread_id TEXT,
    app_version TEXT,
    model TEXT,
    question TEXT,
    standalone_question TEXT,
    answer TEXT,
    evidence_json TEXT,
    blocked INTEGER,
    revisions INTEGER,
    latency_s REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    interaction_id INTEGER NOT NULL REFERENCES interactions(id),
    score INTEGER NOT NULL CHECK (score IN (-1, 1)),
    comment TEXT
);
CREATE TABLE IF NOT EXISTS online_scores (
    interaction_id INTEGER PRIMARY KEY REFERENCES interactions(id),
    ts REAL NOT NULL,
    faithfulness REAL,
    relevance REAL
);
"""


class OpsStore:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)

    def log_interaction(self, *, thread_id: str, app_version: str, model: str, state: dict,
                        latency_s: float, usage: dict) -> int:
        evidence = [{"id": e["id"], "source": e["source"], "content": e["content"]}
                    for e in state.get("evidence", [])]
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO interactions (ts, thread_id, app_version, model, question, standalone_question,"
                " answer, evidence_json, blocked, revisions, latency_s, input_tokens, output_tokens, cost_usd)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), thread_id, app_version, model, state.get("question", ""),
                 state.get("standalone_question", ""), state.get("final_answer", ""), json.dumps(evidence),
                 int(bool(state.get("blocked"))), state.get("revisions", 0), round(latency_s, 3),
                 usage.get("input_tokens", 0), usage.get("output_tokens", 0), usage.get("cost_usd", 0.0)),
            )
            return cur.lastrowid

    def add_feedback(self, interaction_id: int, score: int, comment: str = "") -> bool:
        with self.lock, self.db:
            exists = self.db.execute("SELECT 1 FROM interactions WHERE id = ?", (interaction_id,)).fetchone()
            if not exists:
                return False
            self.db.execute("INSERT INTO feedback (ts, interaction_id, score, comment) VALUES (?,?,?,?)",
                            (time.time(), interaction_id, score, comment))
            return True

    def unscored_interactions(self, limit: int) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT i.* FROM interactions i LEFT JOIN online_scores s ON s.interaction_id = i.id"
                " WHERE s.interaction_id IS NULL AND i.blocked = 0 ORDER BY i.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(r), "evidence": json.loads(r["evidence_json"] or "[]")} for r in rows]

    def save_online_score(self, interaction_id: int, faithfulness: float, relevance: float) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO online_scores (interaction_id, ts, faithfulness, relevance) VALUES (?,?,?,?)",
                (interaction_id, time.time(), faithfulness, relevance),
            )

    def metrics(self, hours: float = 24) -> dict:
        since = time.time() - hours * 3600
        with self.lock:
            overall = self.db.execute(
                "SELECT COUNT(*) AS requests, AVG(blocked) AS blocked_rate, AVG(latency_s) AS avg_latency_s,"
                " SUM(cost_usd) AS total_cost_usd, AVG(cost_usd) AS avg_cost_usd, AVG(revisions) AS avg_revisions"
                " FROM interactions WHERE ts >= ?", (since,)).fetchone()
            p95 = self.db.execute(
                "SELECT latency_s FROM interactions WHERE ts >= ? ORDER BY latency_s", (since,)).fetchall()
            fb = self.db.execute(
                "SELECT COUNT(*) AS n, AVG(score = 1) AS positive_rate FROM feedback WHERE ts >= ?",
                (since,)).fetchone()
            online = self.db.execute(
                "SELECT COUNT(*) AS n, AVG(faithfulness) AS faithfulness, AVG(relevance) AS relevance"
                " FROM online_scores WHERE ts >= ?", (since,)).fetchone()
            versions = self.db.execute(
                "SELECT i.app_version, COUNT(*) AS requests, AVG(i.latency_s) AS avg_latency_s,"
                " AVG(s.faithfulness) AS faithfulness FROM interactions i"
                " LEFT JOIN online_scores s ON s.interaction_id = i.id"
                " WHERE i.ts >= ? GROUP BY i.app_version ORDER BY MAX(i.ts) DESC", (since,)).fetchall()

        def r(x, n=4):
            return round(x, n) if x is not None else None

        latencies = [row[0] for row in p95]
        return {
            "window_hours": hours,
            "requests": overall["requests"],
            "blocked_rate": r(overall["blocked_rate"]),
            "avg_latency_s": r(overall["avg_latency_s"], 2),
            "p95_latency_s": r(latencies[int(0.95 * (len(latencies) - 1))], 2) if latencies else None,
            "total_cost_usd": r(overall["total_cost_usd"]),
            "avg_cost_usd": r(overall["avg_cost_usd"], 6),
            "avg_revisions": r(overall["avg_revisions"], 2),
            "feedback": {"count": fb["n"], "positive_rate": r(fb["positive_rate"])},
            "online_eval": {"scored": online["n"], "faithfulness": r(online["faithfulness"]),
                            "relevance": r(online["relevance"])},
            "by_version": [{k: (r(v) if isinstance(v, float) else v) for k, v in dict(row).items()}
                           for row in versions],
        }
