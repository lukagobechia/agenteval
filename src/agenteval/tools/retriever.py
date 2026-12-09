import re
from collections import defaultdict

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, client: QdrantClient, embeddings, collection: str, top_k: int = 5):
        self.client = client
        self.embeddings = embeddings
        self.collection = collection
        self.top_k = top_k
        self._load_corpus()

    def _load_corpus(self) -> None:
        """Build the BM25 index."""
        self.chunks: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            for p in points:
                self.chunks[str(p.id)] = {"id": str(p.id), **p.payload}
            if offset is None:
                break
        self._ids = list(self.chunks)
        corpus = [tokenize(self.chunks[i]["text"]) for i in self._ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def vector_search(self, query: str, k: int) -> list[str]:
        vector = self.embeddings.embed_query(query)
        result = self.client.query_points(self.collection, query=vector, limit=k)
        return [str(p.id) for p in result.points]

    def keyword_search(self, query: str, k: int) -> list[str]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, score in ranked[:k] if score > 0]

    def search(self, query: str, k: int | None = None) -> list[dict]:
        k = k or self.top_k
        fused = reciprocal_rank_fusion(
            [self.vector_search(query, k * 2), self.keyword_search(query, k * 2)]
        )
        return [{**self.chunks[doc_id], "score": round(score, 4)} for doc_id, score in fused[:k]]