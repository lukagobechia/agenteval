from agenteval.config import Settings
from agenteval.tools.ingest import chunk_text, get_qdrant_client, ingest
from agenteval.tools.retriever import HybridRetriever, reciprocal_rank_fusion

from conftest import FakeEmbeddings


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [doc for doc, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert dict(fused)["a"] > dict(fused)["d"]


def test_chunking_respects_size():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, size=400, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) < 400 + 50 + 250 for c in chunks)


def test_hybrid_search_finds_the_right_document():
    settings = Settings(qdrant_url=":memory:", embedding_dim=FakeEmbeddings.dim, docs_dir="docs")
    client = get_qdrant_client(settings)
    n = ingest(client, FakeEmbeddings(), settings)
    assert n > 0

    retriever = HybridRetriever(client, FakeEmbeddings(), settings.collection, top_k=3)
    hits = retriever.search("Reciprocal Rank Fusion k 60")
    assert hits[0]["source"] == "rag_basics.md"
    assert "Reciprocal Rank Fusion" in " ".join(h["text"] for h in hits)
