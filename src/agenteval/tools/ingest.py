import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from agenteval.config import Settings, get_settings

CHUNK_CHARS = 800
OVERLAP_CHARS = 150


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    s = settings or get_settings()
    if s.qdrant_url == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)


def load_documents(docs_dir: str) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def ingest(client: QdrantClient, embeddings, settings: Settings | None = None, recreate: bool = True) -> int:
    s = settings or get_settings()
    if recreate and client.collection_exists(s.collection):
        client.delete_collection(s.collection)
    if not client.collection_exists(s.collection):
        client.create_collection(
            s.collection,
            vectors_config=VectorParams(size=s.embedding_dim, distance=Distance.COSINE),
        )

    records = []
    for source, text in load_documents(s.docs_dir):
        for i, chunk in enumerate(chunk_text(text)):
            records.append((str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{i}")), source, chunk))
    if not records:
        return 0

    vectors = embeddings.embed_documents([r[2] for r in records])
    client.upsert(
        s.collection,
        points=[
            PointStruct(id=pid, vector=vec, payload={"source": src, "text": txt})
            for (pid, src, txt), vec in zip(records, vectors)
        ],
    )
    return len(records)


def ensure_index(client: QdrantClient, embeddings, settings: Settings | None = None) -> None:
    s = settings or get_settings()
    if not client.collection_exists(s.collection) or client.count(s.collection).count == 0:
        ingest(client, embeddings, s, recreate=True)


if __name__ == "__main__":
    from agenteval.llm import get_embedding_model

    settings = get_settings()
    n = ingest(get_qdrant_client(settings), get_embedding_model(settings), settings)
    print(f"Indexed {n} chunks from '{settings.docs_dir}' into '{settings.collection}'.")
