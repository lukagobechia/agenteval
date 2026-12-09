# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation (RAG) is a pattern in which a language model answers a question using documents retrieved at query time, instead of relying only on what it learned during training. It reduces hallucination, lets the system use private or up-to-date data, and makes answers traceable to sources.

A basic RAG pipeline has two phases. In the indexing phase, documents are loaded, split into chunks, converted into embedding vectors and stored in a vector database. In the query phase, the question is embedded, the most similar chunks are retrieved, and the model generates an answer grounded in those chunks.

## Chunking

Chunk size is a trade-off. Small chunks (around 200-400 tokens) give precise retrieval but may lose context. Large chunks (1000+ tokens) keep context but dilute relevance and waste prompt space. A common starting point is 500-800 tokens with 10-20% overlap between neighbouring chunks, so sentences that cross a boundary are not lost.

## Dense, sparse and hybrid retrieval

Dense retrieval compares embedding vectors, usually with cosine similarity. It captures meaning and handles paraphrases well, but can miss exact terms such as product codes, names or rare acronyms.

Sparse retrieval, such as BM25, scores documents by keyword overlap weighted by term frequency and inverse document frequency. It is strong on exact matches but does not understand synonyms.

Hybrid retrieval runs both and merges the results. A simple and robust merge method is Reciprocal Rank Fusion (RRF): each document receives the score 1 / (k + rank) from every result list it appears in, with k usually set to 60, and documents are sorted by the summed score. RRF needs no score normalisation because it only uses ranks.

## Re-ranking

A re-ranker is a second, more expensive model (often a cross-encoder) that rescores the top 20-50 retrieved chunks against the question. Cross-encoders read the question and the chunk together, so they are more accurate than embedding similarity, but too slow to run over the whole corpus.