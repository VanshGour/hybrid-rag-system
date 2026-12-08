# Hybrid Retrieval Architecture

## Why Combine Sparse and Dense Search
Dense vector embeddings excel at semantic paraphrasing and conceptual similarity, while Okapi BM25 sparse retrieval excels at exact identifiers, error codes like `ERR_QDRANT_TIMEOUT`, product SKUs, and rare proper nouns. Running both retrievers in parallel prevents single-mode blind spots.

## Reciprocal Rank Fusion (RRF)
Reciprocal Rank Fusion merges ranked candidate lists without requiring raw score calibration across heterogeneous retrievers. Each candidate receives `weight / (k + rank)` summed across dense and sparse lists, with default `rrf_k = 60`. Documents ranked highly by both retrievers naturally float to the top.

## Second-Stage Cross-Encoder Reranking
After RRF narrows thousands of chunks down to the top 15–30 candidates, a second-stage reranker scores `(query, chunk)` pairs jointly to maximize top-5 precision before LLM synthesis.
