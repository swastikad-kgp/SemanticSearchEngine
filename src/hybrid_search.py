import math
from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    k=60,
    weights=None,
    top_k=10
):

    if not math.isfinite(k) or k <= 0:
        raise ValueError("k must be positive and finite")

    if top_k <= 0:
        return []

    rankings = list(rankings)

    if weights is None:

        weights = [1.0] * len(rankings)

    if len(weights) != len(rankings):

        raise ValueError(
            "Each ranking must have one weight"
        )

    if any(
        not math.isfinite(w) or w < 0
        for w in weights
    ):

        raise ValueError(
            "Weights must be finite and non-negative"
        )

    scores = defaultdict(float)

    for ranking, weight in zip(rankings, weights):

        if weight == 0:
            continue

        seen = set()
        rank = 0

        for docid, _ in ranking:

            if docid in seen:
                continue

            seen.add(docid)
            rank += 1

            scores[docid] += weight / (k + rank)

    results = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return results[:top_k]


class HybridSearch:

    def __init__(
        self,
        lexical_searcher,
        vector_searcher,
        embedding_engine,
        candidate_k=100,
        rrf_k=60,
        lexical_weight=1.0,
        dense_weight=1.0
    ):

        if candidate_k <= 0:

            raise ValueError(
                "candidate_k must be positive"
            )

        if not math.isfinite(rrf_k) or rrf_k <= 0:

            raise ValueError(
                "rrf_k must be positive and finite"
            )

        weights = [lexical_weight, dense_weight]

        if any(
            not math.isfinite(w) or w < 0
            for w in weights
        ):

            raise ValueError("Invalid fusion weights")

        if sum(weights) == 0:

            raise ValueError(
                "At least one weight must be positive"
            )

        self.lexical_searcher = lexical_searcher

        self.vector_searcher = vector_searcher

        self.embedding_engine = embedding_engine

        self.candidate_k = candidate_k

        self.rrf_k = rrf_k

        self.lexical_weight = lexical_weight

        self.dense_weight = dense_weight

    def search_components(
        self,
        query,
        query_embedding=None,
        candidate_k=None
    ):

        if not query.strip():
            return [], []

        depth = (
            self.candidate_k
            if candidate_k is None
            else candidate_k
        )

        if depth <= 0:
            return [], []

        lexical_results = []
        dense_results = []

        if self.lexical_weight > 0:

            lexical_results = (
                self.lexical_searcher.search(
                    query,
                    top_k=depth
                )
            )

        if self.dense_weight > 0:

            if query_embedding is None:

                query_embedding = (
                    self.embedding_engine.encode_query(
                        query
                    )
                )

            dense_results = (
                self.vector_searcher.search(
                    query_embedding,
                    top_k=depth
                )
            )

        return lexical_results, dense_results

    def search(
        self,
        query,
        top_k=10,
        query_embedding=None
    ):

        if top_k <= 0:
            return []

        lexical_results, dense_results = (
            self.search_components(
                query,
                query_embedding=query_embedding,
                candidate_k=max(
                    self.candidate_k,
                    top_k
                )
            )
        )

        return reciprocal_rank_fusion(
            [
                lexical_results,
                dense_results
            ],
            k=self.rrf_k,
            weights=[
                self.lexical_weight,
                self.dense_weight
            ],
            top_k=top_k
        )


if __name__ == "__main__":

    import time
    from pathlib import Path

    from data_loader import load_dataset
    from inverted_index import InvertedIndex
    from bm25 import BM25Search
    from embedding_engine import EmbeddingEngine
    from hnsw_index import HNSWIndex

    root = Path(__file__).resolve().parents[1]

    corpus, queries, qrels = load_dataset()

    inverted = InvertedIndex.load(
        root / "indexes" / "inverted_index.json"
    )

    bm25 = BM25Search(inverted)

    hnsw = HNSWIndex.load(
        root / "indexes" / "hnsw"
    )

    hnsw.set_ef_search(128)

    engine = EmbeddingEngine()

    hybrid = HybridSearch(
        bm25,
        hnsw,
        engine,
        candidate_k=100
    )

    query = "brain development magnetic resonance imaging"

    print("\nQuery:", query)

    start = time.perf_counter()

    results = hybrid.search(
        query,
        top_k=5
    )

    latency = (
        time.perf_counter() - start
    ) * 1000

    print("\nHybrid search results:")

    for rank, (docid, score) in enumerate(results, 1):

        print(f"\n{rank}. Document {docid}")

        print("Title:", corpus[docid]["title"])

        print(f"RRF score: {score:.6f}")

    print(
        f"\nEnd-to-end latency: {latency:.3f} ms"
    )

    assert len(results) == 5

    assert len({
        docid for docid, _ in results
    }) == 5

    assert all(
        results[i][1] >= results[i + 1][1]
        for i in range(len(results) - 1)
    )

    print("\nHybrid search checks passed.")