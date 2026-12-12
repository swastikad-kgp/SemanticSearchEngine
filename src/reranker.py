import time

import numpy as np
import torch

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        device=None,
        batch_size=32,
        max_length=512
    ):

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        if max_length <= 0:
            raise ValueError("Invalid maximum length")

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length
        )

    def score_pairs(
        self,
        query,
        documents
    ):

        if not documents:

            return np.empty(
                0,
                dtype=np.float32
            )

        pairs = [
            (query, document)
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(
            scores,
            dtype=np.float32
        ).reshape(-1)

        if len(scores) != len(documents):

            raise ValueError(
                "Unexpected number of scores"
            )

        if not np.all(np.isfinite(scores)):

            raise ValueError(
                "Non-finite reranking scores"
            )

        return scores

    def rerank(
        self,
        query,
        candidates,
        corpus,
        top_k=10
    ):

        if top_k <= 0 or not query.strip():

            return []

        if not candidates:

            return []

        document_ids = []

        documents = []

        seen = set()

        for docid, _ in candidates:

            if docid in seen:
                continue

            if docid not in corpus:

                raise KeyError(
                    f"Unknown document: {docid}"
                )

            seen.add(docid)

            document = corpus[docid]

            title = document.get("title", "")

            text = document.get("text", "")

            combined = (
                title + "\n" + text
            ).strip()

            document_ids.append(docid)

            documents.append(combined)

        scores = self.score_pairs(
            query,
            documents
        )

        results = [
            (docid, float(score))
            for docid, score in zip(
                document_ids,
                scores
            )
        ]

        results.sort(
            key=lambda item: (-item[1], item[0])
        )

        return results[:top_k]


class RerankedSearch:

    def __init__(
        self,
        retriever,
        reranker,
        corpus,
        candidate_k=50
    ):

        if candidate_k <= 0:

            raise ValueError(
                "Invalid candidate depth"
            )

        self.retriever = retriever

        self.reranker = reranker

        self.corpus = corpus

        self.candidate_k = candidate_k

    def search(
        self,
        query,
        top_k=10
    ):

        if top_k <= 0 or not query.strip():

            return []

        candidates = self.retriever.search(
            query,
            top_k=max(
                top_k,
                self.candidate_k
            )
        )

        return self.reranker.rerank(
            query,
            candidates,
            self.corpus,
            top_k=top_k
        )


if __name__ == "__main__":

    from pathlib import Path

    from data_loader import load_dataset
    from inverted_index import InvertedIndex
    from bm25 import BM25Search
    from embedding_engine import EmbeddingEngine
    from hnsw_index import HNSWIndex
    from hybrid_search import HybridSearch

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

    print("\nLoading cross-encoder...")

    reranker = CrossEncoderReranker()

    print("Model:", reranker.model_name)

    print("Device:", reranker.device)

    searcher = RerankedSearch(
        hybrid,
        reranker,
        corpus,
        candidate_k=50
    )

    query = (
        "brain development magnetic resonance imaging"
    )

    print("\nQuery:", query)

    print("\nWarming up models...")

    searcher.search(
        query,
        top_k=5
    )

    start = time.perf_counter()

    results = searcher.search(
        query,
        top_k=5
    )

    latency = (
        time.perf_counter() - start
    ) * 1000

    print("\nReranked results:")

    for rank, (docid, score) in enumerate(
        results, 1
    ):

        print(f"\n{rank}. Document {docid}")

        print("Title:", corpus[docid]["title"])

        print(f"Relevance score: {score:.6f}")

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

    print("\nCross-encoder checks passed.")