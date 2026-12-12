
import json
import time
from pathlib import Path

import numpy as np

from data_loader import load_dataset
from embedding_engine import EmbeddingEngine

ROOT = Path(__file__).resolve().parents[1]

INDEX_DIR = ROOT / "indexes" / "dense"

class VectorIndex:

    def __init__(self):

        self.document_ids = []
        self.embeddings = None
        self.model_name = None

    def build(self, document_ids, embeddings, model_name):

        document_ids = list(document_ids)

        embeddings = np.asarray(
            embeddings, dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if len(document_ids) != len(embeddings):
            raise ValueError("Document count mismatch")

        if len(document_ids) == 0:
            raise ValueError("Cannot index an empty corpus")

        if embeddings.shape[1] == 0:
            raise ValueError("Invalid embedding dimension")

        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Duplicate document IDs")

        if not np.isfinite(embeddings).all():
            raise ValueError("Non-finite embeddings")

        norms = np.linalg.norm(
            embeddings, axis=1, keepdims=True
        )

        if np.any(norms == 0):
            raise ValueError("Zero-length embedding detected")

        self.document_ids = document_ids

        self.embeddings = np.ascontiguousarray(
            embeddings / norms,
            dtype=np.float32
        )

        self.model_name = model_name

    @property
    def size(self):

        return len(self.document_ids)

    @property
    def dimension(self):

        if self.embeddings is None:
            return 0

        return self.embeddings.shape[1]

    def search(self, query_embedding, top_k=10):

        if self.embeddings is None:
            raise RuntimeError("Index has not been built")

        if top_k <= 0:
            return []

        query = np.asarray(
            query_embedding, dtype=np.float32
        )

        if query.shape != (self.dimension,):
            raise ValueError("Query dimension mismatch")

        if not np.isfinite(query).all():
            raise ValueError("Invalid query embedding")

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError("Zero-length query embedding")

        query = query / norm

        scores = self.embeddings @ query

        ranking = np.argsort(
            -scores, kind="stable"
        )[:top_k]

        return [
            (
                self.document_ids[idx],
                float(scores[idx])
            )
            for idx in ranking
        ]

    def save(self, directory):

        if self.embeddings is None:
            raise RuntimeError("Index has not been built")

        directory = Path(directory)

        directory.mkdir(
            parents=True, exist_ok=True
        )

        np.save(
            directory / "embeddings.npy",
            self.embeddings,
            allow_pickle=False
        )

        metadata = {
            "model_name": self.model_name,
            "document_count": self.size,
            "dimension": self.dimension,
            "document_ids": self.document_ids
        }

        with open(
            directory / "metadata.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(metadata, f, indent=2)

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        with open(
            directory / "metadata.json",
            encoding="utf-8"
        ) as f:

            metadata = json.load(f)

        embeddings = np.load(
            directory / "embeddings.npy",
            allow_pickle=False
        )

        index = cls()

        index.build(
            metadata["document_ids"],
            embeddings,
            metadata["model_name"]
        )

        if index.size != metadata["document_count"]:
            raise ValueError("Invalid document count")

        if index.dimension != metadata["dimension"]:
            raise ValueError("Invalid embedding dimension")

        return index

if __name__ == "__main__":

    corpus, queries, qrels = load_dataset()

    engine = EmbeddingEngine()

    print("Documents:", len(corpus))
    print("Model:", engine.model_name)
    print("Device:", engine.device)

    start = time.perf_counter()

    document_ids, embeddings = engine.encode_corpus(
        corpus
    )

    encoding_time = time.perf_counter() - start

    print("\nEmbedding shape:", embeddings.shape)
    print(f"Encoding time: {encoding_time:.3f} seconds")

    index = VectorIndex()

    index.build(
        document_ids,
        embeddings,
        engine.model_name
    )

    index.save(INDEX_DIR)

    print("\nVector index saved successfully.")
    print("Indexed documents:", index.size)
    print("Embedding dimension:", index.dimension)

    print(
        f"Vector memory: "
        f"{index.embeddings.nbytes / 1024**2:.2f} MiB"
    )

    restored = VectorIndex.load(INDEX_DIR)

    assert restored.document_ids == index.document_ids

    assert np.allclose(
        restored.embeddings,
        index.embeddings,
        atol=1e-6
    )

    assert restored.model_name == engine.model_name

    print("Index restoration checks passed.")

    query = "brain development magnetic resonance imaging"

    query_embedding = engine.encode_query(query)

    start = time.perf_counter()

    results = restored.search(
        query_embedding, top_k=5
    )

    latency = (
        time.perf_counter() - start
    ) * 1000

    print("\nQuery:", query)

    for rank, (docid, score) in enumerate(results, 1):

        print(f"\n{rank}. Document {docid}")
        print("Title:", corpus[docid]["title"])
        print(f"Score: {score:.6f}")

    print(f"\nVector search latency: {latency:.3f} ms")

    print("\nVector index checks passed.")