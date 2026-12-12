import json
import time
from pathlib import Path

import faiss
import numpy as np


class HNSWIndex:

    def __init__(
        self,
        m=32,
        ef_construction=200,
        ef_search=64
    ):

        if min(m, ef_construction, ef_search) <= 0:
            raise ValueError("Parameters must be positive")

        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        self.index = None
        self.document_ids = []
        self.model_name = None

    @property
    def size(self):

        return len(self.document_ids)

    @property
    def dimension(self):

        if self.index is None:
            return 0

        return self.index.d

    def build(self, document_ids, embeddings, model_name):

        ids = list(document_ids)

        vectors = np.array(
            embeddings,
            dtype=np.float32,
            order="C",
            copy=True
        )

        if vectors.ndim != 2:
            raise ValueError("Expected a 2D embedding matrix")

        if len(ids) != len(vectors):
            raise ValueError("Document count mismatch")

        if len(ids) == 0 or vectors.shape[1] == 0:
            raise ValueError("Empty embedding matrix")

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate document IDs")

        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite embeddings")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Zero embedding detected")

        faiss.normalize_L2(vectors)

        dimension = vectors.shape[1]

        index = faiss.IndexHNSWFlat(
            dimension,
            self.m,
            faiss.METRIC_INNER_PRODUCT
        )

        index.hnsw.efConstruction = self.ef_construction
        index.hnsw.efSearch = self.ef_search

        index.add(vectors)

        self.index = index
        self.document_ids = ids
        self.model_name = model_name

    def set_ef_search(self, value):

        if value <= 0:
            raise ValueError("ef_search must be positive")

        self.ef_search = value

        if self.index is not None:

            self.index.hnsw.efSearch = value

    def search(self, query_embedding, top_k=10):

        if self.index is None:
            raise RuntimeError("Index has not been built")

        if top_k <= 0:
            return []

        query = np.array(
            query_embedding,
            dtype=np.float32,
            order="C",
            copy=True
        )

        if query.shape != (self.dimension,):
            raise ValueError("Query dimension mismatch")

        if not np.isfinite(query).all():
            raise ValueError("Non-finite query embedding")

        if np.linalg.norm(query) == 0:
            raise ValueError("Zero query embedding")

        query = query.reshape(1, -1)

        faiss.normalize_L2(query)

        k = min(top_k, self.size)

        scores, positions = self.index.search(query, k)

        results = []

        for position, score in zip(
            positions[0], scores[0]
        ):

            if position < 0:
                continue

            results.append(
                (
                    self.document_ids[position],
                    float(score)
                )
            )

        return results

    def save(self, directory):

        if self.index is None:
            raise RuntimeError("Index has not been built")

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(directory / "hnsw.faiss")
        )

        metadata = {
            "model_name": self.model_name,
            "document_count": self.size,
            "dimension": self.dimension,
            "document_ids": self.document_ids,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search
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

        obj = cls(
            m=metadata["m"],
            ef_construction=metadata["ef_construction"],
            ef_search=metadata["ef_search"]
        )

        obj.index = faiss.read_index(
            str(directory / "hnsw.faiss")
        )

        obj.document_ids = metadata["document_ids"]
        obj.model_name = metadata["model_name"]

        if obj.index.ntotal != obj.size:
            raise ValueError("Index count mismatch")

        if obj.size != metadata["document_count"]:
            raise ValueError("Metadata count mismatch")

        if obj.dimension != metadata["dimension"]:
            raise ValueError("Index dimension mismatch")

        if len(set(obj.document_ids)) != obj.size:
            raise ValueError("Duplicate document IDs")

        obj.set_ef_search(metadata["ef_search"])

        return obj


if __name__ == "__main__":

    root = Path(__file__).resolve().parents[1]

    dense_directory = root / "indexes" / "dense"

    with open(
        dense_directory / "metadata.json",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    embeddings = np.load(
        dense_directory / "embeddings.npy",
        allow_pickle=False
    )

    faiss.omp_set_num_threads(1)

    index = HNSWIndex()

    start = time.perf_counter()

    index.build(
        metadata["document_ids"],
        embeddings,
        metadata["model_name"]
    )

    build_time = time.perf_counter() - start

    print("Documents:", index.size)
    print("Dimension:", index.dimension)
    print("M:", index.m)
    print("efConstruction:", index.ef_construction)
    print("efSearch:", index.ef_search)

    print(f"Build time: {build_time:.4f} seconds")

    query = embeddings[0]

    start = time.perf_counter()

    results = index.search(query, top_k=5)

    latency = (time.perf_counter() - start) * 1000

    print("\nNearest documents:")

    for rank, (docid, score) in enumerate(results, 1):

        print(
            f"{rank}. Document {docid} | "
            f"Score: {score:.6f}"
        )

    print(f"\nSearch latency: {latency:.4f} ms")

    assert len(results) == 5

    assert np.isclose(
        results[0][1],
        1.0,
        atol=1e-5
    )

    directory = root / "indexes" / "hnsw"

    index.save(directory)

    restored = HNSWIndex.load(directory)

    restored_results = restored.search(
        query, top_k=5
    )

    assert restored.size == index.size
    assert restored.dimension == index.dimension

    assert [x[0] for x in results] == [
        x[0] for x in restored_results
    ]

    assert np.allclose(
        [x[1] for x in results],
        [x[1] for x in restored_results]
    )

    print("\nIndex saved successfully.")
    print("HNSW index checks passed.")