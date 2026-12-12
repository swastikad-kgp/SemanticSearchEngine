import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_dataset
from embedding_engine import EmbeddingEngine
from vector_index import VectorIndex
from hnsw_index import HNSWIndex
from metrics import evaluate_query


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

EF_VALUES = [8, 16, 32, 64, 128, 256]

TOP_K = 10

REPEATS = 3


def benchmark_search(
    name,
    searcher,
    query_vectors,
    qrels,
    exact_rankings=None
):

    rows = []
    rankings = {}

    # Warm up the search implementation
    for vector in list(query_vectors.values())[:10]:

        searcher.search(vector, top_k=TOP_K)

    for qid, vector in query_vectors.items():

        timings = []

        for _ in range(REPEATS):

            start = time.perf_counter()

            results = searcher.search(
                vector,
                top_k=TOP_K
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed)

        ranked_ids = [
            docid for docid, score in results
        ]

        rankings[qid] = ranked_ids

        metrics = evaluate_query(
            ranked_ids,
            qrels[qid],
            k=TOP_K
        )

        if exact_rankings is None:

            neighbor_recall = 1.0

        else:

            reference = set(exact_rankings[qid])

            overlap = len(
                reference.intersection(ranked_ids)
            )

            neighbor_recall = (
                overlap / len(reference)
                if reference else 0.0
            )

        rows.append({
            "method": name,
            "query_id": qid,
            "latency_ms": np.median(timings),
            "neighbor_recall": neighbor_recall,
            **metrics
        })

    return pd.DataFrame(rows), rankings


def summarize(frame):

    latencies = frame["latency_ms"]

    summary = {
        "method": frame["method"].iloc[0],

        "queries": len(frame),

        "neighbor_recall":
            frame["neighbor_recall"].mean(),

        "mean_latency_ms":
            latencies.mean(),

        "median_latency_ms":
            latencies.median(),

        "p95_latency_ms":
            latencies.quantile(0.95),

        "p99_latency_ms":
            latencies.quantile(0.99)
    }

    for metric in [
        "Precision@10",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]:

        summary[metric] = frame[metric].mean()

    return summary


def create_plots(summary):

    exact = summary.iloc[0]

    approximate = summary.iloc[1:].copy()

    ef = EF_VALUES

    # Plot 1: nearest-neighbor recall

    plt.figure(figsize=(9, 5))

    plt.plot(
        ef,
        approximate["neighbor_recall"],
        marker="o",
        label="HNSW"
    )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Exact search"
    )

    plt.xscale("log", base=2)
    plt.xticks(ef, ef)

    plt.xlabel("efSearch")
    plt.ylabel("Nearest-neighbor recall@10")
    plt.title("HNSW Approximation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "hnsw_neighbor_recall.png",
        dpi=160
    )

    plt.close()

    # Plot 2: search latency

    plt.figure(figsize=(9, 5))

    plt.plot(
        ef,
        approximate["median_latency_ms"],
        marker="o",
        label="HNSW median latency"
    )

    plt.plot(
        ef,
        approximate["p95_latency_ms"],
        marker="s",
        label="HNSW P95 latency"
    )

    plt.axhline(
        exact["median_latency_ms"],
        linestyle="--",
        label="Exact median latency"
    )

    plt.xscale("log", base=2)
    plt.xticks(ef, ef)

    plt.xlabel("efSearch")
    plt.ylabel("Latency (ms)")
    plt.title("HNSW Search Latency")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "hnsw_latency.png",
        dpi=160
    )

    plt.close()

    # Plot 3: speed-accuracy trade-off

    plt.figure(figsize=(9, 5))

    plt.plot(
        approximate["median_latency_ms"],
        approximate["neighbor_recall"],
        marker="o"
    )

    for value, (_, row) in zip(
        ef, approximate.iterrows()
    ):

        plt.annotate(
            f"ef={value}",
            (
                row["median_latency_ms"],
                row["neighbor_recall"]
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.scatter(
        exact["median_latency_ms"],
        1.0,
        marker="*",
        s=180,
        label="Exact search"
    )

    plt.xlabel("Median latency (ms)")
    plt.ylabel("Nearest-neighbor recall@10")
    plt.title("Speed-Accuracy Trade-off")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "hnsw_speed_accuracy.png",
        dpi=160
    )

    plt.close()

    # Plot 4: relevance quality

    plt.figure(figsize=(9, 5))

    for metric in [
        "NDCG@10",
        "MRR@10",
        "Recall@10",
        "MAP@10"
    ]:

        plt.plot(
            ef,
            approximate[metric],
            marker="o",
            label=metric
        )

    plt.xscale("log", base=2)
    plt.xticks(ef, ef)

    plt.xlabel("efSearch")
    plt.ylabel("Metric score")
    plt.title("HNSW Retrieval Relevance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "hnsw_relevance_quality.png",
        dpi=160
    )

    plt.close()


def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.omp_set_num_threads(1)

    corpus, queries, qrels = load_dataset()

    print("Documents:", len(corpus))
    print("Queries:", len(queries))

    exact = VectorIndex.load(
        ROOT / "indexes" / "dense"
    )

    hnsw = HNSWIndex.load(
        ROOT / "indexes" / "hnsw"
    )

    with open(
        ROOT / "indexes" / "dense" / "metadata.json",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    assert exact.size == hnsw.size
    assert exact.dimension == hnsw.dimension

    assert metadata["document_ids"] == hnsw.document_ids

    assert metadata["model_name"] == hnsw.model_name

    print("\nLoading embedding engine...")

    engine = EmbeddingEngine()

    print("\nPrecomputing query embeddings...")

    query_vectors = {}

    for qid, query in queries.items():

        if qid in qrels:

            query_vectors[qid] = (
                engine.encode_query(query)
            )

    if not query_vectors:

        raise ValueError("No evaluable queries")

    print(
        "Encoded queries:",
        len(query_vectors)
    )

    frames = []
    summaries = []

    print("\nBenchmarking exact search...")

    frame, exact_rankings = benchmark_search(
        "Exact",
        exact,
        query_vectors,
        qrels
    )

    frames.append(frame)
    summaries.append(summarize(frame))

    for ef in EF_VALUES:

        print(f"Benchmarking HNSW efSearch={ef}...")

        hnsw.set_ef_search(ef)

        frame, _ = benchmark_search(
            f"HNSW-{ef}",
            hnsw,
            query_vectors,
            qrels,
            exact_rankings
        )

        frames.append(frame)
        summaries.append(summarize(frame))

    summary = pd.DataFrame(summaries)

    baseline_latency = (
        summary.iloc[0]["median_latency_ms"]
    )

    summary["speedup"] = (
        baseline_latency /
        summary["median_latency_ms"]
    )

    exact_bytes = (
        ROOT / "indexes" / "dense" / "embeddings.npy"
    ).stat().st_size

    hnsw_bytes = (
        ROOT / "indexes" / "hnsw" / "hnsw.faiss"
    ).stat().st_size

    storage = pd.DataFrame([
        {
            "method": "Exact",
            "index_bytes": exact_bytes
        },
        {
            "method": "HNSW",
            "index_bytes": hnsw_bytes
        }
    ])

    storage.to_csv(
        RESULTS / "hnsw_storage.csv",
        index=False
    )

    pd.concat(
        frames,
        ignore_index=True
    ).to_csv(
        RESULTS / "hnsw_per_query.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "hnsw_summary.csv",
        index=False
    )

    create_plots(summary)

    print("\nBenchmark results:\n")

    columns = [
        "method",
        "neighbor_recall",
        "NDCG@10",
        "Recall@10",
        "median_latency_ms",
        "speedup"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nIndex storage:")

    print(storage.to_string(index=False))

    print("\nResults and plots saved successfully.")


if __name__ == "__main__":

    main()