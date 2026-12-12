import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from data_loader import load_dataset
from inverted_index import InvertedIndex
from tfidf import TFIDFSearch
from bm25 import BM25Search
from embedding_engine import EmbeddingEngine
from hnsw_index import HNSWIndex
from hybrid_search import HybridSearch
from metrics import evaluate_query


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"

CUTOFFS = [5, 10, 20, 100]

CANDIDATE_K = 100


def benchmark(method, search, queries, qrels):

    rows = []

    for qid, query in tqdm(
        queries.items(),
        desc=method
    ):

        start = time.perf_counter()

        results = search(query)

        latency = (
            time.perf_counter() - start
        ) * 1000

        ranked_ids = [
            docid for docid, score in results
        ]

        row = {
            "method": method,
            "query_id": qid,
            "latency_ms": latency
        }

        relevance = qrels.get(qid, {})

        for k in CUTOFFS:

            row.update(
                evaluate_query(
                    ranked_ids,
                    relevance,
                    k=k
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarize(results):

    rows = []

    for method, group in results.groupby(
        "method", sort=False
    ):

        row = {
            "method": method,
            "queries": len(group)
        }

        for k in CUTOFFS:

            for metric in [
                "Precision",
                "Recall",
                "MRR",
                "NDCG",
                "MAP"
            ]:

                column = f"{metric}@{k}"

                row[column] = group[column].mean()

        latency = group["latency_ms"]

        row["mean_latency_ms"] = latency.mean()

        row["median_latency_ms"] = latency.median()

        row["p95_latency_ms"] = np.percentile(
            latency, 95
        )

        row["p99_latency_ms"] = np.percentile(
            latency, 99
        )

        row["queries_per_second"] = (
            1000 / latency.mean()
        )

        rows.append(row)

    return pd.DataFrame(rows)


def plot_quality(summary):

    metrics = [
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]

    ax = summary.set_index("method")[
        metrics
    ].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title(
        "Retrieval Quality Comparison on SciFact"
    )

    ax.set_ylabel("Score")

    ax.set_xlabel("Retrieval Method")

    ax.set_ylim(0, 1)

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hybrid_quality.png",
        dpi=180
    )

    plt.close()


def plot_recall(summary):

    plt.figure(figsize=(10, 6))

    for _, row in summary.iterrows():

        recall = [
            row[f"Recall@{k}"]
            for k in CUTOFFS
        ]

        plt.plot(
            CUTOFFS,
            recall,
            marker="o",
            label=row["method"]
        )

    plt.title("Recall Across Retrieval Depths")

    plt.xlabel("Number of Retrieved Documents")

    plt.ylabel("Recall")

    plt.xscale("log")

    plt.xticks(CUTOFFS, CUTOFFS)

    plt.ylim(0, 1.05)

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hybrid_recall.png",
        dpi=180
    )

    plt.close()


def plot_latency(summary):

    columns = [
        "median_latency_ms",
        "p95_latency_ms"
    ]

    ax = summary.set_index("method")[
        columns
    ].plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "End-to-End Search Latency"
    )

    ax.set_ylabel("Latency (ms)")

    ax.set_xlabel("Retrieval Method")

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hybrid_latency.png",
        dpi=180
    )

    plt.close()


def plot_tradeoff(summary):

    plt.figure(figsize=(10, 6))

    for _, row in summary.iterrows():

        x = row["median_latency_ms"]

        y = row["NDCG@10"]

        plt.scatter(x, y, s=100)

        plt.annotate(
            row["method"],
            (x, y),
            xytext=(7, 7),
            textcoords="offset points"
        )

    plt.xlabel("Median End-to-End Latency (ms)")

    plt.ylabel("NDCG@10")

    plt.title("Retrieval Quality–Latency Trade-off")

    plt.grid(alpha=0.3)

    plt.margins(x=0.25, y=0.2)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hybrid_tradeoff.png",
        dpi=180
    )

    plt.close()


def compare_queries(results):

    comparison = results.pivot(
        index="query_id",
        columns="method",
        values="NDCG@10"
    )

    comparison["hybrid_vs_bm25"] = (
        comparison["Hybrid RRF"]
        - comparison["BM25"]
    )

    comparison["hybrid_vs_dense"] = (
        comparison["Hybrid RRF"]
        - comparison["MiniLM HNSW"]
    )

    comparison.to_csv(
        RESULTS_DIR / "hybrid_query_comparison.csv"
    )

    rows = []

    for baseline, column in [
        ("BM25", "hybrid_vs_bm25"),
        ("MiniLM HNSW", "hybrid_vs_dense")
    ]:

        difference = comparison[column]

        ties = np.isclose(
            difference,
            0,
            atol=1e-9,
            rtol=0
        )

        rows.append({
            "baseline": baseline,
            "improved": int(
                ((difference > 0) & ~ties).sum()
            ),
            "unchanged": int(ties.sum()),
            "worse": int(
                ((difference < 0) & ~ties).sum()
            ),
            "mean_ndcg_difference": difference.mean()
        })

    analysis = pd.DataFrame(rows)

    analysis.to_csv(
        RESULTS_DIR / "hybrid_win_loss.csv",
        index=False
    )

    return analysis


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    corpus, queries, qrels = load_dataset()

    print("Documents:", len(corpus))

    print("Queries:", len(queries))

    print("\nLoading indexes...")

    inverted = InvertedIndex.load(
        ROOT / "indexes" / "inverted_index.json"
    )

    tfidf = TFIDFSearch(inverted)

    bm25 = BM25Search(inverted)

    hnsw = HNSWIndex.load(
        ROOT / "indexes" / "hnsw"
    )

    hnsw.set_ef_search(128)

    print("\nLoading embedding engine...")

    engine = EmbeddingEngine()

    hybrid = HybridSearch(
        bm25,
        hnsw,
        engine,
        candidate_k=CANDIDATE_K,
        rrf_k=60,
        lexical_weight=1.0,
        dense_weight=1.0
    )

    def tfidf_search(query):

        return tfidf.search(
            query,
            top_k=CANDIDATE_K
        )

    def bm25_search(query):

        return bm25.search(
            query,
            top_k=CANDIDATE_K
        )

    def dense_search(query):

        embedding = engine.encode_query(query)

        return hnsw.search(
            embedding,
            top_k=CANDIDATE_K
        )

    def hybrid_search(query):

        return hybrid.search(
            query,
            top_k=CANDIDATE_K
        )

    methods = {
        "TF-IDF": tfidf_search,
        "BM25": bm25_search,
        "MiniLM HNSW": dense_search,
        "Hybrid RRF": hybrid_search
    }

    print("\nWarming up search engines...")

    warmup_query = (
        "brain development magnetic resonance imaging"
    )

    for search in methods.values():

        for _ in range(3):

            search(warmup_query)

    print("\nStarting benchmark...")

    frames = []

    for method, search in methods.items():

        frame = benchmark(
            method,
            search,
            queries,
            qrels
        )

        frames.append(frame)

    results = pd.concat(
        frames,
        ignore_index=True
    )

    results.to_csv(
        RESULTS_DIR / "hybrid_per_query.csv",
        index=False
    )

    summary = summarize(results)

    summary.to_csv(
        RESULTS_DIR / "hybrid_summary.csv",
        index=False
    )

    print("\nBenchmark results:\n")

    columns = [
        "method",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10",
        "median_latency_ms",
        "p95_latency_ms"
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    analysis = compare_queries(results)

    print("\nQuery-level comparison:\n")

    print(
        analysis.round(4).to_string(index=False)
    )

    plot_quality(summary)

    plot_recall(summary)

    plot_latency(summary)

    plot_tradeoff(summary)

    print("\nResults and plots saved successfully.")


if __name__ == "__main__":

    main()