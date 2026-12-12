import time

import pandas as pd
import matplotlib.pyplot as plt

from benchmark_hybrid import benchmark, summarize
from benchmark_hybrid import ROOT, RESULTS_DIR, CANDIDATE_K

from data_loader import load_dataset
from inverted_index import InvertedIndex
from bm25 import BM25Search
from hnsw_index import HNSWIndex
from embedding_engine import EmbeddingEngine
from hybrid_search import HybridSearch
from reranker import CrossEncoderReranker, RerankedSearch


def plot_comparison(summary):

    metrics = [
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]

    ax = summary.set_index("method")[metrics].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_ylabel("Score")
    ax.set_title("Retrieval and Reranking Quality")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "reranker_quality.png",
        dpi=200
    )

    plt.close()


def plot_latency(summary):

    plt.figure(figsize=(11, 6))

    plt.bar(
        summary["method"],
        summary["median_latency_ms"]
    )

    plt.ylabel("Median latency (ms)")
    plt.title("Search Latency Comparison")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "reranker_latency.png",
        dpi=200
    )

    plt.close()


def plot_tradeoff(summary):

    plt.figure(figsize=(10, 6))

    for _, row in summary.iterrows():

        x = row["median_latency_ms"]
        y = row["NDCG@10"]

        plt.scatter(x, y, s=90)

        plt.annotate(
            row["method"],
            (x, y),
            xytext=(5, 7),
            textcoords="offset points"
        )

    plt.xscale("log")
    plt.xlabel("Median latency (ms, log scale)")
    plt.ylabel("NDCG@10")
    plt.title("Retrieval Quality vs Latency")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "reranker_tradeoff.png",
        dpi=200
    )

    plt.close()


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

    print("\nLoading cross-encoder...")

    reranker = CrossEncoderReranker()

    print("Model:", reranker.model_name)
    print("Device:", reranker.device)

    frames = []

    for depth in [20, 50, 100]:

        print(f"\nCandidate depth: {depth}")

        search_engine = RerankedSearch(
            hybrid,
            reranker,
            corpus,
            candidate_k=depth
        )

        def search(query):

            return search_engine.search(
                query,
                top_k=10
            )

        print("Warming up...")

        for _ in range(3):

            search(
                "brain development magnetic resonance imaging"
            )

        start = time.perf_counter()

        frame = benchmark(
            f"Reranker-{depth}",
            search,
            queries,
            qrels
        )

        frames.append(frame)

        elapsed = time.perf_counter() - start

        print(f"Completed in {elapsed:.2f} seconds")

    reranker_results = pd.concat(
        frames,
        ignore_index=True
    )

    reranker_results.to_csv(
        RESULTS_DIR / "reranker_per_query.csv",
        index=False
    )

    summary = summarize(reranker_results)

    # Only compare metrics at cutoffs actually returned
    # by the reranking search.

    invalid_columns = [
        column for column in summary.columns
        if column.endswith("@20")
        or column.endswith("@100")
    ]

    summary = summary.drop(
        columns=invalid_columns
    )

    summary.to_csv(
        RESULTS_DIR / "reranker_summary.csv",
        index=False
    )

    previous = pd.read_csv(
        RESULTS_DIR / "hybrid_summary.csv"
    )

    columns = [
        "method",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10",
        "median_latency_ms"
    ]

    comparison = pd.concat(
        [
            previous[columns],
            summary[columns]
        ],
        ignore_index=True
    )

    comparison.to_csv(
        RESULTS_DIR / "final_comparison.csv",
        index=False
    )

    print("\nFinal comparison:\n")

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    plot_comparison(comparison)
    plot_latency(comparison)
    plot_tradeoff(comparison)

    print("\nResults and plots saved successfully.")


if __name__ == "__main__":

    main()