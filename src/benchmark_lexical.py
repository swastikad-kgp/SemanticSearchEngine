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
from metrics import evaluate_query


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CUTOFFS = [1, 5, 10, 20, 100]


def benchmark_engine(name, engine, queries, qrels):

    records = []
    latencies = []

    # Warm-up queries, excluded from timing
    for query in list(queries.values())[:5]:
        engine.search(query, top_k=max(CUTOFFS))

    for qid, query in tqdm(
        queries.items(),
        total=len(queries),
        desc=name
    ):

        start = time.perf_counter()

        results = engine.search(
            query,
            top_k=max(CUTOFFS)
        )

        elapsed = time.perf_counter() - start

        latency_ms = elapsed * 1000
        latencies.append(latency_ms)

        ranked_ids = [
            docid for docid, score in results
        ]

        relevance = qrels.get(qid, {})

        record = {
            "model": name,
            "query_id": qid,
            "latency_ms": latency_ms
        }

        for k in CUTOFFS:

            scores = evaluate_query(
                ranked_ids,
                relevance,
                k=k
            )

            record.update(scores)

        records.append(record)

    df = pd.DataFrame(records)

    metric_columns = [
        column for column in df.columns
        if "@" in column
    ]

    summary = {
        "model": name,
        "queries": len(queries)
    }

    for column in metric_columns:

        summary[column] = df[column].mean()

    summary["mean_latency_ms"] = np.mean(latencies)
    summary["median_latency_ms"] = np.median(latencies)
    summary["p95_latency_ms"] = np.percentile(
        latencies, 95
    )

    summary["p99_latency_ms"] = np.percentile(
        latencies, 99
    )

    summary["queries_per_second"] = (
        len(latencies) / (sum(latencies) / 1000)
    )

    return df, summary


def plot_retrieval_quality(summary):

    columns = [
        "Precision@10",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]

    ax = summary.set_index("model")[columns].T.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#4472C4", "#2CA58D"],
        width=0.7
    )

    ax.set_title("Lexical Retrieval Quality on SciFact")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation metric")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(title="Search engine")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "lexical_quality.png",
        dpi=200
    )

    plt.close()


def plot_recall(summary):

    plt.figure(figsize=(9, 5))

    for _, row in summary.iterrows():

        values = [
            row[f"Recall@{k}"]
            for k in CUTOFFS
        ]

        plt.plot(
            CUTOFFS,
            values,
            marker="o",
            linewidth=2,
            label=row["model"]
        )

    plt.xscale("log")
    plt.xticks(CUTOFFS, CUTOFFS)

    plt.xlabel("Number of retrieved documents (K)")
    plt.ylabel("Recall@K")
    plt.title("Recall Across Retrieval Depths")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "lexical_recall.png",
        dpi=200
    )

    plt.close()


def plot_latency(summary):

    columns = [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms"
    ]

    data = summary.set_index("model")[columns].T

    data.index = [
        "Mean",
        "Median",
        "P95",
        "P99"
    ]

    ax = data.plot(
        kind="bar",
        figsize=(9, 5),
        color=["#4472C4", "#2CA58D"]
    )

    ax.set_title("Lexical Search Latency")
    ax.set_ylabel("Milliseconds")

    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "lexical_latency.png",
        dpi=200
    )

    plt.close()


def plot_latency_distribution(details):

    plt.figure(figsize=(9, 5))

    for name, group in details.groupby("model"):

        values = np.sort(
            group["latency_ms"].to_numpy()
        )

        cumulative = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        plt.plot(
            values,
            cumulative,
            linewidth=2,
            label=name
        )

    plt.xlabel("Search latency (ms)")
    plt.ylabel("Fraction of queries")
    plt.title("Cumulative Search Latency Distribution")

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "lexical_latency_distribution.png",
        dpi=200
    )

    plt.close()


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading SciFact dataset...")

    corpus, queries, qrels = load_dataset()

    queries = {
        qid: query
        for qid, query in queries.items()
        if qid in qrels
    }

    if not corpus or not queries:
        raise ValueError("Empty benchmark dataset")

    print("Documents:", len(corpus))
    print("Evaluation queries:", len(queries))

    print("\nBuilding inverted index...")

    index = InvertedIndex()

    start = time.perf_counter()
    index.build(corpus)

    index_time = time.perf_counter() - start

    print(f"Index construction: {index_time:.4f} seconds")

    engine_classes = {
        "TF-IDF": TFIDFSearch,
        "BM25": BM25Search
    }

    all_details = []
    all_summaries = []

    for name, engine_class in engine_classes.items():

        print(f"\nPreparing {name}...")

        start = time.perf_counter()

        engine = engine_class(index)

        preparation_time = time.perf_counter() - start

        print(
            f"Preparation: {preparation_time:.4f} seconds"
        )

        details, summary = benchmark_engine(
            name,
            engine,
            queries,
            qrels
        )

        summary["index_build_seconds"] = index_time

        summary["preparation_seconds"] = (
            preparation_time
        )

        all_details.append(details)
        all_summaries.append(summary)

    details_df = pd.concat(
        all_details,
        ignore_index=True
    )

    summary_df = pd.DataFrame(all_summaries)

    details_df.to_csv(
        RESULTS_DIR / "lexical_per_query.csv",
        index=False
    )

    summary_df.to_csv(
        RESULTS_DIR / "lexical_summary.csv",
        index=False
    )

    plot_retrieval_quality(summary_df)
    plot_recall(summary_df)
    plot_latency(summary_df)
    plot_latency_distribution(details_df)

    display_columns = [
        "model",
        "Precision@10",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10",
        "mean_latency_ms",
        "p95_latency_ms",
        "queries_per_second"
    ]

    print("\nBENCHMARK RESULTS\n")

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nAll benchmark results saved successfully.")


if __name__ == "__main__":

    main()