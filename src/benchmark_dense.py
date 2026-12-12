
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from data_loader import load_dataset
from embedding_engine import EmbeddingEngine
from vector_index import VectorIndex
from metrics import evaluate_query
from inverted_index import InvertedIndex
from tfidf import TFIDFSearch
from bm25 import BM25Search


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"

DENSE_DIR = ROOT / "indexes" / "dense"

LEXICAL_PATH = ROOT / "indexes" / "inverted_index.json"

CUTOFFS = [5, 10, 20, 100]


def benchmark_search(name, search_function, queries, qrels):

    records = []

    for qid in tqdm(queries, desc=name):

        query = queries[qid]

        start = time.perf_counter()

        results, encoding_ms, retrieval_ms = search_function(
            query
        )

        total_ms = (
            time.perf_counter() - start
        ) * 1000

        ranked_ids = [
            docid for docid, score in results
        ]

        record = {
            "model": name,
            "query_id": qid,
            "encoding_ms": encoding_ms,
            "retrieval_ms": retrieval_ms,
            "total_latency_ms": total_ms
        }

        for k in CUTOFFS:

            record.update(
                evaluate_query(
                    ranked_ids,
                    qrels[qid],
                    k=k
                )
            )

        records.append(record)

    return pd.DataFrame(records)


def summarize(frame):

    summaries = []

    for name, group in frame.groupby(
        "model", sort=False
    ):

        row = {"model": name}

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

        latencies = group["total_latency_ms"]

        row["mean_encoding_ms"] = (
            group["encoding_ms"].mean()
        )

        row["mean_retrieval_ms"] = (
            group["retrieval_ms"].mean()
        )

        row["mean_latency_ms"] = latencies.mean()

        row["median_latency_ms"] = latencies.median()

        row["p95_latency_ms"] = np.percentile(
            latencies, 95
        )

        row["p99_latency_ms"] = np.percentile(
            latencies, 99
        )

        row["queries_per_second"] = (
            1000 / latencies.mean()
        )

        summaries.append(row)

    return pd.DataFrame(summaries)


def create_plots(summary):

    models = summary.set_index("model")

    metrics = [
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10"
    ]

    ax = models[metrics].plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75
    )

    ax.set_title(
        "Lexical vs Dense Retrieval Quality"
    )

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1)

    ax.set_xlabel("Retrieval method")

    ax.tick_params(axis="x", rotation=0)

    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dense_quality_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for _, row in summary.iterrows():

        recalls = [
            row[f"Recall@{k}"]
            for k in CUTOFFS
        ]

        plt.plot(
            CUTOFFS,
            recalls,
            marker="o",
            label=row["model"]
        )

    plt.xlabel("Number of retrieved documents")

    plt.ylabel("Recall")

    plt.title("Recall Across Retrieval Cutoffs")

    plt.ylim(0, 1.05)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dense_recall_comparison.png",
        dpi=200
    )

    plt.close()

    ax = models[
        ["mean_encoding_ms", "mean_retrieval_ms"]
    ].plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6)
    )

    ax.set_title("Search Latency Breakdown")

    ax.set_ylabel("Mean latency (ms)")

    ax.set_xlabel("Retrieval method")

    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dense_latency_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for _, row in summary.iterrows():

        x = row["mean_latency_ms"]

        y = row["NDCG@10"]

        plt.scatter(x, y, s=100)

        plt.annotate(
            row["model"],
            (x, y),
            xytext=(7, 7),
            textcoords="offset points"
        )

    plt.xlabel("Mean end-to-end latency (ms)")

    plt.ylabel("NDCG@10")

    plt.title("Retrieval Quality vs Search Latency")

    plt.ylim(0, 1.05)

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dense_quality_latency_tradeoff.png",
        dpi=200
    )

    plt.close()


def main():

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    corpus, queries, qrels = load_dataset()

    queries = {
        qid: query
        for qid, query in queries.items()
        if qid in qrels
    }

    print("Documents:", len(corpus))
    print("Evaluation queries:", len(queries))

    lexical_index = InvertedIndex.load(
        LEXICAL_PATH
    )

    tfidf = TFIDFSearch(lexical_index)

    bm25 = BM25Search(lexical_index)

    dense_index = VectorIndex.load(
        DENSE_DIR
    )

    if set(dense_index.document_ids) != set(corpus):
        raise ValueError(
            "Dense index does not match corpus IDs"
        )

    engine = EmbeddingEngine(
        model_name=dense_index.model_name
    )

    if engine.dimension != dense_index.dimension:
        raise ValueError(
            "Embedding dimension mismatch"
        )

    def tfidf_search(query):

        start = time.perf_counter()

        results = tfidf.search(
            query, top_k=100
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return results, 0.0, elapsed

    def bm25_search(query):

        start = time.perf_counter()

        results = bm25.search(
            query, top_k=100
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return results, 0.0, elapsed

    def dense_search(query):

        start = time.perf_counter()

        embedding = engine.encode_query(query)

        encoding_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        results = dense_index.search(
            embedding, top_k=100
        )

        retrieval_ms = (
            time.perf_counter() - start
        ) * 1000

        return results, encoding_ms, retrieval_ms

    methods = [
        ("TF-IDF", tfidf_search),
        ("BM25", bm25_search),
        ("MiniLM Dense", dense_search)
    ]

    # Warm up all search methods before timing.

    warmup_query = "scientific research and evidence"

    for name, search_function in methods:

        for _ in range(5):

            search_function(warmup_query)

    frames = []

    for name, search_function in methods:

        frame = benchmark_search(
            name,
            search_function,
            queries,
            qrels
        )

        frames.append(frame)

    combined = pd.concat(
        frames, ignore_index=True
    )

    summary = summarize(combined)

    combined.to_csv(
        RESULTS_DIR / "dense_per_query.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "dense_summary.csv",
        index=False
    )

    create_plots(summary)

    columns = [
        "model",
        "Recall@10",
        "MRR@10",
        "NDCG@10",
        "MAP@10",
        "mean_latency_ms",
        "p95_latency_ms"
    ]

    print("\nRetrieval benchmark results:\n")

    print(
        summary[columns].round(4).to_string(
            index=False
        )
    )

    print("\nResults and plots saved successfully.")


if __name__ == "__main__":

    main()
