
import math


def unique_top_k(ranked_ids, k):

    if k <= 0:
        return []

    seen = set()
    results = []

    for docid in ranked_ids:

        if docid not in seen:

            results.append(docid)
            seen.add(docid)

        if len(results) == k:
            break

    return results


def precision_at_k(ranked_ids, relevance, k=10):

    if k <= 0:
        return 0.0

    ranked = unique_top_k(ranked_ids, k)

    hits = sum(
        relevance.get(docid, 0) > 0
        for docid in ranked
    )

    return hits / k


def recall_at_k(ranked_ids, relevance, k=10):

    total_relevant = sum(
        grade > 0 for grade in relevance.values()
    )

    if total_relevant == 0:
        return 0.0

    ranked = unique_top_k(ranked_ids, k)

    hits = sum(
        relevance.get(docid, 0) > 0
        for docid in ranked
    )

    return hits / total_relevant


def reciprocal_rank_at_k(ranked_ids, relevance, k=10):

    ranked = unique_top_k(ranked_ids, k)

    for rank, docid in enumerate(ranked, 1):

        if relevance.get(docid, 0) > 0:

            return 1.0 / rank

    return 0.0


def dcg_at_k(ranked_ids, relevance, k=10):

    ranked = unique_top_k(ranked_ids, k)

    score = 0.0

    for rank, docid in enumerate(ranked, 1):

        grade = max(0, relevance.get(docid, 0))

        gain = 2 ** grade - 1

        score += gain / math.log2(rank + 1)

    return score


def ndcg_at_k(ranked_ids, relevance, k=10):

    if k <= 0:
        return 0.0

    ideal_ranking = sorted(
        relevance,
        key=lambda docid: relevance[docid],
        reverse=True
    )

    ideal_dcg = dcg_at_k(
        ideal_ranking, relevance, k
    )

    if ideal_dcg == 0:
        return 0.0

    actual_dcg = dcg_at_k(
        ranked_ids, relevance, k
    )

    return actual_dcg / ideal_dcg


def average_precision_at_k(
    ranked_ids, relevance, k=10
):

    if k <= 0:
        return 0.0

    total_relevant = sum(
        grade > 0 for grade in relevance.values()
    )

    if total_relevant == 0:
        return 0.0

    ranked = unique_top_k(ranked_ids, k)

    hits = 0
    precision_sum = 0.0

    for rank, docid in enumerate(ranked, 1):

        if relevance.get(docid, 0) > 0:

            hits += 1

            precision_sum += hits / rank

    return precision_sum / min(total_relevant, k)


def evaluate_query(ranked_ids, relevance, k=10):

    return {
        f"Precision@{k}": precision_at_k(
            ranked_ids, relevance, k
        ),

        f"Recall@{k}": recall_at_k(
            ranked_ids, relevance, k
        ),

        f"MRR@{k}": reciprocal_rank_at_k(
            ranked_ids, relevance, k
        ),

        f"NDCG@{k}": ndcg_at_k(
            ranked_ids, relevance, k
        ),

        f"MAP@{k}": average_precision_at_k(
            ranked_ids, relevance, k
        )
    }


if __name__ == "__main__":

    ranked_ids = ["D1", "D3", "D2", "D4"]

    relevance = {
        "D1": 2,
        "D2": 1,
        "D5": 1
    }

    results = evaluate_query(
        ranked_ids, relevance, k=4
    )

    for metric, value in results.items():

        print(f"{metric}: {value:.6f}")
