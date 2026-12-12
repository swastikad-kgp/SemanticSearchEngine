
import math
from collections import Counter, defaultdict
from pathlib import Path

from tokenizer import tokenize
from inverted_index import InvertedIndex


class TFIDFSearch:

    def __init__(self, index):

        self.index = index
        self.idf = {}
        self.doc_norms = defaultdict(float)

        self._prepare()

    def _prepare(self):

        n = self.index.num_docs

        for term, postings in self.index.postings.items():

            df = len(postings)

            idf = math.log((n + 1) / (df + 1)) + 1

            self.idf[term] = idf

            for docid, frequency in postings.items():

                weight = (1 + math.log(frequency)) * idf

                self.doc_norms[docid] += weight ** 2

        for docid in self.doc_norms:

            self.doc_norms[docid] = math.sqrt(
                self.doc_norms[docid]
            )

    def search(self, query, top_k=10):

        if top_k <= 0:
            return []

        tokens = tokenize(query)

        frequencies = Counter(tokens)

        scores = defaultdict(float)

        query_norm = 0.0

        for term, frequency in frequencies.items():

            if term not in self.idf:
                continue

            idf = self.idf[term]

            query_weight = (
                1 + math.log(frequency)
            ) * idf

            query_norm += query_weight ** 2

            postings = self.index.get_postings(term)

            for docid, tf in postings.items():

                doc_weight = (1 + math.log(tf)) * idf

                scores[docid] += query_weight * doc_weight

        query_norm = math.sqrt(query_norm)

        if query_norm == 0:
            return []

        for docid in scores:

            scores[docid] /= (
                query_norm * self.doc_norms[docid]
            )

        ranked = sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )

        return ranked[:top_k]


if __name__ == "__main__":

    import time

    path = (
        Path(__file__).resolve().parents[1]
        / "indexes" / "inverted_index.json"
    )

    index = InvertedIndex.load(path)

    start = time.perf_counter()

    engine = TFIDFSearch(index)

    print("Preparation time:",
          round(time.perf_counter() - start, 4),
          "seconds")

    query = "brain development magnetic resonance imaging"

    start = time.perf_counter()

    results = engine.search(query, top_k=5)

    elapsed = time.perf_counter() - start

    print("\nQuery:", query)

    for rank, (docid, score) in enumerate(results, 1):

        print(
            f"{rank}. Document {docid} | Score: {score:.6f}"
        )

    print("\nSearch latency:",
          round(elapsed * 1000, 3), "ms")
