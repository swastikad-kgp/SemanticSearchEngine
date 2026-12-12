
import math
from collections import defaultdict
from pathlib import Path

from tokenizer import tokenize
from inverted_index import InvertedIndex


class BM25Search:

    def __init__(self, index, k1=1.5, b=0.75):

        if k1 <= 0:
            raise ValueError("k1 must be positive")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.index = index
        self.k1 = k1
        self.b = b

        self.idf = {}

        self._prepare()

    def _prepare(self):

        n = self.index.num_docs

        for term, postings in self.index.postings.items():

            df = len(postings)

            self.idf[term] = math.log(
                1 + (n - df + 0.5) / (df + 0.5)
            )

    def search(self, query, top_k=10):

        if top_k <= 0:
            return []

        if self.index.avg_doc_length == 0:
            return []

        tokens = set(tokenize(query))

        scores = defaultdict(float)

        avgdl = self.index.avg_doc_length

        for term in sorted(tokens):

            if term not in self.idf:
                continue

            idf = self.idf[term]

            postings = self.index.get_postings(term)

            for docid, tf in postings.items():

                dl = self.index.doc_lengths[docid]

                numerator = tf * (self.k1 + 1)

                denominator = tf + self.k1 * (
                    1 - self.b + self.b * dl / avgdl
                )

                scores[docid] += (
                    idf * numerator / denominator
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

    engine = BM25Search(index)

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
