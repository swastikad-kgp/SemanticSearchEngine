
import json
from collections import Counter, defaultdict
from pathlib import Path

from tokenizer import tokenize
from data_loader import load_corpus


class InvertedIndex:

    def __init__(self):

        self.postings = defaultdict(dict)
        self.doc_lengths = {}
        self.num_docs = 0
        self.avg_doc_length = 0.0

    def build(self, corpus):

        self.postings.clear()
        self.doc_lengths.clear()

        self.num_docs = len(corpus)

        for docid, document in corpus.items():

            text = (
                document.get("title", "") + " " +
                document.get("text", "")
            )

            tokens = tokenize(text)

            self.doc_lengths[docid] = len(tokens)

            frequencies = Counter(tokens)

            for term, frequency in frequencies.items():

                self.postings[term][docid] = frequency

        if self.num_docs:

            self.avg_doc_length = (
                sum(self.doc_lengths.values()) /
                self.num_docs
            )

        else:
            self.avg_doc_length = 0.0

    def document_frequency(self, term):

        return len(self.postings.get(term, {}))

    def term_frequency(self, term, docid):

        return self.postings.get(term, {}).get(docid, 0)

    def get_postings(self, term):

        return self.postings.get(term, {})

    def vocabulary_size(self):

        return len(self.postings)

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "postings": dict(self.postings),
            "doc_lengths": self.doc_lengths,
            "num_docs": self.num_docs,
            "avg_doc_length": self.avg_doc_length
        }

        with open(path, "w", encoding="utf-8") as f:

            json.dump(data, f)

    @classmethod
    def load(cls, path):

        with open(path, encoding="utf-8") as f:

            data = json.load(f)

        index = cls()

        index.postings = defaultdict(
            dict, data["postings"]
        )

        index.doc_lengths = data["doc_lengths"]
        index.num_docs = data["num_docs"]

        index.avg_doc_length = data["avg_doc_length"]

        return index


if __name__ == "__main__":

    import time

    corpus = load_corpus()

    index = InvertedIndex()

    start = time.perf_counter()

    index.build(corpus)

    elapsed = time.perf_counter() - start

    print("Documents indexed:", index.num_docs)

    print("Vocabulary size:", index.vocabulary_size())

    print("Average document length:",
          round(index.avg_doc_length, 2))

    print("Index construction time:",
          round(elapsed, 3), "seconds")

    terms = ["cancer", "protein", "brain", "cell"]

    for term in terms:

        print(
            f"Documents containing '{term}':",
            index.document_frequency(term)
        )

    path = (
        Path(__file__).resolve().parents[1]
        / "indexes" / "inverted_index.json"
    )

    index.save(path)

    print("\nIndex saved successfully.")

    restored = InvertedIndex.load(path)

    assert restored.num_docs == index.num_docs
    assert restored.postings == index.postings
    assert restored.doc_lengths == index.doc_lengths
    assert restored.avg_doc_length == index.avg_doc_length

    print("Index restoration checks passed.")
