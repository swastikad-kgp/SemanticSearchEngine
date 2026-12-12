
import json
import csv
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "scifact"


def load_corpus():

    corpus = {}

    with open(DATA_DIR / "corpus.jsonl",
              encoding="utf-8") as f:

        for line in f:
            doc = json.loads(line)

            corpus[str(doc["_id"])] = {
                "title": doc.get("title", ""),
                "text": doc["text"]
            }

    return corpus


def load_queries():

    queries = {}

    with open(DATA_DIR / "queries.jsonl",
              encoding="utf-8") as f:

        for line in f:
            query = json.loads(line)

            queries[str(query["_id"])] = query["text"]

    return queries


def load_qrels(split="test"):

    if split not in ("train", "test"):
        raise ValueError("Invalid dataset split")

    qrels = {}

    path = DATA_DIR / "qrels" / f"{split}.tsv"

    with open(path, encoding="utf-8", newline="") as f:

        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:

            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            score = int(row["score"])

            if qid not in qrels:
                qrels[qid] = {}

            qrels[qid][docid] = score

    return qrels


def load_dataset(split="test"):

    corpus = load_corpus()
    queries = load_queries()
    qrels = load_qrels(split)

    queries = {
        qid: queries[qid]
        for qid in qrels
    }

    for qid, documents in qrels.items():

        for docid in documents:

            if docid not in corpus:
                raise ValueError(
                    f"Missing document: {docid}"
                )

    return corpus, queries, qrels


if __name__ == "__main__":

    corpus, queries, qrels = load_dataset()

    print("Dataset: SciFact")
    print("Documents:", len(corpus))
    print("Test queries:", len(queries))
    print("Relevance judgments:",
          sum(len(docs) for docs in qrels.values()))

    docid = next(iter(corpus))

    print("\nSample document:")
    print("ID:", docid)
    print("Title:", corpus[docid]["title"])
    print("Text:", corpus[docid]["text"][:400])

    qid = next(iter(queries))

    print("\nSample query:")
    print("ID:", qid)
    print("Query:", queries[qid])
    print("Relevant documents:", qrels[qid])
