from pathlib import Path

import faiss

from download_data import download_dataset
from data_loader import load_dataset
from inverted_index import InvertedIndex
from embedding_engine import EmbeddingEngine
from vector_index import VectorIndex
from hnsw_index import HNSWIndex

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "scifact"
INDEX_DIR = ROOT / "indexes"

LEXICAL_PATH = INDEX_DIR / "inverted_index.json"
DENSE_DIR = INDEX_DIR / "dense"
HNSW_DIR = INDEX_DIR / "hnsw"

def prepare_resources():

    required_data = [
        DATA_DIR / "corpus.jsonl",
        DATA_DIR / "queries.jsonl",
        DATA_DIR / "qrels" / "test.tsv"
    ]

    if not all(path.is_file() for path in required_data):

        print("Downloading SciFact dataset...")
        download_dataset()

    corpus, queries, qrels = load_dataset()

    # Load or construct the inverted index

    if LEXICAL_PATH.is_file():

        inverted = InvertedIndex.load(LEXICAL_PATH)

    else:

        print("Building inverted index...")

        inverted = InvertedIndex()
        inverted.build(corpus)
        inverted.save(LEXICAL_PATH)

    # Initialize the embedding model

    engine = EmbeddingEngine(batch_size=16)

    # Load or construct the dense vector index

    dense_files = [
        DENSE_DIR / "embeddings.npy",
        DENSE_DIR / "metadata.json"
    ]

    if all(path.is_file() for path in dense_files):

        vector = VectorIndex.load(DENSE_DIR)

    else:

        print("Generating document embeddings...")

        document_ids, embeddings = engine.encode_corpus(
            corpus
        )

        vector = VectorIndex()

        vector.build(
            document_ids,
            embeddings,
            engine.model_name
        )

        vector.save(DENSE_DIR)

    # Load or construct the HNSW index

    hnsw_files = [
        HNSW_DIR / "hnsw.faiss",
        HNSW_DIR / "metadata.json"
    ]

    if all(path.is_file() for path in hnsw_files):

        hnsw = HNSWIndex.load(HNSW_DIR)

    else:

        print("Building HNSW index...")

        faiss.omp_set_num_threads(1)

        hnsw = HNSWIndex(
            m=32,
            ef_construction=200,
            ef_search=128
        )

        hnsw.build(
            vector.document_ids,
            vector.embeddings,
            vector.model_name
        )

        hnsw.save(HNSW_DIR)

    hnsw.set_ef_search(128)

    # Validate consistency across indexes

    if inverted.num_docs != len(corpus):
        raise ValueError("Inverted index document count mismatch")

    if set(inverted.doc_lengths) != set(corpus):
        raise ValueError("Inverted index document ID mismatch")

    if set(vector.document_ids) != set(corpus):
        raise ValueError("Dense index document ID mismatch")

    if vector.document_ids != hnsw.document_ids:
        raise ValueError("Vector index document ID mismatch")

    if vector.dimension != hnsw.dimension:
        raise ValueError("Index dimension mismatch")

    if vector.dimension != engine.dimension:
        raise ValueError("Embedding dimension mismatch")

    if vector.model_name != engine.model_name:
        raise ValueError("Embedding model mismatch")

    if hnsw.model_name != engine.model_name:
        raise ValueError("HNSW model mismatch")

    print("Search engine resources ready.")

    return corpus, queries, inverted, vector, hnsw, engine

if __name__ == "__main__":

    corpus, queries, inverted, vector, hnsw, engine = (
        prepare_resources()
    )

    print("Documents:", len(corpus))
    print("Queries:", len(queries))
    print("Vocabulary:", inverted.vocabulary_size())
    print("Embedding dimensions:", vector.dimension)
    print("HNSW documents:", hnsw.size)
    print("Device:", engine.device)

    print("\nResource initialization checks passed.")