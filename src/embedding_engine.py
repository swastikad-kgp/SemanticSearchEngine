
import numpy as np
import torch

from sentence_transformers import SentenceTransformer


class EmbeddingEngine:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=64,
        device=None
    ):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        self.model_name = model_name
        self.batch_size = batch_size

        if device is None:
            device = (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )

        self.device = device

        self.model = SentenceTransformer(
            model_name,
            device=self.device
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

    def encode(self, texts, show_progress=False):

        if isinstance(texts, str):
            texts = [texts]

        texts = list(texts)

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All inputs must be strings")

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.shape != (
            len(texts), self.dimension
        ):
            raise ValueError("Unexpected embedding shape")

        if not np.isfinite(embeddings).all():
            raise ValueError("Non-finite embeddings detected")

        return embeddings

    def encode_corpus(self, corpus, show_progress=True):

        document_ids = list(corpus.keys())

        texts = []

        for docid in document_ids:

            document = corpus[docid]

            title = document.get("title", "")
            text = document.get("text", "")

            combined = f"{title} {text}".strip()

            texts.append(combined)

        embeddings = self.encode(
            texts,
            show_progress=show_progress
        )

        return document_ids, embeddings

    def encode_query(self, query):

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        return self.encode([query])[0]


if __name__ == "__main__":

    engine = EmbeddingEngine()

    print("Model:", engine.model_name)
    print("Device:", engine.device)
    print("Embedding dimension:", engine.dimension)

    sentences = [
        "Machine learning algorithms learn from data.",
        "Computers improve through experience.",
        "Chocolate cake is a popular dessert."
    ]

    embeddings = engine.encode(sentences)

    print("\nEmbedding shape:", embeddings.shape)

    print(
        "Embedding norms:",
        np.linalg.norm(embeddings, axis=1)
    )

    similarities = embeddings @ embeddings.T

    print("\nCosine similarity matrix:")
    print(np.round(similarities, 4))

    query = engine.encode_query(
        "How do computers learn?"
    )

    print("\nQuery embedding shape:", query.shape)

    scores = embeddings @ query

    ranking = np.argsort(-scores)

    print("\nRanked sentences:")

    for rank, idx in enumerate(ranking, 1):

        print(
            f"{rank}. {sentences[idx]} "
            f"| Score: {scores[idx]:.6f}"
        )

    assert embeddings.shape == (3, 384)

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    )

    assert query.shape == (384,)

    print("\nEmbedding engine checks passed.")
