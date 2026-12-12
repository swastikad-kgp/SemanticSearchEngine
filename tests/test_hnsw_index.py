import sys
import tempfile
import unittest
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from hnsw_index import HNSWIndex

class TestHNSWIndex(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        faiss.omp_set_num_threads(1)

    def setUp(self):

        self.ids = ["D1", "D2", "D3", "D4"]

        self.embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0]
        ], dtype=np.float32)

        self.index = HNSWIndex(
            m=8,
            ef_construction=40,
            ef_search=32
        )

        self.index.build(
            self.ids,
            self.embeddings,
            "test-model"
        )

    def test_size(self):

        self.assertEqual(self.index.size, 4)

    def test_dimension(self):

        self.assertEqual(self.index.dimension, 3)

    def test_model_name(self):

        self.assertEqual(
            self.index.model_name,
            "test-model"
        )

    def test_nearest_document(self):

        results = self.index.search(
            [1.0, 0.0, 0.0],
            top_k=1
        )

        self.assertEqual(results[0][0], "D1")

        self.assertAlmostEqual(
            results[0][1], 1.0, places=5
        )

    def test_ranking(self):

        results = self.index.search(
            [1.0, 0.0, 0.0],
            top_k=4
        )

        ranked_ids = [
            docid for docid, score in results
        ]

        self.assertEqual(
            ranked_ids,
            ["D1", "D2", "D3", "D4"]
        )

    def test_cosine_scores(self):

        results = self.index.search(
            [1.0, 0.0, 0.0],
            top_k=4
        )

        scores = [
            score for docid, score in results
        ]

        np.testing.assert_allclose(
            scores,
            [1.0, 0.8, 0.0, -1.0],
            atol=1e-5
        )

    def test_query_normalization(self):

        first = self.index.search(
            [1.0, 0.0, 0.0]
        )

        second = self.index.search(
            [10.0, 0.0, 0.0]
        )

        self.assertEqual(
            [x[0] for x in first],
            [x[0] for x in second]
        )

        np.testing.assert_allclose(
            [x[1] for x in first],
            [x[1] for x in second],
            atol=1e-5
        )

    def test_top_k(self):

        results = self.index.search(
            [1.0, 0.0, 0.0],
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_large_top_k(self):

        results = self.index.search(
            [1.0, 0.0, 0.0],
            top_k=100
        )

        self.assertEqual(len(results), 4)

    def test_zero_top_k(self):

        self.assertEqual(
            self.index.search(
                [1.0, 0.0, 0.0],
                top_k=0
            ),
            []
        )

    def test_negative_top_k(self):

        self.assertEqual(
            self.index.search(
                [1.0, 0.0, 0.0],
                top_k=-1
            ),
            []
        )

    def test_wrong_query_dimension(self):

        with self.assertRaises(ValueError):

            self.index.search([1.0, 0.0])

    def test_zero_query(self):

        with self.assertRaises(ValueError):

            self.index.search([0.0, 0.0, 0.0])

    def test_nonfinite_query(self):

        with self.assertRaises(ValueError):

            self.index.search(
                [np.nan, 0.0, 1.0]
            )

    def test_duplicate_ids(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1", "D1", "D3", "D4"],
                self.embeddings,
                "test-model"
            )

    def test_count_mismatch(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1"],
                self.embeddings,
                "test-model"
            )

    def test_empty_index(self):

        with self.assertRaises(ValueError):

            self.index.build(
                [],
                np.empty((0, 3)),
                "test-model"
            )

    def test_zero_embedding(self):

        vectors = self.embeddings.copy()

        vectors[0] = 0

        with self.assertRaises(ValueError):

            self.index.build(
                self.ids,
                vectors,
                "test-model"
            )

    def test_nonfinite_embedding(self):

        vectors = self.embeddings.copy()

        vectors[0, 0] = np.inf

        with self.assertRaises(ValueError):

            self.index.build(
                self.ids,
                vectors,
                "test-model"
            )

    def test_invalid_embedding_shape(self):

        with self.assertRaises(ValueError):

            self.index.build(
                self.ids,
                np.ones(4),
                "test-model"
            )

    def test_unbuilt_index(self):

        index = HNSWIndex()

        with self.assertRaises(RuntimeError):

            index.search([1.0, 0.0, 0.0])

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            HNSWIndex(m=0)

    def test_change_ef_search(self):

        self.index.set_ef_search(128)

        self.assertEqual(
            self.index.ef_search, 128
        )

        self.assertEqual(
            self.index.index.hnsw.efSearch,
            128
        )

    def test_invalid_ef_search(self):

        with self.assertRaises(ValueError):

            self.index.set_ef_search(0)

    def test_save_and_load(self):

        with tempfile.TemporaryDirectory() as directory:

            self.index.save(directory)

            restored = HNSWIndex.load(directory)

            self.assertEqual(
                restored.size,
                self.index.size
            )

            self.assertEqual(
                restored.dimension,
                self.index.dimension
            )

            self.assertEqual(
                restored.model_name,
                self.index.model_name
            )

            original = self.index.search(
                [1.0, 0.0, 0.0]
            )

            loaded = restored.search(
                [1.0, 0.0, 0.0]
            )

            self.assertEqual(
                [x[0] for x in original],
                [x[0] for x in loaded]
            )

            np.testing.assert_allclose(
                [x[1] for x in original],
                [x[1] for x in loaded],
                atol=1e-5
            )

if __name__ == "__main__":

    unittest.main()