
import sys
import unittest
import tempfile

from pathlib import Path

import numpy as np


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from vector_index import VectorIndex


class TestVectorIndex(unittest.TestCase):

    def setUp(self):

        self.ids = ["D1", "D2", "D3", "D4"]

        self.vectors = np.array([
            [1, 0, 0],
            [0.8, 0.6, 0],
            [0, 1, 0],
            [-1, 0, 0]
        ], dtype=np.float32)

        self.index = VectorIndex()

        self.index.build(
            self.ids,
            self.vectors,
            "test-model"
        )

    def test_size(self):

        self.assertEqual(self.index.size, 4)

    def test_dimension(self):

        self.assertEqual(self.index.dimension, 3)

    def test_normalization(self):

        norms = np.linalg.norm(
            self.index.embeddings, axis=1
        )

        np.testing.assert_allclose(
            norms, 1.0, atol=1e-6
        )

    def test_ranking(self):

        results = self.index.search(
            [1, 0, 0], top_k=4
        )

        ids = [docid for docid, score in results]

        self.assertEqual(ids, self.ids)

    def test_exact_similarity(self):

        results = self.index.search(
            [1, 0, 0], top_k=1
        )

        self.assertAlmostEqual(
            results[0][1], 1.0, places=6
        )

    def test_negative_similarity(self):

        results = self.index.search(
            [1, 0, 0], top_k=4
        )

        self.assertAlmostEqual(
            results[-1][1], -1.0, places=6
        )

    def test_top_k(self):

        results = self.index.search(
            [1, 0, 0], top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_large_top_k(self):

        results = self.index.search(
            [1, 0, 0], top_k=100
        )

        self.assertEqual(len(results), 4)

    def test_zero_top_k(self):

        self.assertEqual(
            self.index.search([1, 0, 0], top_k=0),
            []
        )

    def test_query_normalization(self):

        first = self.index.search([1, 0, 0])

        second = self.index.search([10, 0, 0])

        self.assertEqual(first, second)

    def test_invalid_query_dimension(self):

        with self.assertRaises(ValueError):

            self.index.search([1, 0])

    def test_zero_query(self):

        with self.assertRaises(ValueError):

            self.index.search([0, 0, 0])

    def test_nonfinite_query(self):

        with self.assertRaises(ValueError):

            self.index.search([np.nan, 0, 1])

    def test_duplicate_ids(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1", "D1"],
                [[1, 0], [0, 1]],
                "test-model"
            )

    def test_mismatched_counts(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1"],
                self.vectors,
                "test-model"
            )

    def test_zero_vector(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1"],
                [[0, 0, 0]],
                "test-model"
            )

    def test_nonfinite_vectors(self):

        with self.assertRaises(ValueError):

            self.index.build(
                ["D1"],
                [[np.inf, 0, 1]],
                "test-model"
            )

    def test_unbuilt_index(self):

        index = VectorIndex()

        with self.assertRaises(RuntimeError):

            index.search([1, 0, 0])

    def test_save_and_load(self):

        with tempfile.TemporaryDirectory() as directory:

            self.index.save(directory)

            restored = VectorIndex.load(directory)

            self.assertEqual(
                restored.document_ids,
                self.index.document_ids
            )

            self.assertEqual(
                restored.model_name,
                self.index.model_name
            )

            np.testing.assert_allclose(
                restored.embeddings,
                self.index.embeddings,
                atol=1e-6
            )

            self.assertEqual(
                restored.search([1, 0, 0]),
                self.index.search([1, 0, 0])
            )


if __name__ == "__main__":

    unittest.main()
