import sys
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from hybrid_search import (
    reciprocal_rank_fusion,
    HybridSearch
)


class MockLexicalSearch:

    def search(self, query, top_k=10):

        return [
            ("D1", 9.0),
            ("D2", 7.0),
            ("D3", 5.0)
        ][:top_k]


class MockVectorSearch:

    def search(self, query_embedding, top_k=10):

        return [
            ("D2", 0.95),
            ("D4", 0.85),
            ("D1", 0.75)
        ][:top_k]


class MockEmbeddingEngine:

    def __init__(self):

        self.calls = 0

    def encode_query(self, query):

        self.calls += 1

        return [1.0, 0.0, 0.0]


class TestReciprocalRankFusion(unittest.TestCase):

    def test_empty_rankings(self):

        self.assertEqual(
            reciprocal_rank_fusion([]),
            []
        )

    def test_single_ranking(self):

        results = reciprocal_rank_fusion([
            [("A", 10), ("B", 5)]
        ])

        self.assertEqual(
            [x[0] for x in results],
            ["A", "B"]
        )

    def test_overlap_reward(self):

        results = reciprocal_rank_fusion([
            [("A", 10), ("B", 5)],
            [("B", 10), ("C", 5)]
        ])

        self.assertEqual(results[0][0], "B")

    def test_exact_score(self):

        results = reciprocal_rank_fusion([
            [("A", 10)],
            [("A", 0.9)]
        ], k=60)

        self.assertAlmostEqual(
            results[0][1],
            2 / 61
        )

    def test_duplicate_documents(self):

        results = reciprocal_rank_fusion([
            [("A", 10), ("A", 9), ("B", 5)]
        ])

        self.assertEqual(len(results), 2)

        self.assertAlmostEqual(
            results[0][1],
            1 / 61
        )

        self.assertAlmostEqual(
            results[1][1],
            1 / 62
        )

    def test_top_k(self):

        results = reciprocal_rank_fusion([
            [("A", 10), ("B", 5), ("C", 1)]
        ], top_k=2)

        self.assertEqual(len(results), 2)

    def test_zero_top_k(self):

        self.assertEqual(
            reciprocal_rank_fusion(
                [[("A", 1)]],
                top_k=0
            ),
            []
        )

    def test_weighted_fusion(self):

        results = reciprocal_rank_fusion([
            [("A", 1)],
            [("B", 1)]
        ], weights=[2.0, 1.0])

        self.assertEqual(results[0][0], "A")

    def test_zero_weight(self):

        results = reciprocal_rank_fusion([
            [("A", 1)],
            [("B", 1)]
        ], weights=[0.0, 1.0])

        self.assertEqual(
            [x[0] for x in results],
            ["B"]
        )

    def test_invalid_k(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion([], k=0)

    def test_invalid_weights(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion(
                [[("A", 1)]],
                weights=[-1]
            )

    def test_weight_count_mismatch(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion(
                [[("A", 1)]],
                weights=[1, 2]
            )

    def test_deterministic_ties(self):

        results = reciprocal_rank_fusion([
            [("B", 1)],
            [("A", 1)]
        ])

        self.assertEqual(
            [x[0] for x in results],
            ["A", "B"]
        )

    def test_raw_score_independence(self):

        first = reciprocal_rank_fusion([
            [("A", 100), ("B", 50)]
        ])

        second = reciprocal_rank_fusion([
            [("A", 0.9), ("B", 0.8)]
        ])

        self.assertEqual(first, second)


class TestHybridSearch(unittest.TestCase):

    def setUp(self):

        self.engine = MockEmbeddingEngine()

        self.hybrid = HybridSearch(
            MockLexicalSearch(),
            MockVectorSearch(),
            self.engine
        )

    def test_search(self):

        results = self.hybrid.search("test query")

        self.assertEqual(len(results), 4)

        self.assertEqual(results[0][0], "D2")

    def test_empty_query(self):

        self.assertEqual(
            self.hybrid.search("   "),
            []
        )

        self.assertEqual(self.engine.calls, 0)

    def test_top_k(self):

        results = self.hybrid.search(
            "test query",
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_zero_top_k(self):

        self.assertEqual(
            self.hybrid.search(
                "test query",
                top_k=0
            ),
            []
        )

    def test_precomputed_embedding(self):

        self.hybrid.search(
            "test query",
            query_embedding=[1, 0, 0]
        )

        self.assertEqual(self.engine.calls, 0)

    def test_embedding_generated(self):

        self.hybrid.search("test query")

        self.assertEqual(self.engine.calls, 1)

    def test_search_components(self):

        lexical, dense = (
            self.hybrid.search_components(
                "test query"
            )
        )

        self.assertEqual(len(lexical), 3)

        self.assertEqual(len(dense), 3)

    def test_lexical_only(self):

        hybrid = HybridSearch(
            MockLexicalSearch(),
            MockVectorSearch(),
            self.engine,
            dense_weight=0
        )

        results = hybrid.search("test query")

        self.assertEqual(results[0][0], "D1")

        self.assertEqual(self.engine.calls, 0)

    def test_dense_only(self):

        hybrid = HybridSearch(
            MockLexicalSearch(),
            MockVectorSearch(),
            self.engine,
            lexical_weight=0
        )

        results = hybrid.search("test query")

        self.assertEqual(results[0][0], "D2")

        self.assertEqual(len(results), 3)

    def test_invalid_candidate_depth(self):

        with self.assertRaises(ValueError):

            HybridSearch(
                MockLexicalSearch(),
                MockVectorSearch(),
                self.engine,
                candidate_k=0
            )

    def test_zero_weights(self):

        with self.assertRaises(ValueError):

            HybridSearch(
                MockLexicalSearch(),
                MockVectorSearch(),
                self.engine,
                lexical_weight=0,
                dense_weight=0
            )


if __name__ == "__main__":

    unittest.main()