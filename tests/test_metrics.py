
import sys
import math
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    dcg_at_k,
    ndcg_at_k,
    average_precision_at_k,
    evaluate_query,
    unique_top_k
)


class TestMetrics(unittest.TestCase):

    def setUp(self):

        self.ranked = ["A", "X", "B", "Y"]

        self.relevance = {
            "A": 2,
            "B": 1,
            "C": 1
        }

    def test_precision(self):

        self.assertAlmostEqual(
            precision_at_k(
                self.ranked, self.relevance, 4
            ),
            0.5
        )

    def test_recall(self):

        self.assertAlmostEqual(
            recall_at_k(
                self.ranked, self.relevance, 4
            ),
            2 / 3
        )

    def test_reciprocal_rank(self):

        self.assertAlmostEqual(
            reciprocal_rank_at_k(
                ["X", "Y", "A"],
                self.relevance,
                3
            ),
            1 / 3
        )

    def test_dcg(self):

        expected = 3 + 1 / math.log2(4)

        self.assertAlmostEqual(
            dcg_at_k(
                self.ranked, self.relevance, 4
            ),
            expected
        )

    def test_ndcg(self):

        actual = 3 + 1 / math.log2(4)

        ideal = (
            3 +
            1 / math.log2(3) +
            1 / math.log2(4)
        )

        self.assertAlmostEqual(
            ndcg_at_k(
                self.ranked, self.relevance, 4
            ),
            actual / ideal
        )

    def test_average_precision(self):

        expected = (1 + 2 / 3) / 3

        self.assertAlmostEqual(
            average_precision_at_k(
                self.ranked, self.relevance, 4
            ),
            expected
        )

    def test_perfect_ranking(self):

        results = evaluate_query(
            ["A", "B", "C"],
            self.relevance,
            3
        )

        for value in results.values():

            self.assertAlmostEqual(value, 1.0)

    def test_no_relevant_results(self):

        results = evaluate_query(
            ["X", "Y", "Z"],
            self.relevance,
            3
        )

        for value in results.values():

            self.assertEqual(value, 0.0)

    def test_empty_ranking(self):

        results = evaluate_query(
            [], self.relevance, 10
        )

        for value in results.values():

            self.assertEqual(value, 0.0)

    def test_empty_relevance(self):

        results = evaluate_query(
            self.ranked, {}, 10
        )

        for value in results.values():

            self.assertEqual(value, 0.0)

    def test_invalid_k(self):

        for k in [0, -1]:

            results = evaluate_query(
                self.ranked, self.relevance, k
            )

            for value in results.values():

                self.assertEqual(value, 0.0)

    def test_duplicate_documents(self):

        self.assertEqual(
            unique_top_k(["A", "A", "B"], 3),
            ["A", "B"]
        )

        self.assertAlmostEqual(
            precision_at_k(
                ["A", "A", "X"],
                self.relevance,
                2
            ),
            0.5
        )

    def test_metric_ranges(self):

        results = evaluate_query(
            self.ranked, self.relevance, 4
        )

        for value in results.values():

            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1.0 + 1e-9)

    def test_cutoff(self):

        self.assertEqual(
            recall_at_k(
                ["X", "A"],
                self.relevance,
                1
            ),
            0.0
        )

    def test_graded_relevance(self):

        better = ndcg_at_k(
            ["A", "B"], self.relevance, 2
        )

        worse = ndcg_at_k(
            ["B", "A"], self.relevance, 2
        )

        self.assertGreater(better, worse)


if __name__ == "__main__":

    unittest.main()
