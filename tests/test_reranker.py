import sys
import unittest

from pathlib import Path
from unittest.mock import Mock

import numpy as np


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from reranker import CrossEncoderReranker, RerankedSearch


class TestCrossEncoderReranker(unittest.TestCase):

    def setUp(self):

        self.reranker = CrossEncoderReranker.__new__(
            CrossEncoderReranker
        )

        self.reranker.batch_size = 32
        self.reranker.model = Mock()

        self.corpus = {
            "D1": {
                "title": "Machine learning",
                "text": "Learning from data"
            },
            "D2": {
                "title": "Deep learning",
                "text": "Neural networks"
            },
            "D3": {
                "title": "Cooking",
                "text": "Chocolate cake"
            }
        }

        self.candidates = [
            ("D1", 0.9),
            ("D2", 0.8),
            ("D3", 0.7)
        ]

        self.reranker.model.predict.return_value = (
            np.array([2.0, 5.0, -1.0])
        )

    def test_score_pairs(self):

        scores = self.reranker.score_pairs(
            "AI",
            ["first", "second", "third"]
        )

        np.testing.assert_allclose(
            scores,
            [2.0, 5.0, -1.0]
        )

    def test_score_dtype(self):

        scores = self.reranker.score_pairs(
            "AI",
            ["first", "second", "third"]
        )

        self.assertEqual(scores.dtype, np.float32)

    def test_pair_construction(self):

        self.reranker.score_pairs(
            "AI",
            ["first", "second", "third"]
        )

        pairs = (
            self.reranker.model.predict.call_args.args[0]
        )

        self.assertEqual(
            pairs,
            [
                ("AI", "first"),
                ("AI", "second"),
                ("AI", "third")
            ]
        )

    def test_empty_documents(self):

        scores = self.reranker.score_pairs("AI", [])

        self.assertEqual(len(scores), 0)

        self.reranker.model.predict.assert_not_called()

    def test_wrong_score_count(self):

        self.reranker.model.predict.return_value = (
            np.array([1.0])
        )

        with self.assertRaises(ValueError):

            self.reranker.score_pairs(
                "AI",
                ["first", "second"]
            )

    def test_nan_scores(self):

        self.reranker.model.predict.return_value = (
            np.array([np.nan])
        )

        with self.assertRaises(ValueError):

            self.reranker.score_pairs("AI", ["text"])

    def test_infinite_scores(self):

        self.reranker.model.predict.return_value = (
            np.array([np.inf])
        )

        with self.assertRaises(ValueError):

            self.reranker.score_pairs("AI", ["text"])

    def test_ranking(self):

        results = self.reranker.rerank(
            "AI",
            self.candidates,
            self.corpus
        )

        self.assertEqual(
            [docid for docid, _ in results],
            ["D2", "D1", "D3"]
        )

    def test_top_k(self):

        results = self.reranker.rerank(
            "AI",
            self.candidates,
            self.corpus,
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_negative_scores(self):

        results = self.reranker.rerank(
            "AI",
            self.candidates,
            self.corpus
        )

        self.assertEqual(results[-1], ("D3", -1.0))

    def test_empty_candidates(self):

        results = self.reranker.rerank(
            "AI", [], self.corpus
        )

        self.assertEqual(results, [])

        self.reranker.model.predict.assert_not_called()

    def test_empty_query(self):

        results = self.reranker.rerank(
            " ",
            self.candidates,
            self.corpus
        )

        self.assertEqual(results, [])

        self.reranker.model.predict.assert_not_called()

    def test_zero_top_k(self):

        results = self.reranker.rerank(
            "AI",
            self.candidates,
            self.corpus,
            top_k=0
        )

        self.assertEqual(results, [])

    def test_unknown_document(self):

        with self.assertRaises(KeyError):

            self.reranker.rerank(
                "AI",
                [("UNKNOWN", 1.0)],
                self.corpus
            )

    def test_duplicate_candidates(self):

        candidates = [
            ("D1", 0.9),
            ("D1", 0.8),
            ("D2", 0.7)
        ]

        self.reranker.model.predict.return_value = (
            np.array([1.0, 2.0])
        )

        results = self.reranker.rerank(
            "AI",
            candidates,
            self.corpus
        )

        self.assertEqual(
            results,
            [("D2", 2.0), ("D1", 1.0)]
        )

    def test_tie_breaking(self):

        self.reranker.model.predict.return_value = (
            np.array([1.0, 1.0, 1.0])
        )

        results = self.reranker.rerank(
            "AI",
            list(reversed(self.candidates)),
            self.corpus
        )

        self.assertEqual(
            [docid for docid, _ in results],
            ["D1", "D2", "D3"]
        )

    def test_title_and_text(self):

        self.reranker.rerank(
            "AI",
            self.candidates,
            self.corpus
        )

        pairs = (
            self.reranker.model.predict.call_args.args[0]
        )

        self.assertEqual(
            pairs[0],
            ("AI", "Machine learning\nLearning from data")
        )

    def test_invalid_batch_size(self):

        with self.assertRaises(ValueError):

            CrossEncoderReranker(batch_size=0)

    def test_invalid_max_length(self):

        with self.assertRaises(ValueError):

            CrossEncoderReranker(max_length=0)


class TestRerankedSearch(unittest.TestCase):

    def setUp(self):

        self.retriever = Mock()

        self.reranker = Mock()

        self.corpus = {
            "D1": {"title": "Test", "text": "Example"}
        }

        self.retriever.search.return_value = [
            ("D1", 0.5)
        ]

        self.reranker.rerank.return_value = [
            ("D1", 3.0)
        ]

        self.searcher = RerankedSearch(
            self.retriever,
            self.reranker,
            self.corpus,
            candidate_k=50
        )

    def test_search(self):

        results = self.searcher.search(
            "example",
            top_k=10
        )

        self.assertEqual(results, [("D1", 3.0)])

    def test_candidate_depth(self):

        self.searcher.search("example", top_k=10)

        self.retriever.search.assert_called_once_with(
            "example",
            top_k=50
        )

    def test_large_top_k(self):

        self.searcher.search("example", top_k=100)

        self.retriever.search.assert_called_once_with(
            "example",
            top_k=100
        )

    def test_reranker_arguments(self):

        self.searcher.search("example", top_k=5)

        self.reranker.rerank.assert_called_once_with(
            "example",
            [("D1", 0.5)],
            self.corpus,
            top_k=5
        )

    def test_empty_query(self):

        self.assertEqual(
            self.searcher.search(" "),
            []
        )

        self.retriever.search.assert_not_called()

        self.reranker.rerank.assert_not_called()

    def test_zero_top_k(self):

        self.assertEqual(
            self.searcher.search("example", top_k=0),
            []
        )

        self.retriever.search.assert_not_called()

    def test_invalid_candidate_depth(self):

        with self.assertRaises(ValueError):

            RerankedSearch(
                self.retriever,
                self.reranker,
                self.corpus,
                candidate_k=0
            )


if __name__ == "__main__":

    unittest.main()