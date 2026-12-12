
import sys
import math
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from inverted_index import InvertedIndex
from tfidf import TFIDFSearch
from bm25 import BM25Search


class TestLexicalSearch(unittest.TestCase):

    def setUp(self):

        corpus = {
            "1": {
                "title": "",
                "text": "machine learning"
            },
            "2": {
                "title": "",
                "text": "machine learning computer vision"
            },
            "3": {
                "title": "",
                "text": "biology protein cell"
            }
        }

        self.index = InvertedIndex()
        self.index.build(corpus)

        self.tfidf = TFIDFSearch(self.index)
        self.bm25 = BM25Search(self.index)

        self.engines = [self.tfidf, self.bm25]

    def test_relevant_document(self):

        for engine in self.engines:

            results = engine.search("protein")

            self.assertEqual(results[0][0], "3")

    def test_ranking(self):

        for engine in self.engines:

            results = engine.search("machine learning")

            self.assertEqual(results[0][0], "1")

    def test_unknown_query(self):

        for engine in self.engines:

            self.assertEqual(
                engine.search("astronomy"), []
            )

    def test_empty_query(self):

        for engine in self.engines:

            self.assertEqual(engine.search(""), [])

    def test_punctuation_query(self):

        for engine in self.engines:

            self.assertEqual(engine.search("!?"), [])

    def test_top_k(self):

        for engine in self.engines:

            results = engine.search("machine", top_k=1)

            self.assertEqual(len(results), 1)

    def test_invalid_top_k(self):

        for engine in self.engines:

            self.assertEqual(
                engine.search("machine", top_k=0), []
            )

            self.assertEqual(
                engine.search("machine", top_k=-1), []
            )

    def test_descending_scores(self):

        for engine in self.engines:

            results = engine.search("machine learning")

            scores = [score for _, score in results]

            self.assertEqual(
                scores, sorted(scores, reverse=True)
            )

    def test_finite_scores(self):

        for engine in self.engines:

            results = engine.search("machine learning")

            for _, score in results:

                self.assertTrue(math.isfinite(score))
                self.assertGreater(score, 0)

    def test_case_insensitivity(self):

        for engine in self.engines:

            self.assertEqual(
                engine.search("MACHINE LEARNING"),
                engine.search("machine learning")
            )

    def test_tfidf_exact_match(self):

        results = self.tfidf.search("machine learning")

        self.assertAlmostEqual(results[0][1], 1.0)

    def test_tfidf_score_range(self):

        results = self.tfidf.search("machine learning")

        for _, score in results:

            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1.0 + 1e-9)

    def test_bm25_parameters(self):

        with self.assertRaises(ValueError):

            BM25Search(self.index, k1=0)

        with self.assertRaises(ValueError):

            BM25Search(self.index, b=1.5)

    def test_bm25_formula(self):

        results = self.bm25.search("protein")

        n = 3
        df = 1
        tf = 1
        dl = 3
        avgdl = 3

        idf = math.log(
            1 + (n - df + 0.5) / (df + 0.5)
        )

        expected = idf * (tf * 2.5) / (
            tf + 1.5 * (0.25 + 0.75 * dl / avgdl)
        )

        self.assertAlmostEqual(
            results[0][1], expected
        )

    def test_empty_index(self):

        index = InvertedIndex()
        index.build({})

        self.assertEqual(
            TFIDFSearch(index).search("machine"), []
        )

        self.assertEqual(
            BM25Search(index).search("machine"), []
        )


if __name__ == "__main__":

    unittest.main()
