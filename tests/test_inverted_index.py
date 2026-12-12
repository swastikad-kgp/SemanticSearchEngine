
import sys
import unittest
import tempfile
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from inverted_index import InvertedIndex


class TestInvertedIndex(unittest.TestCase):

    def setUp(self):

        self.corpus = {
            "1": {
                "title": "",
                "text": "machine learning learning"
            },
            "2": {
                "title": "",
                "text": "deep learning"
            },
            "3": {
                "title": "",
                "text": "computer vision"
            }
        }

        self.index = InvertedIndex()
        self.index.build(self.corpus)

    def test_document_count(self):

        self.assertEqual(self.index.num_docs, 3)

    def test_vocabulary_size(self):

        self.assertEqual(
            self.index.vocabulary_size(), 5
        )

    def test_term_frequency(self):

        self.assertEqual(
            self.index.term_frequency("learning", "1"),
            2
        )

    def test_document_frequency(self):

        self.assertEqual(
            self.index.document_frequency("learning"),
            2
        )

    def test_postings(self):

        self.assertEqual(
            self.index.get_postings("learning"),
            {"1": 2, "2": 1}
        )

    def test_unknown_term(self):

        self.assertEqual(
            self.index.get_postings("unknown"), {}
        )

        self.assertEqual(
            self.index.document_frequency("unknown"), 0
        )

    def test_document_lengths(self):

        self.assertEqual(
            self.index.doc_lengths,
            {"1": 3, "2": 2, "3": 2}
        )

    def test_average_length(self):

        self.assertAlmostEqual(
            self.index.avg_doc_length, 7 / 3
        )

    def test_empty_corpus(self):

        self.index.build({})

        self.assertEqual(self.index.num_docs, 0)
        self.assertEqual(self.index.avg_doc_length, 0)
        self.assertEqual(self.index.vocabulary_size(), 0)

    def test_rebuild(self):

        self.index.build({
            "4": {"title": "new", "text": "document"}
        })

        self.assertEqual(self.index.num_docs, 1)

        self.assertEqual(
            self.index.document_frequency("learning"), 0
        )

    def test_title_indexing(self):

        self.index.build({
            "1": {"title": "Science", "text": "Research"}
        })

        self.assertEqual(
            self.index.term_frequency("science", "1"), 1
        )

    def test_save_and_load(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "index.json"

            self.index.save(path)

            restored = InvertedIndex.load(path)

            self.assertEqual(
                restored.postings, self.index.postings
            )

            self.assertEqual(
                restored.doc_lengths,
                self.index.doc_lengths
            )

            self.assertEqual(
                restored.num_docs, self.index.num_docs
            )

            self.assertEqual(
                restored.avg_doc_length,
                self.index.avg_doc_length
            )


if __name__ == "__main__":

    unittest.main()
