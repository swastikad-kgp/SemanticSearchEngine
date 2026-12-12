import unittest
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from tokenizer import tokenize

class TestTokenizer(unittest.TestCase):

    def test_basic(self):
        self.assertEqual(
            tokenize("machine learning"),
            ["machine", "learning"]
        )

    def test_lowercase(self):
        self.assertEqual(
            tokenize("HELLO World"),
            ["hello", "world"]
        )

    def test_punctuation(self):
        self.assertEqual(
            tokenize("Hello, world!"),
            ["hello", "world"]
        )

    def test_empty(self):
        self.assertEqual(tokenize(""), [])

    def test_whitespace(self):
        self.assertEqual(
            tokenize("  hello   world  "),
            ["hello", "world"]
        )

    def test_numbers(self):
        self.assertEqual(
            tokenize("Python 312"),
            ["python", "312"]
        )

    def test_repeated_words(self):
        self.assertEqual(
            tokenize("search search engine"),
            ["search", "search", "engine"]
        )

    def test_unicode(self):
        self.assertEqual(
            tokenize("Café"),
            ["café"]
        )

    def test_punctuation_only(self):
        self.assertEqual(tokenize("!?.,;"), [])

if __name__ == "__main__":
    unittest.main()