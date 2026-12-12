import re


def tokenize(text: str) -> list[str]:

    text = text.lower()

    tokens = re.findall(r"\b\w+\b", text)

    return tokens


if __name__ == "__main__":

    examples = [
        "Machine learning is changing the world!",
        "Python, C++, and Artificial Intelligence.",
        "What is semantic search?",
        "Deep learning models process large datasets.",
        ""
    ]

    for text in examples:

        print("Original:", text)
        print("Tokens:", tokenize(text))
        print()