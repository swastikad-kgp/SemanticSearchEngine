import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)

EXPECTED_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def download_dataset():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    archive = DATA_DIR / "scifact.zip"

    if not archive.exists():

        print("Downloading SciFact dataset...")

        urlretrieve(URL, archive)

    else:

        print("Dataset archive already exists.")

    checksum = hashlib.md5(
        archive.read_bytes()
    ).hexdigest()

    if checksum != EXPECTED_MD5:

        raise ValueError("Dataset checksum mismatch")

    print("Dataset checksum verified.")

    required_files = [
        "corpus.jsonl",
        "queries.jsonl",
        "qrels/test.tsv",
        "qrels/train.tsv"
    ]

    dataset_dir = DATA_DIR / "scifact"

    if not all(
        (dataset_dir / file).is_file()
        for file in required_files
    ):

        print("Extracting dataset...")

        with zipfile.ZipFile(archive, "r") as z:

            z.extractall(DATA_DIR)

    else:

        print("Dataset already extracted.")

    for file in required_files:

        if not (dataset_dir / file).is_file():

            raise FileNotFoundError(file)

    print("SciFact dataset is ready.")

    print("Location:", dataset_dir)


if __name__ == "__main__":

    download_dataset()