"""Download one pinned public test split; write a verified UTF-8 corpus/manifest."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from cachepilot.storage import write_json

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SOURCE = "Salesforce/wikitext"
FILENAME = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
SOURCE_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".cache/datasets/wikitext2")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{FILENAME}"
    with urlopen(url, timeout=120) as response:
        source = response.read()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Pinned WikiText source SHA256 mismatch")
    path = root / "test.parquet"
    path.write_bytes(source)
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    if not rows or any(not isinstance(row, str) for row in rows):
        raise ValueError("Expected nonempty text column")
    # Identical to the common HF WikiText example; retain empty rows and all whitespace.
    corpus = "\n\n".join(rows).encode("utf-8")
    (root / "test.txt").write_bytes(corpus)
    manifest = {"dataset_version": "wikitext-2-raw-v1-test-joined-v1",
                "source": SOURCE, "revision": REVISION, "split": "test",
                "url": url, "license": "CC-BY-SA-3.0 / GFDL (see upstream dataset card)",
                "source_sha256": hashlib.sha256(source).hexdigest(),
                "corpus_sha256": hashlib.sha256(corpus).hexdigest(), "rows": len(rows),
                "preprocessing": "Join every text row in source order with two LF characters; no stripping or filtering; UTF-8",
                "text_file": "test.txt"}
    write_json(root / "manifest.json", manifest)
    print(root / "manifest.json")
    print(manifest)


if __name__ == "__main__":
    main()
