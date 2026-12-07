"""Verified local evaluation corpora; dataset preparation is separate from inference."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path


def load_corpus(evaluation):
    manifest_path = evaluation.get("dataset_manifest")
    if manifest_path is None:
        from .backend import DATASET_SHA256, DATASET_VERSION
        data = files("cachepilot").joinpath("data/quality.txt").read_bytes()
        metadata = {"dataset_version": DATASET_VERSION, "corpus_sha256": DATASET_SHA256}
    else:
        path = Path(manifest_path)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        required = {"dataset_version", "corpus_sha256", "text_file", "source", "revision", "split", "preprocessing"}
        if not isinstance(metadata, dict) or not required <= metadata.keys():
            raise ValueError("Dataset manifest is missing provenance fields")
        data = (path.parent / metadata["text_file"]).read_bytes()
        metadata = {k: v for k, v in metadata.items() if k != "text_file"}
    if hashlib.sha256(data).hexdigest() != metadata["corpus_sha256"]:
        raise ValueError("Evaluation corpus SHA256 does not match its manifest")
    return data.decode("utf-8"), metadata
