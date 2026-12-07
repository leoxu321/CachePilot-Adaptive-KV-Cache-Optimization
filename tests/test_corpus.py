from copy import deepcopy
import hashlib
import json

import pytest

from cachepilot.config import fingerprint, parse_config
from cachepilot.corpus import load_corpus
from cachepilot.results import validate_record


def test_default_corpus_unchanged():
    from cachepilot.backend import DATASET_SHA256
    text, metadata = load_corpus({})
    assert hashlib.sha256(text.encode()).hexdigest() == DATASET_SHA256 == metadata["corpus_sha256"]


def test_external_corpus_preserves_bytes_and_rejects_mutation(tmp_path):
    data = "Article\n\n  whitespace matters.\r\n".encode()
    (tmp_path / "text.txt").write_bytes(data)
    metadata = {"dataset_version": "test-v1", "corpus_sha256": hashlib.sha256(data).hexdigest(),
                "text_file": "text.txt", "source": "test", "revision": "pinned", "split": "test", "preprocessing": "none"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(metadata))
    config = {"dataset_manifest": str(manifest)}
    assert load_corpus(config)[0].encode() == data
    (tmp_path / "text.txt").write_bytes(data + b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        load_corpus(config)


@pytest.mark.parametrize("extra", [{"verify_reference": "yes"}, {"dataset_manifest": ""}])
def test_dataset_settings_strict(extra):
    with pytest.raises(ValueError):
        parse_config({"workloads": [{"name": "a", "prompt_tokens": 128, "output_tokens": 16}],
                      "evaluation": {"token_budget": 32, "context_tokens": 32, "stride": 16, **extra}})


def test_reference_claim_requires_valid_window_evidence(records):
    record = deepcopy(records[2])
    record["config"]["evaluation"]["verify_reference"] = True
    record["suite_identity"]["evaluation"]["verify_reference"] = True
    record["suite_id"] = fingerprint(record["suite_identity"])
    q = record["quality"]
    q["protocol"]["verify_reference"] = True
    q["protocol_id"] = fingerprint(q["protocol"])
    q["reference_check"] = {"passed": True, "nll_sum": q["nll_sum"], "relative_tolerance": 1e-5, "absolute_tolerance": 1e-5}
    for w in q["windows"]:
        w["reference_nll_sum"] = w["nll_sum"]
    validate_record(record)
    q["windows"][0]["reference_nll_sum"] *= 1.01
    q["reference_check"]["nll_sum"] = sum(w["reference_nll_sum"] for w in q["windows"])
    with pytest.raises(ValueError, match="Reference loss"):
        validate_record(record)


def test_study_plan_counterbalances_order():
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from cachepilot.config import load_config
    spec = spec_from_file_location("study", Path(__file__).parents[1] / "scripts/run_dataset_study.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    plan = module.make_plan(load_config("configs/wikitext-qwen3.yaml"))
    assert len(plan) == 28
    for workload in ("short-128x32", "medium-512x32", "long-2048x32"):
        precisions = [p[2] for p in plan if p[3] and p[3]["name"] == workload]
        assert precisions == ["fp16", "nf4", "nf4", "fp16"] * 2
    assert [(p[2], p[4].evaluation["context_tokens"]) for p in plan[-4:]] == [
        ("fp16", 512), ("nf4", 512), ("fp16", 1024), ("nf4", 1024)]
