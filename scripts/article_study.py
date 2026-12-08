"""Replicate the 1.5B WikiText quality comparison across disjoint articles."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

from cachepilot.backend import PRECISIONS, evaluate_tokens, load_backend, seed_runtime
from cachepilot.config import fingerprint
from cachepilot.environment import comparison_environment, inspect_environment
from cachepilot.metrics import evaluation_windows
from cachepilot.runner import child_environment
from cachepilot.storage import write_json
from prepare_wikitext import REVISION, SOURCE_SHA256

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PREFIX_LENGTH = 16385  # one context token plus the original 16,384 targets
COUNT = 32
TARGETS = 512
SEED = 42
EVAL = {"token_budget": TARGETS, "context_tokens": 512, "stride": 256, "verify_reference": True}
TITLE = re.compile(r"= ([^=].*?) =")


def article_spans(rows):
    """Article character offsets in the exact two-LF-joined reference text."""
    starts = []
    offset = 0
    for i, row in enumerate(rows):
        m = TITLE.fullmatch(row.strip())
        if m:
            starts.append((i, offset, m[1]))
        offset += len(row) + 2
    for i, (row, start, title) in enumerate(starts):
        end = starts[i + 1][1] - 2 if i + 1 < len(starts) else offset - 2
        yield row, start, end, title


def passages(rows, tokenizer):
    text = "\n\n".join(rows)
    old = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=False, verbose=False)
    cutoff = old["offset_mapping"][PREFIX_LENGTH - 1][1]
    old_hash = fingerprint(old["input_ids"][:PREFIX_LENGTH])
    eligible = []
    for row, start, end, title in article_spans(rows):
        if start < cutoff:
            continue
        ids = tokenizer.encode(text[start:end], add_special_tokens=False)
        if len(ids) > TARGETS:
            eligible.append((row, title, ids))
    rng = random.Random(SEED)
    selections = []
    for row, title, ids in rng.sample(eligible, COUNT):
        offset = rng.randrange(len(ids) - TARGETS)
        metadata = {"row": row, "title": title, "article_tokens": len(ids), "offset": offset}
        selections.append((metadata, ids[offset:offset + TARGETS + 1]))
    return selections, {"eligible_articles": len(eligible), "excluded_prefix_end_char": cutoff,
                        "original_prefix_token_hash": old_hash}


def score(precision, root, parquet):
    import pyarrow.parquet as pq
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected WikiText Parquet digest")
    seed_runtime(SEED)
    model, tokenizer = load_backend(MODEL, MODEL_SHA, precision)
    if model.config._commit_hash != MODEL_SHA:
        raise ValueError("Unexpected model revision")
    rows = pq.read_table(parquet, columns=["text"])["text"].to_pylist()
    selections, sampling = passages(rows, tokenizer)
    env = inspect_environment()
    record = {"model": MODEL, "revision": MODEL_SHA, "precision": precision,
              "precision_settings": PRECISIONS[precision], "environment": env,
              "started_at": datetime.now(timezone.utc).isoformat(), "seed": SEED,
              "source": "Salesforce/wikitext/wikitext-2-raw-v1/test", "source_revision": REVISION,
              "source_sha256": SOURCE_SHA256, "sampling": sampling, "passages": []}
    for article, ids in selections:
        quality = evaluate_tokens(model, ids, EVAL, article, article["article_tokens"])
        record["passages"].append(quality)
    write_json(root / f"{precision}.json", record)


def losses(record, precision):
    expected = (MODEL, MODEL_SHA, precision, PRECISIONS[precision], SOURCE_SHA256, REVISION, SEED)
    actual = tuple(record[k] for k in ("model", "revision", "precision", "precision_settings",
                                        "source_sha256", "source_revision", "seed"))
    if actual != expected:
        raise ValueError("Unexpected model, precision or corpus identity")
    result = {}
    for q in record["passages"]:
        p = q["protocol"]
        if (any(p.get(k) != v for k, v in EVAL.items()) or fingerprint(p) != q["protocol_id"]
                or q["target_tokens"] != TARGETS or not q["reference_check"]["passed"]):
            raise ValueError("Invalid evaluation protocol")
        observed = []
        for w in q["windows"]:
            observed.append((w["input_start"], w["input_end"], w["target_start"]))
            if (w["target_tokens"] != w["input_end"] - w["target_start"]
                    or not math.isfinite(w["nll_sum"]) or w["nll_sum"] < 0
                    or not math.isclose(w["nll_sum"], w["reference_nll_sum"], rel_tol=1e-5, abs_tol=1e-5)):
                raise ValueError("Invalid window loss")
        if observed != list(evaluation_windows(TARGETS, EVAL["context_tokens"], EVAL["stride"])):
            raise ValueError("Invalid target coverage")
        total = sum(w["nll_sum"] for w in q["windows"])
        if total != q["nll_sum"] or not math.isclose(math.exp(total / TARGETS), q["perplexity"]):
            raise ValueError("Inconsistent passage loss")
        if p["row"] in result:
            raise ValueError("Repeated article")
        result[p["row"]] = (q["protocol_id"], total / TARGETS)
    if len(result) != COUNT:
        raise ValueError("Incomplete article sample")
    return result


def analyze(root, prefix_record):
    raw = [json.loads((root / f"{p}.json").read_text(encoding="utf-8")) for p in ("fp16", "nf4")]
    if (raw[0]["sampling"] != raw[1]["sampling"] or
            comparison_environment(raw[0]["environment"]) != comparison_environment(raw[1]["environment"])):
        raise ValueError("Sampling or environment differs between precisions")
    prefix = json.loads(prefix_record.read_text(encoding="utf-8"))
    if (prefix["quality"]["protocol"]["token_ids_sha256"] != raw[0]["sampling"]["original_prefix_token_hash"]
            or prefix["model_revision"] != MODEL_SHA):
        raise ValueError("Excluded prefix differs from archived study")
    baseline, candidate = [losses(r, p) for r, p in zip(raw, ("fp16", "nf4"))]
    if baseline.keys() != candidate.keys() or any(baseline[i][0] != candidate[i][0] for i in baseline):
        raise ValueError("Paired passages differ")
    deltas = [candidate[i][1] - baseline[i][1] for i in sorted(baseline)]
    def penalty(sample):
        return 100 * math.expm1(math.fsum(sample) / len(sample))
    rng = random.Random(SEED)
    reps = sorted(penalty(rng.choices(deltas, k=COUNT)) for _ in range(10000))
    from statistics import quantiles
    percentiles = quantiles(reps, n=1000, method="inclusive")
    return {"articles": COUNT, "targets": COUNT * TARGETS,
            "fp16_ppl": math.exp(math.fsum(x[1] for x in baseline.values()) / COUNT),
            "nf4_ppl": math.exp(math.fsum(x[1] for x in candidate.values()) / COUNT),
            "ppl_increase_pct": penalty(deltas), "article_bootstrap_95_pct": [percentiles[24], percentiles[974]],
            "bootstrap_repetitions": len(reps), "bootstrap_seed": SEED,
            "articles_within_5_pct": sum(penalty([d]) <= 5 for d in deltas),
            "articles_within_10_pct": sum(penalty([d]) <= 10 for d in deltas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/article-study"))
    parser.add_argument("--parquet", type=Path, default=Path(".cache/datasets/wikitext2/test.parquet"))
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--worker", choices=("fp16", "nf4"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        score(args.worker, args.output, args.parquet)
        return
    if not args.analyze_only:
        args.output.mkdir(parents=True, exist_ok=False)
        for precision in ("fp16", "nf4"):
            print(f"Scoring {COUNT} articles with {precision}", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", precision, "--output", str(args.output),
                            "--parquet", str(args.parquet)], check=True, timeout=900, env=child_environment(SEED))
    archive = Path(__file__).resolve().parents[1] / "examples/rtx3060ti-wikitext/qwen15b"
    original = json.loads((archive / "study.json").read_text(encoding="utf-8"))["runs"]["quality-ctx512-fp16"]
    summary = analyze(args.output, archive / f"{original}.result.json")
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
