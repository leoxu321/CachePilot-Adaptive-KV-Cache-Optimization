"""Rebuild cross-model study tables from validated observations, without new inference."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from cachepilot.results import comparison_rows, load_results, recommend
from cachepilot.storage import write_json


def paired_process_ratios(pairs):
    """The independent repetition unit is a fresh process, not its inner samples."""
    if len(pairs) < 2:
        raise ValueError("At least two paired process repetitions required")
    ratios = []
    for fp16, nf4 in pairs:
        if fp16 <= 0 or nf4 <= 0 or not math.isfinite(fp16 + nf4):
            raise ValueError("Process medians must be positive and finite")
        ratios.append(nf4 / fp16)
    return {"ratios": ratios, "median": statistics.median(ratios),
            "min": min(ratios), "max": max(ratios), "n": len(ratios)}


def quality_comparison(fp16, nf4):
    a, b = fp16["quality"], nf4["quality"]
    if fp16["suite_id"] != nf4["suite_id"] or a["protocol_id"] != b["protocol_id"]:
        raise ValueError("Quality comparison requires matched model, environment and protocol")
    prefixes = []
    for budget in (1024, 4096, 8192, 16384):
        windows = [[w for w in q["windows"] if w["input_end"] <= budget + 1] for q in (a, b)]
        if any(sum(w["target_tokens"] for w in ws) != budget for ws in windows):
            raise ValueError("Prefix budget does not align to complete target windows")
        means = [sum(w["nll_sum"] for w in ws) / budget for ws in windows]
        prefixes.append({"targets": budget, "fp16_ppl": math.exp(means[0]), "nf4_ppl": math.exp(means[1]),
                         "ppl_increase_pct": math.expm1(means[1] - means[0]) * 100})
    return prefixes


def analyze(roots, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# WikiText-2 hardware study", "",
             "Generated from validated raw RTX 3060 Ti measurements. Ratios >1 mean NF4 is slower.", "",
             "## Design", "",
             "Two model families; FP16 versus NF4 weights; unchanged FP16 dynamic KV cache. "
             "Each input length has four fresh-process pairs in AB/BA/AB/BA order, "
             "two warmups and five measured generations per worker (20 samples per precision/workload). "
             "Batch one, 32 output tokens, greedy non-thinking decoding; synthetic fixed-length timing prompts. "
             "Quality uses the first 16,384 WikiText-2 raw test targets, no chat template or added special tokens. "
             "Primary context/stride: 512/256; sensitivity: 1024/512. Every window is cross-checked "
             "against Transformers' masked-label loss. Prefix analyses reuse the same scored windows.", "",
             "Process-pair ratio ranges describe reproducibility on this desktop, not confidence intervals. "
             "Four pairs are too few for strong population claims. Inner timing samples and overlapping "
             "quality windows are not treated as independent experiments.", ""]
    numerical = {"models": []}
    flat_rows = []
    decisions = []
    for root in map(Path, roots):
        records = load_results(root)
        by_id = {r["run_id"]: r for r in records}
        journal = json.loads((root / "study.json").read_text(encoding="utf-8"))
        if journal["status"] != "complete" or len(journal["runs"]) != 28:
            raise ValueError("Study must have all 28 planned successful workers")
        if set(by_id) != set(journal["runs"].values()):
            raise ValueError("Results contain observations outside the declared study plan")
        runs = {label: by_id[run_id] for label, run_id in journal["runs"].items()}
        if any(r["status"] != "ok" for r in runs.values()):
            raise ValueError("Study contains unsuccessful observations")
        config = journal["identity"]["config"]
        model = config["model"]
        model_result = {"model": model, "timings": [], "quality": []}
        lines.extend([f"## {model}", "",
                      "| Input × output | FP16 E2E s [IQR] | NF4 E2E s [IQR] | Paired NF4/FP16 median [min, max] | Peak reserved GiB FP16 / NF4 |",
                      "|---|---:|---:|---:|---:|"])
        rows = comparison_rows(records)
        for workload in config["workloads"]:
            name = workload["name"]
            paired = [(runs[f"block{i}-{name}-fp16"], runs[f"block{i}-{name}-nf4"]) for i in range(4)]
            if len({r["suite_id"] for pair in paired for r in pair}) != 1 or len({r["workload_id"] for pair in paired for r in pair}) != 1:
                raise ValueError("Timing blocks are not comparable")
            stats = paired_process_ratios([(a["summary"]["e2e_s"]["median"], b["summary"]["e2e_s"]["median"]) for a, b in paired])
            group = {r["configuration"]: r for r in rows if r["workload"] == name}
            a, b = group["fp16"], group["nf4"]
            ga, gb = (r["peak_reserved_bytes"] / 2**30 for r in (a, b))
            lines.append(f"| {workload['prompt_tokens']} × {workload['output_tokens']} | {a['e2e_s']['median']:.4f} [{a['e2e_s']['iqr']:.4f}] | {b['e2e_s']['median']:.4f} [{b['e2e_s']['iqr']:.4f}] | {stats['median']:.3f} [{stats['min']:.3f}, {stats['max']:.3f}] | {ga:.3f} / {gb:.3f} |")
            model_result["timings"].append({"workload": workload, "process_ratios": stats,
                "fp16": a, "nf4": b, "reserved_memory_reduction_pct": (1 - gb / ga) * 100})
            for r in (a, b):
                flat_rows.append({"model": model, "workload": name, "configuration": r["configuration"],
                    "median_e2e_s": r["e2e_s"]["median"], "iqr_e2e_s": r["e2e_s"]["iqr"],
                    "decode_tokens_per_s": r["decode_tokens_per_s"]["median"], "ttft_s": r["ttft_s"]["median"],
                    "peak_reserved_gib": r["peak_reserved_bytes"] / 2**30,
                    "perplexity": r["perplexity"], "perplexity_increase_pct": r["perplexity_increase_pct"]})
            for budget in (1.3, 1.5, 2, 3, 7):
                for tolerance in (5, 10, 20):
                    decision = recommend(records, budget, tolerance, workload=name)
                    decisions.append({"model": model, "workload": name, "memory_budget_gib": budget,
                        "max_perplexity_increase_pct": tolerance, "configuration":
                        decision["selection"]["configuration"] if decision["selection"] else "no feasible configuration"})
        lines.extend(["", "| Context / stride | Targets | FP16 PPL | NF4 PPL | Relative increase | Reference checks |",
                      "|---|---:|---:|---:|---:|---|"])
        for context in (512, 1024):
            a, b = (runs[f"quality-ctx{context}-{p}"] for p in ("fp16", "nf4"))
            if not all(r["quality"].get("reference_check", {}).get("passed") is True for r in (a, b)):
                raise ValueError("Missing reference loss verification")
            prefixes = quality_comparison(a, b)
            for row in prefixes:
                lines.append(f"| {context} / {context // 2} | {row['targets']:,} | {row['fp16_ppl']:.4f} | {row['nf4_ppl']:.4f} | {row['ppl_increase_pct']:+.2f}% | passed |")
            model_result["quality"].append({"context": context, "prefixes": prefixes,
                "fp16_run_id": a["run_id"], "nf4_run_id": b["run_id"]})
        lines.extend(["", "### Measured selection examples (primary quality protocol)", "",
                      "| Workload | Memory GiB | Quality tolerance | Selection |", "|---|---:|---:|---|"])
        for d in decisions:
            if d["model"] == model and d["workload"] == config["workloads"][0]["name"] and d["memory_budget_gib"] in (1.5, 2, 7):
                lines.append(f"| {d['workload']} | {d['memory_budget_gib']} | {d['max_perplexity_increase_pct']}% | {d['configuration']} |")
        lines.append("")
        numerical["models"].append(model_result)
    lines.extend(["## Interpretation limits", "",
        "These are local inference-loop measurements, not serving latency or published full-WikiText scores. "
        "The fixed test prefix is not a randomized sample of all articles. Context and stride change jointly in "
        "the sensitivity check, so it tests protocol robustness rather than isolating one causal factor. "
        "PPL is a language-modeling proxy, not instruction-following accuracy. The two models differ in family "
        "and training as well as size; differences cannot be attributed solely to parameter count. "
        "Synthetic timing prompts do not establish real-request latency. Desktop applications, GPU power states, "
        "and Windows WDDM can affect timing. PyTorch reserved memory excludes other processes/driver allocations; "
        "reported budgets are allocator budgets. NF4 weight compression is not equal to total-memory compression. "
        "No novel algorithm, training improvement, or general speedup is claimed.", "",
        "All 90 primary-protocol budget/tolerance decisions are in `decisions.csv`; failures to satisfy either "
        "constraint return no feasible configuration. Raw source/model revisions, seeds, environment, token hashes, "
        "window losses and generated IDs are retained alongside this report.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(output / "analysis.json", numerical)
    for name, data in (("summary.csv", flat_rows), ("decisions.csv", decisions)):
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return output / "report.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(analyze(args.results, args.output))
