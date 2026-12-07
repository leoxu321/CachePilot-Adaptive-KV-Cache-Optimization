# Public-dataset validation study

This phase tests whether the earlier small-corpus findings survive a larger,
externally sourced quality evaluation and fresh-process timing repetitions. It
adds experimental depth without claiming a new quantization algorithm.

Completed results: [generated report](../examples/rtx3060ti-wikitext/report.md),
[raw archive](../examples/rtx3060ti-wikitext/README.md), and
[verification record](DATASET_STUDY_VALIDATION.md).

## Questions specified before running

1. Does NF4 reduce total lifecycle GPU allocation for these two models?
2. Is its measured latency consistently better or worse across input lengths
   and fresh-process repetitions?
3. Does its relative perplexity penalty survive a longer text prefix and a
   second evaluation context/stride setting?
4. Under which measured memory and quality constraints does the preferred
   configuration change, or become infeasible?

The quality threshold is not adjusted to make NF4 pass. The analysis reports
5%, 10%, and 20% tolerances as user choices, including rejected alternatives.

## Dataset and reproducibility

Use the **test** split of [Salesforce WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext),
revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The pinned Parquet file has
SHA256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`.
Preparation joins all 4,358 rows in source order with two LF characters,
preserving empty rows and original whitespace, then writes UTF-8. Resulting
text SHA256: `696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83`.
The manifest records upstream source, revision, split, preprocessing, and both hashes.
Dataset license: CC-BY-SA-3.0 / GFDL as stated in the upstream card. Dataset text
stays in the ignored local cache; the repository contains metadata and measurements.

Each model tokenizes the same source text with its own pinned tokenizer. Within
each model, FP16 and NF4 must have identical token IDs, budget, windows and
protocol fingerprint. Cross-model perplexity is not used for configuration
selection. The fixed budget is **16,384 scored targets** plus one initial
context token, selected as a deterministic prefix. It is a bounded subset,
not the full WikiText-2 benchmark or a randomized sample of Wikipedia.

Use [strided perplexity evaluation](https://huggingface.co/docs/transformers/perplexity):
score every target exactly once, sum FP32 cross entropy, divide by target count,
then exponentiate. No padding, chat template, added BOS/EOS, or generation is
used for quality. Primary context/stride is 512/256; sensitivity is 1024/512.
The latter changes two factors together: interpret it as protocol robustness,
not a causal context-length ablation. The 1,024/4,096/8,192/16,384-target prefix
curves are derived from the same window losses, without selective reruns.

With `evaluation.verify_reference: true`, every window is also evaluated through
Transformers' `labels` path with unscored labels masked to `-100`. Its internally
shifted mean loss, multiplied by the number of scored targets, must agree with
CachePilot's explicit cross entropy within `rtol=1e-5, atol=1e-5`. A mismatch is
an error, not an accepted observation. This checks loss shifting, target masks
and normalization; both paths still share the model implementation and are not
an independent assessment of model quality.

## Timing design

Per model: 128, 512 and 2,048 input tokens; 32 generated tokens; batch one.
Four fresh-process pairs per workload, with order FP16/NF4, NF4/FP16,
FP16/NF4, NF4/FP16. The first pair satisfies the FP16-before-quantization guard.
Each worker does two warmups and five measured generations. There are 24 timing
workers and four evaluation workers per model, 56 workers across both models.
Within a worker, input length, exact prompt IDs, output length, seed, attention,
greedy decoding and FP16 dynamic KV cache are fixed. No offload or fallback.

Latency workloads still use synthetic repeated text to control exact lengths.
WikiText is used for quality. This does **not** claim real-request traffic or
dataset-prompt serving latency. Existing measurement boundaries remain: device
input through final device token, with CUDA synchronization; loading, tokenization,
host/device transfer and text decoding outside the timed generation loop.

The report gives pooled median/IQR and the median/range of four paired process
latency ratios. Pair ratios use each worker's median. Inner samples are not
independent process replicates. No confidence interval or significance claim is
made from four pairs. Alternating order reduces order bias but does not eliminate
desktop load, power-state, thermal, or Windows WDDM effects.

The study journal pins code/controller hashes, dataset metadata, environment and
configuration. Re-running the identical command reuses successful validated
workers; changed identity requires a new output directory. A failed worker stops
the study, preserving evidence. Run only one controller per output directory.

## Reproduce locally

From repository root, with the documented CUDA environment and both model
snapshots already cached:

```powershell
.\.venv\Scripts\python -m pip install -e ".[dataset]"
.\.venv\Scripts\python scripts/prepare_wikitext.py
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python scripts/run_dataset_study.py --config configs/wikitext-qwen3.yaml
.\.venv\Scripts\python scripts/run_dataset_study.py --config configs/wikitext-qwen15b.yaml
.\.venv\Scripts\python scripts/analyze_dataset_study.py --results results/wikitext-qwen3 results/wikitext-qwen15b --output results/wikitext-study
```

The ordinary CLI also accepts the dataset configs; a single `benchmark` command
runs one block, not the four-block study:

```powershell
cachepilot benchmark --config configs/wikitext-qwen3.yaml
cachepilot evaluate --config configs/wikitext-qwen3.yaml
cachepilot recommend --results results/wikitext-qwen3 --workload short-128x32 --memory-budget-gb 2 --max-perplexity-increase-pct 5
```

Use a fresh `results_dir` when running that shorter workflow so its measurements
do not get pooled with the study. The primary quality suite is paired with timing
results; sensitivity evaluations belong to a separate suite and cannot silently
replace the primary quality constraint.

## Interview discussion

The engineering work is reproducible experiment design, correctness verification,
isolating CUDA process lifetimes, tracking the precision of weights versus KV
cache, and enforcing measured quality/memory constraints. Explain why 4-bit
weights need not produce faster decoding, why total reserved memory does not
shrink by four times, and why a tiny quality corpus can give unstable conclusions.
Treat kernel overhead or bandwidth explanations as hypotheses unless a profiler
tests them. Results support hardware-specific comparisons, not causal kernel claims.

Remaining depth options: disjoint article-level samples or a second domain;
dataset-derived serving-like prompt workloads; GPU profiler traces; more process
replicates under controlled background load; and optional KV-cache quantization.
These are future experiments, not completed resume claims.
