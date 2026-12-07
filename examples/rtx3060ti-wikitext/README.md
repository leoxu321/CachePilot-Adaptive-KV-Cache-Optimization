# Measured WikiText-2 study — RTX 3060 Ti

Executed locally on **2026-12-06**, native Windows, RTX 3060 Ti with 8 GiB VRAM.
No paid API, cloud GPU, driver changes, training or inference fallback.

Start with the generated [comparison report](report.md), [CSV summary](summary.csv),
[90 constraint decisions](decisions.csv), or [machine-readable analysis](analysis.json).
The [methodology and reproduction guide](../../docs/DATASET_STUDY.md) explains
the protocol and limitations. [Resume notes](../../docs/RESUME_NOTES.md) distinguish
defensible claims from untested explanations.

## Scope and findings

- Two pinned models, FP16/NF4 weights, unchanged FP16 KV cache; three input lengths
  (128/512/2,048), 32 output tokens and batch one.
- 48 isolated timing workers; four alternating-order process pairs per workload;
  240 measured generations plus 96 warmups.
- Eight quality workers: 16,384 WikiText-2 raw test targets each, two evaluation
  context/stride settings. All **384 window-level reference-loss checks** passed.
- At primary context/stride 512/256, NF4 increased PPL by **13.52%** for Qwen3-0.6B
  and **8.30%** for Qwen2.5-1.5B-Instruct. Sensitivity results: **13.11% / 8.53%**.
- All 24 process-pair median latency ratios exceeded 1: NF4 was slower in every
  pair. Across the six model/workload groups, median paired penalties were about
  **13.8–18.7%**. This is local evidence, not a universal quantization claim.
- The 1.5B model used **45.0–48.7% less peak reserved memory** with NF4. At 2 GiB
  and 10% PPL tolerance, NF4 is feasible across all three measured workloads.
  At 2 GiB and 5%, none is feasible: FP16 exceeds memory and NF4 exceeds quality.
- The 1.5B model's first 1,024 targets suggest only **3.42%** degradation versus
  **8.30%** at 16,384. This demonstrates a quality-budget-dependent decision,
  not proof that 16K targets represent every topic or downstream task.

Timing prompts are synthetic; WikiText is used for quality. Scores use a fixed
prefix, not the full public benchmark. See the report for all variability and
interpretation limits.

## Raw evidence

`qwen3/` and `qwen15b/` each contain 28 original worker result JSON files and the
study journal mapping process blocks to run IDs. Files were copied byte-for-byte
from `results/wikitext-qwen3` and `results/wikitext-qwen15b`; Git preserves their
original Windows line endings. No raw record was edited to improve a result.
The dataset itself is not redistributed. Preparation downloads a pinned public
Parquet file, verifies its SHA256, and saves a local text/manifest cache.

Rebuild the report without a GPU, dataset download or inference dependencies:

```powershell
python scripts/analyze_dataset_study.py --results examples/rtx3060ti-wikitext/qwen3 examples/rtx3060ti-wikitext/qwen15b --output examples/rtx3060ti-wikitext
```

The original working directories support identical-plan resume. Source,
environment, model, configuration or dataset changes require fresh result
directories; do not alter journals to make an incompatible run appear resumable.
