# Dataset study validation

Verified **2026-12-06** on the local Windows RTX 3060 Ti (8 GiB), Python 3.12.6,
PyTorch 2.10.0+cu128, Transformers 4.57.6 and bitsandbytes 0.49.2. The exact
hardware/software/environment record is included in every successful raw worker.
The optional preparation dependency is PyArrow 19.0.1; core runtime dependencies
are unchanged. The package wheel remains version 0.2.0; Git and source digests
identify this experiment's implementation.

## Executed checks

- `python -m pytest -q`: **91 passed, 6 skipped** (GPU tests opt in).
- With `CACHEPILOT_GPU_TESTS=1`, `python -m pytest tests/test_gpu_integration.py -q`:
  **6 passed** in 22.69 seconds. Four generation comparisons against Transformers
  greedy generation (FP16/NF4, batches 1/2), and two legacy-corpus reference-loss
  checks. Fourteen upstream `torch.jit.script_method` deprecation warnings.
- Both four-block public-dataset studies: **56/56 successful workers**, **240
  measured generations**, **96 warmups**, **384 passing reference-loss windows**.
- Identical-plan resume: both controllers reported all 28 workers cached;
  no replacement GPU measurements launched.
- All archived records passed `validate_record`; copied worker/journal bytes
  match the original working results. Source archives for earlier studies remain
  unchanged.
- Generated the combined Markdown report, numerical JSON, summary CSV and 90
  constraint decisions from the archived records, without inference.
- Verified actual-data decisions: 0.6B at 1.3 GiB/20% selects NF4 and at 1.3 GiB/5%
  selects none; 1.5B at 2 GiB/10% selects NF4 for all three workloads and at
  2 GiB/5% selects none. At 7 GiB/5%, FP16 wins both models.
- `python -m pip check`: no broken requirements.
- Wheel built with `python -m pip wheel . --no-deps --no-build-isolation --no-cache-dir --wheel-dir dist`;
  verified it includes the new corpus loader and unchanged packaged regression text.
  The initial cached wheel attempt could not write the user-level pip cache;
  disabling pip caching resolved that environment permission issue.

## Scope limits

This validates the supported native Windows CUDA backend on one desktop, not
Linux/WSL or other GPUs. The new study did not force OOM or test a serving API.
Timing uses synthetic fixed-length prompts. Quality uses a fixed 16K-target
WikiText-2 test prefix, not the full test split or instruction-following tasks.
Four process pairs provide descriptive variability, not strong statistical
population guarantees. No background applications were terminated. No kernel
profiling was performed; causes of NF4 latency overhead remain hypotheses.

See [methodology/reproduction](DATASET_STUDY.md), the [generated report](../examples/rtx3060ti-wikitext/report.md),
and [resume notes](RESUME_NOTES.md). Dataset-derived timing prompts, disjoint
article samples, profiler analysis, and KV-cache quantization remain future work.
