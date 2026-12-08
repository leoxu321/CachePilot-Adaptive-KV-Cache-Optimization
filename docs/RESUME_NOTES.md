# CachePilot: evidence-backed resume and interview notes

## Resume wording

Use one or two bullets, adapted to your own contribution and space:

- Built a local GPU inference tuner in Python/PyTorch that selects measured
  FP16/NF4 configurations under VRAM and perplexity constraints; benchmarked two
  Qwen models across three input lengths using 48 isolated CUDA processes and
  240 measured generations on an RTX 3060 Ti.
- Validated quantization quality on 16,384 WikiText-2 targets per model with
  384 reference-loss checks; measured 45–49% lower reserved memory for the 1.5B
  model with NF4, alongside slower decoding and an 8.30% perplexity increase.

These figures come from the [archived experiment](../examples/rtx3060ti-wikitext/report.md).
They describe comparisons of existing implementations, not a novel algorithm or
speedup you invented. Do not convert perplexity changes into “accuracy loss.”

## A useful interview walkthrough

**Problem.** An 8 GiB consumer GPU forces memory/latency/quality tradeoffs. A
4-bit configuration is smaller, but that alone does not establish faster or
acceptable inference. The tool makes a decision using measurements and explicit
constraints, and returns no feasible configuration when necessary.

**Implementation decisions.** Each configuration/workload runs in a separate
process so CUDA allocations do not leak into subsequent configurations. CUDA
synchronization bounds the first-token and decode phases. Model load, warmup and
measured runs are distinct. Weights change precision; the KV cache stays FP16.
Configuration/model/dataset/environment fingerprints keep incompatible results
out of the same recommendation. Failures remain visible.

**Validation.** A pinned public dataset replaces the tiny prose corpus as the
stronger quality study. Every token target is scored once; the explicit loss is
cross-checked against Transformers' masked-label loss. Four fresh-process pairs
alternate precision order. Report process-level ratios separately from within-
process samples; do not pretend 20 samples are 20 independent fresh experiments.

**Finding 1 — memory savings are not a speedup.** For 1.5B, NF4 reduced peak
reserved memory by 45.0–48.7%, but each paired process measurement was slower than
FP16. At 128 inputs/32 outputs, pooled median latency was 1.5315 s FP16 versus
1.7944 s NF4. Kernel overhead, dequantization, and GPU utilization are plausible
explanations, but this study did not profile them and cannot establish a cause.

**Finding 2 — evaluation size can change a decision.** At 512/256 context/stride,
the 1.5B model's NF4 penalty was 3.42% on the first 1K WikiText targets and 8.30%
on the first 16K. A 5% quality threshold would pass the small subset and fail the
larger one. This motivates documenting sample selection and budget, rather than
reporting one convenient PPL value. Both are fixed prefixes, so 16K still does
not establish general task quality.

**Finding 3 — constraints change the useful configuration.** At 2 GiB and a 10%
PPL tolerance, only NF4 fits the measured 1.5B workloads. Tightening tolerance to
5% leaves none feasible. Relaxing memory to 7 GiB makes FP16 the latency winner.
The result is a measured configuration choice, not an inferred learned policy.

**What happened on new articles?** I held the token budget fixed and sampled 32
articles beyond the original prefix. For the 1.5B model, NF4 increased pooled
perplexity by 8.58%, close to the original 8.30%. Ten of 32 passages exceeded
10% individually. A user choosing a quality budget needs to decide whether it
applies across a workload or to each passage. [Article replication](../examples/rtx3060ti-articles/README.md)

**Limits and next experiment.** Measurements cover one Windows desktop GPU,
two model families, synthetic timing prompts and English Wikipedia text. A
second domain could test the quality result further. Profiler traces could
test explanations for the latency differences.
