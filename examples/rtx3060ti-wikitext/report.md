# WikiText-2 hardware study

Generated from validated raw RTX 3060 Ti measurements. Ratios >1 mean NF4 is slower.

## Design

Two model families; FP16 versus NF4 weights; unchanged FP16 dynamic KV cache. Each input length has four fresh-process pairs in AB/BA/AB/BA order, two warmups and five measured generations per worker (20 samples per precision/workload). Batch one, 32 output tokens, greedy non-thinking decoding; synthetic fixed-length timing prompts. Quality uses the first 16,384 WikiText-2 raw test targets, no chat template or added special tokens. Primary context/stride: 512/256; sensitivity: 1024/512. Every window is cross-checked against Transformers' masked-label loss. Prefix analyses reuse the same scored windows.

Process-pair ratio ranges describe reproducibility on this desktop, not confidence intervals. Four pairs are too few for strong population claims. Inner timing samples and overlapping quality windows are not treated as independent experiments.

## Qwen/Qwen3-0.6B

| Input × output | FP16 E2E s [IQR] | NF4 E2E s [IQR] | Paired NF4/FP16 median [min, max] | Peak reserved GiB FP16 / NF4 |
|---|---:|---:|---:|---:|
| 128 × 32 | 1.7689 [0.0352] | 2.0614 [0.0294] | 1.157 [1.123, 1.167] | 1.449 / 1.271 |
| 512 × 32 | 1.7680 [0.0183] | 2.0645 [0.0625] | 1.177 [1.156, 1.195] | 1.486 / 1.309 |
| 2048 × 32 | 2.1234 [0.0203] | 2.4357 [0.0583] | 1.147 [1.136, 1.202] | 2.117 / 1.752 |

| Context / stride | Targets | FP16 PPL | NF4 PPL | Relative increase | Reference checks |
|---|---:|---:|---:|---:|---|
| 512 / 256 | 1,024 | 22.8807 | 27.1304 | +18.57% | passed |
| 512 / 256 | 4,096 | 24.9165 | 28.5091 | +14.42% | passed |
| 512 / 256 | 8,192 | 27.5990 | 31.7450 | +15.02% | passed |
| 512 / 256 | 16,384 | 20.0241 | 22.7317 | +13.52% | passed |
| 1024 / 512 | 1,024 | 12.8320 | 14.5010 | +13.01% | passed |
| 1024 / 512 | 4,096 | 20.2613 | 22.8934 | +12.99% | passed |
| 1024 / 512 | 8,192 | 23.6203 | 26.9654 | +14.16% | passed |
| 1024 / 512 | 16,384 | 17.2282 | 19.4875 | +13.11% | passed |

### Measured selection examples (primary quality protocol)

| Workload | Memory GiB | Quality tolerance | Selection |
|---|---:|---:|---|
| short-128x32 | 1.5 | 5% | fp16 |
| short-128x32 | 1.5 | 10% | fp16 |
| short-128x32 | 1.5 | 20% | fp16 |
| short-128x32 | 2 | 5% | fp16 |
| short-128x32 | 2 | 10% | fp16 |
| short-128x32 | 2 | 20% | fp16 |
| short-128x32 | 7 | 5% | fp16 |
| short-128x32 | 7 | 10% | fp16 |
| short-128x32 | 7 | 20% | fp16 |

## Qwen/Qwen2.5-1.5B-Instruct

| Input × output | FP16 E2E s [IQR] | NF4 E2E s [IQR] | Paired NF4/FP16 median [min, max] | Peak reserved GiB FP16 / NF4 |
|---|---:|---:|---:|---:|
| 128 × 32 | 1.5315 [0.0933] | 1.7944 [0.0402] | 1.177 [1.068, 1.197] | 2.998 / 1.539 |
| 512 × 32 | 1.5353 [0.0348] | 1.8184 [0.0552] | 1.187 [1.179, 1.193] | 3.014 / 1.547 |
| 2048 × 32 | 1.9158 [0.0866] | 2.1705 [0.0386] | 1.138 [1.097, 1.142] | 3.566 / 1.963 |

| Context / stride | Targets | FP16 PPL | NF4 PPL | Relative increase | Reference checks |
|---|---:|---:|---:|---:|---|
| 512 / 256 | 1,024 | 10.7703 | 11.1383 | +3.42% | passed |
| 512 / 256 | 4,096 | 11.3340 | 12.0757 | +6.54% | passed |
| 512 / 256 | 8,192 | 12.2925 | 13.2145 | +7.50% | passed |
| 512 / 256 | 16,384 | 9.2677 | 10.0368 | +8.30% | passed |
| 1024 / 512 | 1,024 | 6.9551 | 7.2200 | +3.81% | passed |
| 1024 / 512 | 4,096 | 9.5226 | 10.1953 | +7.06% | passed |
| 1024 / 512 | 8,192 | 10.7795 | 11.6439 | +8.02% | passed |
| 1024 / 512 | 16,384 | 8.2422 | 8.9456 | +8.53% | passed |

### Measured selection examples (primary quality protocol)

| Workload | Memory GiB | Quality tolerance | Selection |
|---|---:|---:|---|
| short-128x32 | 1.5 | 5% | no feasible configuration |
| short-128x32 | 1.5 | 10% | no feasible configuration |
| short-128x32 | 1.5 | 20% | no feasible configuration |
| short-128x32 | 2 | 5% | no feasible configuration |
| short-128x32 | 2 | 10% | nf4 |
| short-128x32 | 2 | 20% | nf4 |
| short-128x32 | 7 | 5% | fp16 |
| short-128x32 | 7 | 10% | fp16 |
| short-128x32 | 7 | 20% | fp16 |

## Interpretation limits

These are local inference-loop measurements, not serving latency or published full-WikiText scores. The fixed test prefix is not a randomized sample of all articles. Context and stride change jointly in the sensitivity check, so it tests protocol robustness rather than isolating one causal factor. PPL is a language-modeling proxy, not instruction-following accuracy. The two models differ in family and training as well as size; differences cannot be attributed solely to parameter count. Synthetic timing prompts do not establish real-request latency. Desktop applications, GPU power states, and Windows WDDM can affect timing. PyTorch reserved memory excludes other processes/driver allocations; reported budgets are allocator budgets. NF4 weight compression is not equal to total-memory compression. No novel algorithm, training improvement, or general speedup is claimed.

All 90 primary-protocol budget/tolerance decisions are in `decisions.csv`; failures to satisfy either constraint return no feasible configuration. Raw source/model revisions, seeds, environment, token hashes, window losses and generated IDs are retained alongside this report.
