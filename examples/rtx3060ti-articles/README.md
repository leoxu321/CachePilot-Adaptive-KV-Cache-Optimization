# Does the 1.5B quality decision hold across WikiText articles?

The [original study](../rtx3060ti-wikitext/report.md) measured an 8.30% NF4 perplexity increase over FP16 on the first 16,384 targets. This follow-up keeps the model revision, dataset revision, number of targets, context limit (512), stride (256), and reference loss check fixed.

## Measured result

On the RTX 3060 Ti, FP16 scored **13.2113** pooled perplexity and NF4 scored **14.3443**. The relative increase was **8.58%**, compared with **8.30%** on the original prefix. Both samples exceed the 5% quality limit and satisfy 10%.

The paired article bootstrap interval was **7.30% to 9.94%**. Only **3 of 32** passages met the 5% limit individually, and **22 of 32** met 10%. Ten passages exceeded the 10% limit despite the pooled score passing it. All 128 window-level checks against Transformers' reference loss passed. The experiment measures language-modeling quality on these passages.

[Summary](summary.json) · [FP16 losses](fp16.json) · [NF4 losses](nf4.json)

## How the sample was drawn

1. Reconstruct the pinned WikiText-2 raw test split. Use tokenizer character offsets to locate the end of the original prefix. Verify its token hash against the archived FP16 evaluation.
2. Split the source at top-level article headings. Keep subsection headings inside their article. Exclude every article starting before the prefix ends and every article shorter than 513 tokens.
3. Sample 32 eligible articles without replacement using Python's random generator with seed 42. In each article, draw a start uniformly from the offsets that leave 513 tokens. Use one token as initial context and score 512 targets. Context resets at each passage.
4. Load FP16 and NF4 in separate processes. Record the article's source row, title, token offset, token hash, window losses, and masked-label reference losses for both precisions. Pair on article and protocol identity before computing changes.

Calculate pooled perplexity by summing the negative log likelihood for all targets, dividing by 16,384 and exponentiating. Each article has equal weight. For the 95% percentile interval, resample 32 **paired articles** with replacement 10,000 times (seed 42) and recompute the pooled relative increase each time. This interval describes variation across sampled passages. It omits variation among offsets within the same article, other text domains, and model families. Shorter passages also reset context more often than the original continuous prefix.

## Reproduce

From the repository root with the documented project environment, pinned model snapshot and prepared WikiText cache:

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python scripts/article_study.py --output results/article-replication
```

Use a fresh output directory for an independent run. To rebuild the statistics from these archived losses using the base package:

```powershell
python scripts/article_study.py --analyze-only --output examples/rtx3060ti-articles
```
