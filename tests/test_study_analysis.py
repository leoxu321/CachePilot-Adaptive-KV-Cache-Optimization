from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


spec = spec_from_file_location("analysis", Path(__file__).parents[1] / "scripts/analyze_dataset_study.py")
analysis = module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_process_pair_ratios_do_not_pool_inner_samples():
    result = analysis.paired_process_ratios([(1, 2), (10, 10), (2, 3), (4, 2)])
    assert result == {"ratios": [2, 1, 1.5, .5], "median": 1.25, "min": .5, "max": 2, "n": 4}


@pytest.mark.parametrize("pairs", [[(1, 2)], [(0, 1), (1, 1)], [(1, float("nan")), (1, 1)]])
def test_invalid_process_ratios_rejected(pairs):
    with pytest.raises(ValueError):
        analysis.paired_process_ratios(pairs)


def test_prefix_perplexity_is_token_weighted_and_requires_match():
    from copy import deepcopy
    import math
    a = {"suite_id": "suite", "quality": {"protocol_id": "protocol", "windows": [
        {"input_end": i + 1, "target_tokens": 256, "nll_sum": 256 * (1 if i <= 1024 else 2)}
        for i in range(256, 16385, 256)]}}
    b = deepcopy(a)
    for w in b["quality"]["windows"]:
        w["nll_sum"] += 256 * math.log(1.05)
    prefixes = analysis.quality_comparison(a, b)
    assert prefixes[0]["fp16_ppl"] == pytest.approx(math.e)
    assert prefixes[-1]["fp16_ppl"] == pytest.approx(math.exp((1024 + 15360 * 2) / 16384))
    assert all(p["ppl_increase_pct"] == pytest.approx(5) for p in prefixes)
    b["suite_id"] = "other"
    with pytest.raises(ValueError, match="matched"):
        analysis.quality_comparison(a, b)
