"""Four alternating-order process blocks, plus a declared context sensitivity check.

No statistical stopping or winner-dependent reruns. Completed validated workers
are reused only under an identical plan, source digest and hardware/software identity.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from cachepilot.config import fingerprint, load_config
from cachepilot.corpus import load_corpus
from cachepilot.environment import comparison_environment, inspect_environment
from cachepilot.report import write_report
from cachepilot.results import validate_record
from cachepilot.runner import resolve_revision, run_isolated
from cachepilot.storage import write_json


def make_plan(config):
    plan = []
    for block in range(4):
        order = ["fp16", "nf4"] if block % 2 == 0 else ["nf4", "fp16"]
        for workload in config.workloads:
            for precision in order:
                plan.append((f"block{block}-{workload['name']}-{precision}", "benchmark", precision, workload, config))
    for context in (512, 1024):
        evaluation = {**config.evaluation, "context_tokens": context, "stride": context // 2}
        variant = replace(config, evaluation=evaluation)
        for precision in ("fp16", "nf4"):
            plan.append((f"quality-ctx{context}-{precision}", "evaluate", precision, None, variant))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.configurations != ["fp16", "nf4"] or config.evaluation["context_tokens"] != 512 or config.evaluation["stride"] != 256:
        raise ValueError("Study requires FP16/NF4 and primary context 512, stride 256")
    env = inspect_environment()
    if not env["cuda_available"]:
        raise ValueError(env["guidance"])
    _, corpus = load_corpus(config.evaluation)
    import cachepilot
    source_root = Path(cachepilot.__file__).parent
    source_hash = fingerprint({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_root.glob("*.py"))})
    identity = {"config": config.to_dict(), "revision": resolve_revision(config),
                "environment": comparison_environment(env), "corpus": corpus,
                "package_source_sha256": source_hash,
                "controller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "design": "four-process-blocks-AB-BA-AB-BA-v1"}
    root = Path(config.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    journal_path = root / "study.json"
    if journal_path.exists():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if journal["identity"] != identity:
            raise ValueError("Study identity changed; use a new results directory")
    else:
        journal = {"identity": identity, "identity_id": fingerprint(identity), "runs": {}, "status": "running"}
        write_json(journal_path, journal)
    baseline_ok = set()
    for label, kind, precision, workload, variant in make_plan(config):
        run_id = fingerprint({"study": journal["identity_id"], "label": label})[:32]
        request = {"kind": kind, "configuration": precision, "revision": identity["revision"],
                   "config": variant.to_dict(), "workload": workload, "run_id": run_id}
        if precision == "nf4" and (workload["name"] if workload else config.workloads[0]["name"]) not in baseline_ok:
            raise ValueError("A successful FP16 workload must precede NF4")
        path = root / f"{run_id}.result.json"
        cached = path.exists()
        print(label, flush=True)
        record = validate_record(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else run_isolated(request, root)
        validate_record(record)
        if record["run_id"] != run_id or record["config"] != variant.to_dict() or record["workload"] != workload:
            raise ValueError("Cached worker does not match study request")
        journal["runs"][label] = run_id
        write_json(journal_path, journal)
        if record["status"] != "ok":
            raise ValueError(f"Study stopped on {record['status']}: {record.get('error')}; evidence retained")
        if kind == "benchmark" and precision == "fp16":
            baseline_ok.add(workload["name"])
        print(f"  {record['status']} ({'cached' if cached else 'new'})", flush=True)
    journal["status"] = "complete"
    write_json(journal_path, journal)
    write_report(root)
    print(f"Completed {len(journal['runs'])} workers: {root}", flush=True)


if __name__ == "__main__":
    main()
