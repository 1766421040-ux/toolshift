"""Evaluate one arm on both grids, recording replayable actions without calling an API."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from train_compact import (CONFIG, DATA, EXTRA, PROTOCOL, ROOT, check_base, checked_inputs,
                           examples, read_jsonl, sha, shuffled_indices, write_json, write_jsonl)

from toolshift.compact import CompactPolicy
from toolshift.compact_eval import Memorizer, SlotLinear, fixtures, measure, summarize
from toolshift.io import digest
from toolshift.policies import StaticPolicy


def evaluate(name, model_dir, device, output, adapter_dir=None):
    checked_inputs()
    grids = fixtures(ROOT, PROTOCOL["stress_digest"])
    train = None
    if name not in ("static", "untrained"):
        path = DATA / "train.jsonl" if name == "original200" else EXTRA
        if path == EXTRA and sha(path) != PROTOCOL["counterfactual_sha256"]:
            raise ValueError("Wrong training data")
        train = examples(read_jsonl(path))
    seen = sorted({digest(p) for p, _, _ in train or []})
    blind = name.endswith("_blind")
    adapter = None
    if name == "static":
        policy = StaticPolicy()
    elif name == "lookup_crossed":
        policy = Memorizer(train)
    elif name == "linear_crossed":
        config = PROTOCOL["arms"]["crossed800"]
        batch = config["batch"]
        order = shuffled_indices(len(train), batch * config["steps"], config["seed"])
        policy = SlotLinear(train, order, batch)
    else:
        if not model_dir:
            raise ValueError("Set --model-dir to a local base model")
        check_base(model_dir)
        if name != "untrained":
            adapter = adapter_dir or (output / name.removesuffix("_blind") / "adapter")
        policy = CompactPolicy.load(model_dir, adapter, device=device, blind=blind)
    destination = output / name / "eval"
    destination.mkdir(parents=True, exist_ok=False)
    rows, usage = {}, {}
    for split, cases in grids.items():
        before = getattr(policy, "inputs", 0)
        started = time.perf_counter()
        rows.update(measure({split: cases}, policy, blind=blind))
        usage[split] = {"including_audit_seconds": time.perf_counter() - started,
                        "input_tokens": policy.inputs - before if hasattr(policy, "inputs") else None}
    sources = [Path(__file__).resolve(), ROOT / "scripts/train_compact.py",
               *(ROOT / "src/toolshift" / n for n in ("compact.py", "compact_data.py", "compact_eval.py",
                                                       "evaluation.py", "protocol.py", "oracle.py", "sandbox.py"))]
    report = {"arm": name, "protocol_sha256": sha(CONFIG),
              "adapter_sha256": sha(adapter / "adapter_model.safetensors") if adapter else None,
              "runtime": usage, "input_tokens": getattr(policy, "inputs", None),
              "sources_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
              "forward_calls": getattr(policy, "calls", None),
              "device": device if hasattr(policy, "calls") else None,
              "training_states": digest(seen), "results": {}, "files": {}}
    for split, traces in rows.items():
        report["files"][split] = write_jsonl(destination / f"{split}.jsonl", traces)
        report["results"][split] = summarize(traces, set(seen))
        print(name, split, report["results"][split]["overall"], flush=True)
    write_json(destination / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=[*PROTOCOL["arms"], *PROTOCOL["controls"]], required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/compact")
    args = parser.parse_args()
    evaluate(args.arm, args.model_dir, args.device, args.output, args.adapter_dir)
