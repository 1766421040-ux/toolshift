"""Recheck the scope experiment across three fixed training seeds with SQLite."""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

from scope_ablation import (RELEASE, Intervention, CompactPolicy, ExactOracle, StaticPolicy,
                            episode_objects, grid, run_case)
from train_compact import PROTOCOL, ROOT, check_base, sha
from verify_compact import load, require
from toolshift.compact_eval import fixtures
from toolshift.io import canonical, digest, read_jsonl, write_json

ARMS = {17: "crossed800", 29: "crossed800_s29", 43: "crossed800_s43"}


def write_order_free(actions):
    """Only the final numeric and collection writes commute in these tasks."""
    if len(actions) >= 2:
        left, right = actions[-2:]
        if left in "KLMN" and right in "GHIJ":
            return actions[:-2] + right + left
    return actions


def results(rows, reference):
    exact = [len({r["wide"]["actions"] for r in triple}) == 1 for triple in zip(*rows.values())]
    commuting = [len({write_order_free(r["wide"]["actions"]) for r in triple}) == 1
                 for triple in zip(*rows.values())]
    report = {"episodes": len(exact), "wide_exact": sum(exact), "wide_commuting": sum(commuting),
              "wide_same_scores": sum(len({canonical({k: v for k, v in r["wide"].items()
                                                    if k not in {"actions", "prompt"}})
                                           for r in triple}) == 1 for triple in zip(*rows.values()))}
    for seed, cases in rows.items():
        section = report[str(seed)] = {}
        for arm in ("native", "wide"):
            section[arm] = {k: sum(r[arm][k] for r in cases)
                            for k in ("robust", "actual", "cost", "queries", "violation", "uncertified")}
        section["losses"] = sum(r["native"]["robust"] and not r["wide"]["robust"] for r in cases)
        section["gains"] = sum(not r["native"]["robust"] and r["wide"]["robust"] for r in cases)
        if reference:
            successes = [(r["native"]["actions"], t["actions"]) for r, t in zip(cases, reference)
                         if r["native"]["robust"] and t["robust_success"]]
            section["both_success"] = len(successes)
            section["exact_static"] = sum(a == b for a, b in successes)
            section["commuting_static"] = sum(write_order_free(a) == write_order_free(b)
                                              for a, b in successes)
    return report


def run(base, root, output):
    if base:
        check_base(base)
        output.mkdir(parents=True, exist_ok=False)
    tasks = fixtures(ROOT, PROTOCOL["stress_digest"])
    tasks["grid"] = grid()
    tables, policies, paths = {}, {}, {}
    report = {"script_sha256": sha(Path(__file__)), "adapters": {}, "decisions": {}}
    for seed, arm in ARMS.items():
        adapter = root / arm / "adapter"
        identity = load(root / arm / "training.json")["adapter_sha256"]
        report["adapters"][arm] = identity["adapter_model.safetensors"]
        if base:
            require(all(sha(adapter / f) == h for f, h in identity.items()), "Adapter mismatch")
        model = CompactPolicy.load(base, adapter, device="cpu") if base else None
        tables[seed] = {} if base else load(output / ("decisions.json" if seed == 17
                                                       else f"decisions_{seed}.json"))
        paths[seed] = {}
        policies[seed] = {key: Intervention(key, model, tables[seed]) for key in ("native", "wide")}
        policies[seed]["static"] = StaticPolicy()
    for split, episodes in tasks.items():
        rows = {seed: [] for seed in ARMS}
        for _, group in groupby(episodes, lambda e: canonical([e["task"], e["support"]])):
            cases = list(group)
            task, _, support = episode_objects(cases[0])
            planner = ExactOracle(task, support)
            for e in cases:
                for seed in ARMS:
                    rows[seed].append(run_case(e, planner, policies[seed], paths[seed]))
        reference = None
        if split != "grid":
            reference = read_jsonl(root / "static/eval" / (split + ".jsonl"))
            for seed, arm in ARMS.items():
                original = read_jsonl(root / arm / "eval" / (split + ".jsonl"))
                require([(x["id"], x["native"]["actions"]) for x in rows[seed]] ==
                        [(x["episode_id"], x["actions"]) for x in original], "Native trace drift")
                require([x["id"] for x in rows[seed]] == [x["episode_id"] for x in reference],
                        "Static reference order")
        report[split] = results(rows, reference)
        print(split, canonical(report[split]), flush=True)
    for seed, choices in tables.items():
        require({digest(p) for p in choices} == {p for seq in paths[seed].values() for p in seq},
                "Missing or unvisited choices")
        report["decisions"][str(seed)] = digest(choices)
        if base:
            write_json(output / ("decisions.json" if seed == 17 else f"decisions_{seed}.json"), choices)
    if base:
        write_json(output / "sensitivity.json", report)
    else:
        require(canonical(report) == canonical(load(output / "sensitivity.json")), "Summary mismatch")
        print("Verified paired three-seed sensitivity. No LM inference repeated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Run fresh offline CPU inference")
    parser.add_argument("--adapter-root", type=Path, help="Full three-seed experiment directory")
    parser.add_argument("--output", type=Path, help="Stored evidence or new directory for fresh inference")
    args = parser.parse_args()
    if args.model_dir and not args.adapter_root:
        parser.error("Fresh inference requires --adapter-root with all three adapters")
    run(args.model_dir, args.adapter_root or RELEASE,
        args.output or (ROOT / "runs/sensitivity" if args.model_dir else RELEASE / "scope"))
