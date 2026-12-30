"""Cross public budget checks, scope projection, and displayed budget with fixed LoRAs."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby, product
from pathlib import Path

from scope_ablation import Intervention, RELEASE, grid
from scope_sensitivity import ARMS
from train_compact import ROOT, PROTOCOL, check_base, sha
from verify_compact import load, require
from toolshift.compact import CompactPolicy
from toolshift.compact_eval import fixtures, record
from toolshift.dataset import episode_objects, generate_episodes, semantic_group, task_for
from toolshift.domains import DOMAINS, candidate_worlds
from toolshift.evaluation import rollout
from toolshift.io import canonical, digest, read_jsonl, write_json
from toolshift.oracle import ExactOracle
from toolshift.policies import StaticPolicy
from toolshift.preflight import BudgetedPolicy
from toolshift.training import assert_group_disjoint

EVIDENCE = ROOT / "experiments/routing"
BUDGETS = (3, 7, 9, 10, 11, 16, 25, 100, 1000)


def full_report(rows):
    """Compare the actual CLI run with a fresh SQL replay, ignoring timers."""
    stable = [{k: v for k, v in row.items() if not k.endswith("_seconds")} for row in rows]
    return {"episodes": len(rows), "groups": len({r["group_id"] for r in rows}),
            "robust": sum(r["robust_success"] for r in rows),
            "feasible": sum(r["oracle_feasible"] for r in rows),
            "queries": sum(r["query_count"] for r in rows),
            "violations": sum(not r["invariant_ok"] for r in rows),
            "unverified_writes": sum(r["uncertified_actions"] for r in rows),
            "trajectory_sha256": digest(stable)}


def verify_full(live=None):
    reference = load(EVIDENCE / "cli.json")
    if live:
        require(full_report(read_jsonl(live)) == reference, "Fresh CLI run diverged")
    table = {**load(RELEASE / "scope/decisions.json"), **load(EVIDENCE / "prompts_17.json")}
    policy = policies(None, table)["capped"]
    cases = [e for e in generate_episodes(60) if e["split"] == "test"]
    rows = []
    for _, block in groupby(cases, lambda e: canonical([e["task"], e["support"]])):
        batch = list(block)
        task, _, worlds = episode_objects(batch[0])
        oracle = ExactOracle(task, worlds)
        for case in batch:
            rows.append(rollout(case, policy, "compact-capped", oracle=oracle))
    require(full_report(rows) == reference, "Full test replay diverged")
    print("Checked original test split:", reference)


def surplus():
    """The same requests and worlds at every budget, including the 3-unit control."""
    cases = []
    for domain, scope in product(DOMAINS, ("current", "all", "both")):
        support = [w.to_dict() for w in candidate_worlds(domain)
                   if scope == "both" or w.default_scope == scope]
        for budget in BUDGETS:
            task = task_for(290000 + ("current", "all", "both").index(scope),
                            domain, query_budget=budget)
            group = semantic_group(task)
            for world in support:
                cases.append({"episode_id": digest([group, budget, world])[:24],
                              "group_id": group, "domain": domain, "suite": scope,
                              "split": "test", "evaluation_category": "surplus",
                              "task": task.to_dict(), "world": world, "support": support})
    return cases


def policies(model, table):
    """Each arm gets its own call log. The cache key is the entire model input."""
    base = Intervention("native", model, table)
    return {
        "native": base, "wide": Intervention("wide", model, table),
        "budget": BudgetedPolicy(base),
        "budget_cap": BudgetedPolicy(base, cap_budget=True),
        "budget_wide": BudgetedPolicy(base, widen_scope=True),
        "capped": BudgetedPolicy(base, widen_scope=True, cap_budget=True),
    }


def compare(split, cases, agents, prior):
    """Replay every arm in a new SQLite sandbox with the original public menu."""
    totals = {key: Counter() for key in agents}
    changed, groups, traces, paired = [], set(), [], Counter()
    for _, block in groupby(cases, lambda e: canonical([e["task"], e["support"]])):
        scenarios = list(block)
        task, _, support = episode_objects(scenarios[0])
        oracle = ExactOracle(task, support)
        for e in scenarios:
            groups.add(e["group_id"])
            row, successes = {}, {}
            for key, policy in agents.items():
                calls = getattr(policy, "policy", policy).visited if key != "rule" else []
                calls.clear()
                r = record(e, policy, oracle)
                row[key] = r["actions"]
                successes[key] = r["robust_success"]
                totals[key].update(
                    robust=int(r["robust_success"]), actual=int(r["success"]),
                    queries=r["query_count"], cost=r["query_cost"], decisions=len(calls),
                    violation=int(not r["invariant_ok"]), unverified=int(r["uncertified_actions"] > 0),
                    horizon=int(r["termination"] == "horizon"), feasible=int(r["oracle_feasible"]),
                    unseen_path=int(bool(calls) and not prior.intersection(calls)),
                )
                traces.append([r["replay_digest"], digest(calls)])
            for name, control in (("budget", "native"), ("budget_wide", "wide")):
                expected = row[control] if r["oracle_feasible"] else "F"
                require(row[name] == expected, "Preflight disagrees with the private verifier")
            for old, new in (("native", "wide"), ("budget", "budget_cap"),
                             ("budget_wide", "capped"), ("native", "capped")):
                paired[f"{old}_to_{new}_gain"] += int(not successes[old] and successes[new])
                paired[f"{old}_to_{new}_loss"] += int(successes[old] and not successes[new])
            if row["budget_wide"] != row["wide"] or successes["capped"] != successes["budget_wide"]:
                changed.append({"id": e["episode_id"], "world": e["world"]["world_id"],
                                "query_budget": task.query_budget, **row})
    print(split, " ".join(f"{k}={v['robust']}/{v['queries']}" for k, v in totals.items()),
          flush=True)
    return {"episodes": len(cases), "groups": len(groups), "totals": totals,
            "paired": paired, "example": changed[:1], "traces_sha256": digest(traces)}


def run(model_dir, adapters, output):
    if model_dir:
        check_base(model_dir)
        output.mkdir(parents=True, exist_ok=False)
    cases = fixtures(ROOT, PROTOCOL["stress_digest"])
    cases["grid"] = grid()
    probe = surplus()
    assert_group_disjoint(generate_episodes(60), cases["stress"], cases["grid"], probe)
    for b in BUDGETS:
        cases[f"budget_{b}"] = [e for e in probe if e["task"]["query_budget"] == b]
    previous = load(RELEASE / "scope/sensitivity.json")
    summary = {"inputs_sha256": digest(cases), "seeds": {}}
    for seed, name in ARMS.items():
        prior = load(RELEASE / "scope" /
                     ("decisions.json" if seed == 17 else f"decisions_{seed}.json"))
        require(digest(prior) == previous["decisions"][str(seed)], "Stored choices changed")
        added = output / f"prompts_{seed}.json"
        if model_dir:
            path = adapters / name / "adapter"
            identity = load(RELEASE / name / "training.json")["adapter_sha256"]
            require(all(sha(path / f) == h for f, h in identity.items()), "Adapter mismatch")
            model = CompactPolicy.load(model_dir, path, device="cpu")
            table = {}
        else:
            model = None
            delta = load(added)
            require(not prior.keys() & delta.keys(), "Supplement contains old inputs")
            table = {**prior, **delta}
        agents = policies(model, table)
        agents["rule"] = StaticPolicy()
        results = {split: compare(split, rows, agents, set(prior)) for split, rows in cases.items()}
        require(prior.items() <= table.items(), "Earlier model choices not reproduced")
        if model:
            require(model.calls == len(table), "Cache miss count changed")
            write_json(added, {p: a for p, a in table.items() if p not in prior})
        summary["seeds"][str(seed)] = {
            "adapter_sha256": previous["adapters"][name],
            "decisions_sha256": digest(table), "prompts": len(table),
            "prior_prompts": len(prior), "results": results,
        }

    target = output / "budget.json"
    if model_dir:
        write_json(target, summary)
    else:
        require(canonical(summary) == canonical(load(target)), "Replay diverged")
        print("Budget and scope cross-check passed. No model inference repeated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Fresh inference with a local base model")
    parser.add_argument("--adapter-root", type=Path, help="All three compact adapters")
    parser.add_argument("--output", type=Path, help="New folder for inference or saved replay folder")
    parser.add_argument("--full", action="store_true", help="Check the original test split only")
    parser.add_argument("--cli-run", type=Path, help="Also compare a CLI episodes.jsonl from seed 17")
    args = parser.parse_args()
    if args.full or args.cli_run:
        if args.model_dir or args.adapter_root or args.output:
            parser.error("The full test replay uses bundled decisions")
        verify_full(args.cli_run)
        raise SystemExit
    if args.model_dir and not (args.adapter_root and args.output):
        parser.error("Fresh inference requires --adapter-root and --output")
    run(args.model_dir, args.adapter_root, args.output or EVIDENCE)
