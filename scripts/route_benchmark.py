"""Train on small graphs. Exhaustively run every world of the larger held-out graphs."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolshift.diagnostic_benchmark import (
    DiagnosticProblem, DiagnosticQuery, compile_tree, random_problem, run_episode,
)
from toolshift.domains import make_task
from toolshift.io import digest, read_jsonl, write_json, write_jsonl
from toolshift.routing import fit_weight, route
from toolshift.schema import WorldSpec

SEEDS = (17, 29, 43)
SIZES = (12, 16, 20, 24)
TEST_SEED = 20261229
EVIDENCE = ROOT / "experiments/routing"


def calendar(size: int, index: int, surcharge=0) -> DiagnosticProblem:
    """Each pair shares the task and all partitions. Only a full refresh changes price."""
    rng = random.Random(f"{TEST_SEED}/{size}/{index}")
    semantics = list(product((1, 5, 10, 15, 30, 60), ("append", "replace"), ("current", "all")))
    worlds = tuple(WorldSpec(str(i), "calendar", *values)
                   for i, values in enumerate(rng.sample(semantics, size)))
    queries = []
    for field in ("unit_factor", "update_mode", "default_scope"):
        queries.append(DiagnosticQuery("field_" + field, rng.randint(1, 6),
                                       tuple(str(getattr(w, field)) for w in worlds)))
    for i in range(rng.randint(2, 5)):
        labels = [str(k) for k in range(rng.randint(2, 4))]
        answers = labels + [rng.choice(labels) for _ in range(size - len(labels))]
        rng.shuffle(answers)
        queries.append(DiagnosticQuery("probe_" + str(i), rng.randint(1, 6), tuple(answers)))
    queries.append(DiagnosticQuery("full_refresh", rng.randint(1, 10) + surcharge,
                                   tuple(f"v{i}" for i in range(size)), True))
    task = make_task("calendar", 300000 + 100 * size + index)
    return DiagnosticProblem(f"calendar-{size}-{index:02d}", task, worlds, tuple(queries))


def train():
    weights, log = {}, {}
    for seed in SEEDS:
        models = [random_problem(seed, i).public_model() for i in range(576) if i % 3 != 2]
        if any(m["task"]["domain"] == "calendar" or len(m["support"]) > 8 for m in models):
            raise ValueError("Training split changed")
        weight, used = fit_weight(models)
        weights[f"fit{seed}"] = weight
        log[str(seed)] = {"graphs": len(models), "nonzero_gap": used, "weight": str(weight),
                          "train_sha256": digest(models)}
    return weights, log


def planners(model, weights):
    for name in ("exact_action", "full_refresh", "greedy_action"):
        yield name, compile_tree(model, name)
    yield "fields", route(model, Fraction(), fields_only=True)
    for name, w in {"lower": Fraction(), "upper": Fraction(1), "half": Fraction(1, 2),
                    **weights}.items():
        yield name, route(model, w)
    yield "proved_upper", route(model, Fraction(1), prove=True)
    yield "proved", route(model, weights["fit17"], prove=True)


def evaluate(problem, weights, timers):
    model = problem.public_model()
    prices, states, rows = {}, {}, {}
    iterator = planners(model, weights)
    while True:
        start = perf_counter()
        try:
            name, compiled = next(iterator)
        except StopIteration:
            break
        timers[name] += perf_counter() - start
        runs = [run_episode(problem, compiled, i) for i in range(len(problem.worlds))]
        if not all(r["robust_success"] and r["invariant_ok"] and r["action_count"] == 2
                   for r in runs):
            raise ValueError(f"{problem.case_id} {name}: SQL verification failed")
        worst = max(r["query_cost"] for r in runs)
        if worst != compiled["worst_cost"] or worst < prices.get("exact_action", 0):
            raise ValueError("Executed costs do not match the certificate")
        prices[name] = int(worst)
        states[name] = compiled["states_examined"]
        first = compiled["tree"]["query"]
        spent = int(sum(r["query_cost"] for r in runs))
        rows[name] = [first, spent, sum(r["query_count"] for r in runs)]
        if name == "proved":
            states["proof_bounds"] = compiled["bounds_evaluated"]
            states["proof_pruned"] = compiled["pruned"]
    if not prices["proved"] == prices["proved_upper"] == prices["exact_action"]:
        raise ValueError("Independent search disagrees with the full DP")
    return {"id": problem.case_id, "worlds": len(problem.worlds), "public_sha256": digest(model),
            "worst": prices, "states": states, "used": rows}


def aggregate(rows):
    methods = {}
    for name in rows[0]["worst"]:
        prices = [r["worst"][name] for r in rows]
        gap = [p - r["worst"]["exact_action"] for p, r in zip(prices, rows)]
        methods[name] = {
            "optimal": gap.count(0), "max_regret": max(gap), "sum_worst": sum(prices),
            "cost_all_worlds": sum(r["used"][name][1] for r in rows),
            "queries_all_worlds": sum(r["used"][name][2] for r in rows),
            "admissible_at_3_4_5_6": [sum(p <= b for p in prices) for b in range(3, 7)],
            "states": sum(r["states"][name] for r in rows),
            "cheaper_equal_dearer_than_fit17": [
                sum((p > r["worst"]["fit17"]) - (p < r["worst"]["fit17"]) == sign
                    for p, r in zip(prices, rows)) for sign in (-1, 0, 1)],
        }
    return {"graphs": len(rows), "worlds": sum(r["worlds"] for r in rows),
            "methods": methods,
            "proof_bounds": sum(r["states"]["proof_bounds"] for r in rows),
            "proof_pruned": sum(r["states"]["proof_pruned"] for r in rows)}


def run(output=None):
    weights, log = train()
    summary = {"seed": TEST_SEED, "fit": log}
    timers, data = Counter(), []
    for extra in (0, 10):
        start = len(data)
        for size, i in product(SIZES, range(36)):
            problem = calendar(size, i, extra)
            data.append({"surcharge": extra, **evaluate(problem, weights, timers)})
        section = summary[f"refresh_plus_{extra}"] = aggregate(data[start:])
        print("Refresh surcharge", extra, "graphs", section["graphs"], "worlds", section["worlds"])
        print("policy          optimum  sum-worst  budget 3/4/5/6  states")
        for name, row in section["methods"].items():
            print(f"{name:14} {row['optimal']:4} {row['sum_worst']:8}",
                  row["admissible_at_3_4_5_6"], row["states"], flush=True)
    summary["cases_sha256"] = digest(data)
    if output:
        output.mkdir(parents=True, exist_ok=False)
        write_jsonl(output / "graphs.jsonl", data)
        write_json(output / "summary.json", summary)
    else:
        stored = json.loads((EVIDENCE / "summary.json").read_text(encoding="utf-8"))
        if summary != stored or data != read_jsonl(EVIDENCE / "graphs.jsonl"):
            raise ValueError("Stored results do not match fresh training and SQL execution")
        print("Weights, queries, costs and summaries match the checked-in run.")
    print("Local compile seconds (excluded from comparisons)",
          {k: round(v, 3) for k, v in timers.items()})


def inspect(size, index, surcharge, row, budget):
    weights, _ = train()
    problem = calendar(size, index, surcharge)
    print("Public hypotheses:", size, "hidden row (evaluation only):", row, "budget:", budget)
    for name, tree in planners(problem.public_model(), weights):
        trial = run_episode(problem, tree, row, budget)
        trace = " -> ".join(q["name"] + "=" + q["observation"]["answer"]
                            for q in trial["query_history"])
        print(f"{name:14} worst={tree['worst_cost']:4}  actual={trial['query_cost']:4} ",
              trace, "two writes verified" if trial["robust_success"] else trial["pause_reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="New directory for a fresh result")
    mode.add_argument("--case", nargs=2, type=int, metavar=("SIZE", "INDEX"))
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--surcharge", type=int, choices=[0, 10], default=0)
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    if args.case:
        n, i = args.case
        if n not in SIZES or not 0 <= i < 36 or not 0 <= args.row < n:
            parser.error("Use 12/16/20/24 hypotheses, case 0..35 and a valid row")
        if args.budget is not None and args.budget < 0:
            parser.error("Budget must be nonnegative")
        inspect(n, i, args.surcharge, args.row, args.budget)
    else:
        if args.row or args.budget is not None or args.surcharge:
            parser.error("Specify --case before per-case controls")
        run(args.output)
