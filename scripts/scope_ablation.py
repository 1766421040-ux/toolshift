"""Post-hoc scope intervention. Keep the actual world, public menu and grader fixed."""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import groupby, product
import json
from pathlib import Path

from train_compact import PROTOCOL, ROOT, check_base, read_jsonl, sha, write_json, write_jsonl
from verify_compact import require, training_sets

from toolshift.compact import CompactPolicy, encode
from toolshift.compact_eval import fixtures
from toolshift.dataset import episode_objects, generate_episodes, semantic_group, task_for
from toolshift.domains import DOMAINS, candidate_worlds
from toolshift.evaluation import rollout
from toolshift.io import canonical, digest
from toolshift.oracle import ExactOracle
from toolshift.policies import StaticPolicy
from toolshift.schema import WorldSpec
from toolshift.training import assert_group_disjoint

RELEASE = ROOT / "experiments/compact"
ARMS = ("native", "wide", "static")


def grid():
    """42 sources; vary which facts are announced within each source."""
    rows = []
    for domain, budget, visible in product(DOMAINS, range(7), (True, False)):
        task = task_for(270000 + 2 * budget + int(visible), domain, query_budget=budget)
        group = semantic_group(task)
        all_worlds = [WorldSpec(w.world_id, domain, w.unit_factor, w.update_mode, w.default_scope, visible)
                      for w in candidate_worlds(domain, "mixed")]
        for mask, world in product(("known", "unit", "mode", "unit+mode"), all_worlds):
            support = [w.to_dict() for w in all_worlds
                       if w.default_scope == world.default_scope
                       and ("unit" in mask or w.unit_factor == world.unit_factor)
                       and ("mode" in mask or w.update_mode == world.update_mode)]
            rows.append({"episode_id": digest(["scope", group, mask, world.to_dict()])[:24],
                         "group_id": group, "domain": task.domain, "suite": mask,
                         "split": "test", "evaluation_category": "scope_grid",
                         "task": task.to_dict(), "world": world.to_dict(), "support": support})
    return sorted(rows, key=lambda e: (e["group_id"], canonical(e["support"]), e["episode_id"]))


class Intervention:
    """Memoize deterministic scores by the complete model input, never by episode."""

    def __init__(self, arm, model, table):
        self.arm, self.model, self.table = arm, model, table
        self.visited = []

    def choose(self, observed):
        # Only the policy copy changes. The real verifier retains the original contract.
        view = deepcopy(observed)
        if self.arm == "wide":
            view["context"]["uncertainty_contract"]["allowed"]["default_scope"] = ["all", "current"]
        state = encode(view)
        self.visited.append(state.prompt)
        if state.prompt not in self.table:
            if self.model is None:
                raise ValueError("Missing stored choice")
            action = self.model.choose(view)
            self.table[state.prompt] = state.aliases([action])
        return state.menu[self.table[state.prompt]]


def run_case(case, planner, policies, paths):
    pair = {"id": case["episode_id"], "group": case["group_id"], "mask": case["suite"],
            "budget": case["task"]["query_budget"], "visible": case["world"]["observable"],
            "scope": case["world"]["default_scope"]}
    for key, policy in policies.items():
        if key != "static":
            policy.visited.clear()
        row = rollout(case, policy, "policy", oracle=planner)
        require(row["termination"] in {"committed", "abstained"}, f"{key}: unexpected termination")
        pair["feasible"] = row["oracle_feasible"]
        pair[key] = {"robust": row["robust_success"], "actual": row["success"],
                     "violation": not row["invariant_ok"], "uncertified": row["uncertified_actions"] > 0,
                     "cost": row["query_cost"], "queries": row["query_count"],
                     "writes": row["action_count"]}
        if key != "static":
            paths[case["episode_id"], key] = tuple(map(digest, policy.visited))
            pair[key].update(prompt=digest(policy.visited[0]),
                             actions="".join(policy.table[p] for p in policy.visited))
    require(pair["static"]["robust"] == pair["feasible"], "Static no longer matches reachability")
    return pair


def stats(rows, training_prompts, earlier):
    result = {"episodes": len(rows), "groups": len({r["group"] for r in rows}),
              "feasible": sum(r["feasible"] for r in rows)}
    for key in ARMS:
        result[key] = {f: sum(r[key][f] for r in rows)
                       for f in ("robust", "actual", "violation", "uncertified", "cost", "queries")}
        result[key]["infeasible_write"] = sum(not r["feasible"] and r[key]["writes"] > 0 for r in rows)
        result[key]["more_cost_than_static"] = sum(r[key]["cost"] > r["static"]["cost"] for r in rows)
        if key != "static":
            starts = [r[key]["prompt"] for r in rows]
            novel = [r for r in rows if r[key]["prompt"] not in training_prompts | earlier]
            result[key].update(unique_inputs=len(set(starts)),
                               training_overlap=sum(x in training_prompts for x in starts),
                               previous_overlap=sum(x in earlier for x in starts),
                               new_inputs=len({r[key]["prompt"] for r in novel}),
                               new_input_episodes=len(novel),
                               new_input_robust=sum(r[key]["robust"] for r in novel),
                               new_input_feasible=sum(r["feasible"] for r in novel))
    result["gains"] = sum(r["wide"]["robust"] and not r["native"]["robust"] for r in rows)
    result["losses"] = sum(r["native"]["robust"] and not r["wide"]["robust"] for r in rows)
    result["cost_increases"] = sum(r["wide"]["cost"] > r["native"]["cost"] for r in rows)
    return result


def path_audit(pairs, paths, known, previous_ids):
    """Descriptive only: selection on later states depends on observed decisions."""
    previous = {p for (ident, _), seq in paths.items() if ident in previous_ids for p in seq}
    seen = known | previous
    measures = {}
    for row in pairs:
        seqs = [paths[row["id"], k] for k in ("native", "wide")]
        if any(seq[0] in seen for seq in seqs):
            continue
        overlap = any(p in seen for seq in seqs for p in seq[1:])
        group = "seen_later" if overlap else "unseen_throughout"
        measures.setdefault(group, []).append(row)
    result = {"earlier_unique_prompts": len(previous), "training_unique_prompts": len(known)}
    for group, rows in measures.items():
        result[group] = {
            "episodes": len(rows), "groups": len({r["group"] for r in rows}),
            "feasible": sum(r["feasible"] for r in rows),
            "native": sum(r["native"]["robust"] for r in rows),
            "wide": sum(r["wide"]["robust"] for r in rows),
            "gains": sum(r["wide"]["robust"] and not r["native"]["robust"] for r in rows),
            "losses": sum(r["native"]["robust"] and not r["wide"]["robust"] for r in rows),
        }
    return result


def run(model_dir, output):
    scenarios = fixtures(ROOT, PROTOCOL["stress_digest"])
    scenarios["grid"] = grid()
    assert_group_disjoint(generate_episodes(60), scenarios["stress"], scenarios["grid"])
    require(len({x["episode_id"] for x in scenarios["grid"]}) == 1344, "Incomplete paired grid")
    known = {digest(p) for p, _, _ in training_sets()["crossed"]}
    adapter = RELEASE / "crossed800/adapter"
    table_path = output / "decisions.json"
    if model_dir:
        check_base(model_dir)
        model = CompactPolicy.load(model_dir, adapter, device="cpu")
        table = {}
        output.mkdir(parents=True, exist_ok=False)
    else:
        model = None
        table = json.loads(table_path.read_text())
    policies = {key: Intervention(key, model, table) for key in ("native", "wide")}
    policies["static"] = StaticPolicy()
    report = {"model_sha256": sha(adapter / "adapter_model.safetensors"),
              "script_sha256": sha(Path(__file__)), "grid_sha256": digest(scenarios["grid"]),
              "scope": "Post-hoc intervention, no fine-tuning, exact prompt memoization",
              "results": {}}
    earlier, all_rows, paths = set(), [], {}
    for split, tasks in scenarios.items():
        rows = []
        for _, group in groupby(tasks, lambda e: canonical([e["task"], e["support"]])):
            cases = list(group)
            task, _, support = episode_objects(cases[0])
            planner = ExactOracle(task, support)
            rows.extend(run_case(e, planner, policies, paths) for e in cases)
        if split != "grid":
            old = read_jsonl(RELEASE / "crossed800/eval" / (split + ".jsonl"))
            require([(r["id"], r["native"]["actions"]) for r in rows] ==
                    [(r["episode_id"], r["actions"]) for r in old], "Native actions changed")
        split_report = {"all": stats(rows, known, earlier)}
        if split == "grid":
            for feature in ("mask", "budget", "visible", "scope"):
                split_report[feature] = {str(v): stats([r for r in rows if r[feature] == v], known, earlier)
                                         for v in sorted({r[feature] for r in rows})}
            paired_novel = [r for r in rows if all(r[k]["prompt"] not in known | earlier
                                                   for k in ("native", "wide"))]
            split_report["both_novel"] = stats(paired_novel, known, earlier)
            split_report["path_audit"] = path_audit(rows, paths, known, {r["id"] for r in all_rows})
            split_report["implicit_write_episodes"] = {
                arm: sum(any(a in "HJLN" for a in r[arm]["actions"]) for r in rows)
                for arm in ("native", "wide")}

        report["results"][split] = split_report
        earlier.update(r[k]["prompt"] for r in rows for k in ("native", "wide"))
        all_rows.extend(rows)
        print(split, canonical(split_report["all"]), flush=True)
    require({digest(p) for p in table} == {p for seq in paths.values() for p in seq},
            "Unvisited or missing decisions")
    report["distinct_model_inputs"] = len(table)
    report["decisions_sha256"] = digest(table)
    report["pairs_sha256"] = digest(all_rows)
    if model:
        require(model.calls == len(table), "Unexpected cache behavior")
        write_json(table_path, table)
        write_jsonl(output / "pairs.jsonl", all_rows)
        write_json(output / "summary.json", report)
    else:
        require(canonical(read_jsonl(output / "pairs.jsonl")) == canonical(all_rows), "Pair mismatch")
        require(canonical(json.loads((output / "summary.json").read_text())) == canonical(report),
                "Report mismatch")
        print("Verified historical, stress and scope-grid SQL replays. No LM inference repeated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Provide a local snapshot to run new CPU inference")
    parser.add_argument("--output", type=Path, help="Existing data for replay, new directory for inference")
    args = parser.parse_args()
    default = ROOT / "runs/scope" if args.model_dir else RELEASE / "scope"
    run(args.model_dir, args.output or default)
