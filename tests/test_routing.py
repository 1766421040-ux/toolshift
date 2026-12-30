"""Offline tests for query admissibility, projection and priced routing."""
from copy import deepcopy
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_budget import BUDGETS, RELEASE, full_report, policies, surplus
from export_routing import render
from route_benchmark import EVIDENCE, aggregate, calendar
from toolshift.compact import encode
from toolshift.dataset import episode_objects
from toolshift.diagnostic_benchmark import (
    DiagnosticProblem, DiagnosticQuery, compile_tree, random_problem, run_episode, worked_example,
)
from toolshift.domains import candidate_worlds, make_task
from toolshift.evaluation import rollout
from toolshift.io import canonical, digest, read_jsonl
from toolshift.policies import StaticPolicy
from toolshift.preflight import BudgetedPolicy, initial_query_cost
from toolshift.protocol import STOP, observation
from toolshift.routing import PairCover, fit_weight, route
from toolshift.sandbox import Sandbox
from toolshift.schema import WorldSpec


def public(suite, budget, support=None):
    worlds = support or candidate_worlds("travel", suite)
    task = make_task("travel", query_budget=budget)
    with Sandbox(task, worlds[0]) as sandbox:
        return observation(sandbox.public_context(), [], worlds, budget)


class Probe:
    def __init__(self):
        self.inputs = []

    def choose(self, observed):
        self.inputs.append(observed)
        # Deliberately propose an uncertified write. The wrapper must not
        # secretly do a static-policy lookup or fetch evidence.
        return encode(observed).menu["G"]


class PreflightTests(unittest.TestCase):
    def test_unreachable_stops_before_inference(self):
        probe = Probe()
        wrapper = BudgetedPolicy(probe)
        for observed in [public("mixed", 1), public("unidentifiable", 10)]:
            self.assertEqual(wrapper.choose(observed), STOP)
        self.assertFalse(probe.inputs)
        self.assertEqual(initial_query_cost(public("default_scope", 0)), 0)
        self.assertEqual(initial_query_cost(public("units", 0)), 1)
        self.assertEqual(initial_query_cost(public("mixed", 0)), 2)
        self.assertIsNone(initial_query_cost(public("unidentifiable", 10)))
        self.assertEqual(wrapper.choose(public("mixed", 2))["type"], "act")
        self.assertEqual(len(probe.inputs), 1)

    def test_projection_changes_neither_menu_nor_live_budget(self):
        probe = Probe()
        wrapper = BudgetedPolicy(probe, widen_scope=True, cap_budget=True)
        for budget in (1, 2, 3, 4, 100, 1000):
            obs = public("units", budget)
            original = deepcopy(obs)
            call = wrapper.choose(obs)
            self.assertEqual(obs, original)
            view = probe.inputs[-1]
            self.assertEqual(view["remaining_budget"], min(3, budget))
            self.assertEqual(view["candidates"], original["candidates"])
            self.assertEqual(view["context"]["uncertainty_contract"]["allowed"]["default_scope"],
                             ["all", "current"])
            self.assertEqual(call, encode(obs).menu["G"])

    def test_coupling_can_break_the_lower_bound(self):
        support = [WorldSpec("a", "travel", 1, "append"),
                   WorldSpec("b", "travel", 60, "replace")]
        obs = public("mixed", 1, support)
        self.assertFalse(obs["context"]["uncertainty_contract"]["cartesian"])
        with self.assertRaises(ValueError):
            BudgetedPolicy(Probe()).choose(obs)
        obs = public("mixed", 1)
        obs["context"]["world_id"] = "a"
        with self.assertRaises(ValueError):
            initial_query_cost(obs)
        obs = public("mixed", 1)
        obs["history"].append({"kind": "query"})
        with self.assertRaises(ValueError):
            initial_query_cost(obs)

    def test_counterfactual_budgets_share_world_and_task(self):
        cases = surplus()
        self.assertEqual(len({e["group_id"] for e in cases}), 9)
        self.assertEqual(len({e["episode_id"] for e in cases}), 48 * len(BUDGETS))
        pairs = {}
        for e in cases:
            task, world, worlds = episode_objects(e)
            key = e["group_id"], world.world_id
            with Sandbox(task, world) as sandbox:
                view = observation(sandbox.public_context(), [], worlds, task.query_budget)
            self.assertEqual(initial_query_cost(view), 2)
            view["remaining_budget"] = view["context"]["query_budget"] = 3
            self.assertEqual(pairs.setdefault(key, canonical(view)), canonical(view))
        self.assertEqual(len(pairs), 48)


class RoutingTests(unittest.TestCase):
    def test_each_public_bound_brackets_the_exact_value(self):
        for i in range(15):
            problem = random_problem(902, i)
            cover = PairCover(problem.public_model())
            for n in range(1, len(cover.rows) + 1):
                for rows in combinations(cover.rows, n):
                    worlds = tuple(problem.worlds[r] for r in rows)
                    queries = tuple(DiagnosticQuery(q.name, q.cost, tuple(q.answers[r] for r in rows))
                                    for q in problem.queries)
                    sub = DiagnosticProblem("sub", problem.task, worlds, queries)
                    exact = compile_tree(sub.public_model(), "exact_action")["worst_cost"]
                    self.assertLessEqual(cover.bounds(rows).lower, exact)
                    self.assertGreaterEqual(cover.bounds(rows).upper, exact)

    def test_decimal_costs_and_no_lucky_branch(self):
        problem = worked_example((0.1, 0.2, 0.2), refresh_cost=0.4)
        compiled = route(problem.public_model(), Fraction(1, 2), prove=True)
        self.assertEqual(compiled["tree"]["worst_cost_fraction"], [3, 10])
        for i in range(4):
            self.assertTrue(run_episode(problem, compiled, i, 0.3)["robust_success"])
            short = run_episode(problem, compiled, i, 0.29)
            self.assertEqual((short["action_count"], short["query_count"]), (0, 0))

    def test_no_probe_and_equivalent_plans(self):
        a = WorldSpec("a", "travel")
        for other, expected in [(WorldSpec("b", "travel", default_scope="all"), True),
                                (WorldSpec("b", "travel", 60), False)]:
            problem = DiagnosticProblem("tiny", make_task("travel"), (a, other), ())
            tree = route(problem.public_model(), Fraction())
            self.assertEqual(run_episode(problem, tree, 0)["robust_success"], expected)
            with self.assertRaises(ValueError):
                fit_weight([problem.public_model()])

    def test_exact_search_never_trusts_a_bad_ordering(self):
        for size in (12, 16, 20, 24):
            p = calendar(size, 0)
            original = p.public_model()
            checksum = digest(original)
            exact = compile_tree(original, "exact_action")["worst_cost"]
            for weight in (Fraction(), Fraction(1, 2), Fraction(1)):
                tree = route(original, weight, prove=True)
                self.assertEqual(tree["worst_cost"], exact)
                self.assertGreater(tree["pruned"], 0)
                self.assertTrue(run_episode(p, tree, size - 1)["robust_success"])
            self.assertEqual(digest(original), checksum)

    def test_paired_refresh_has_no_other_changes(self):
        a, b = calendar(16, 9).public_model(), calendar(16, 9, 10).public_model()
        b["queries"][-1]["cost"] -= 10
        self.assertEqual(a, b)

    def test_no_inference_from_private_row(self):
        p = worked_example()
        a = route(p.public_model(), Fraction(1, 2), prove=True)
        self.assertEqual(a["tree"]["query"], "inspect_route")
        trajectories = [run_episode(p, a, row)["query_history"] for row in range(4)]
        self.assertEqual([t[0]["name"] for t in trajectories], ["inspect_route"] * 4)
        self.assertEqual([t[1]["name"] for t in trajectories],
                         ["inspect_units"] * 2 + ["inspect_update_mode"] * 2)


class EvidenceTests(unittest.TestCase):
    def test_saved_choices_and_regression_on_a_larger_budget(self):
        results = json.loads((EVIDENCE / "budget.json").read_text())
        example = next(e for e in surplus() if e["episode_id"] == "2a55ca18d40bc16ecdfb5a0d")
        for seed, run in results["seeds"].items():
            name = "decisions.json" if seed == "17" else f"decisions_{seed}.json"
            base = json.loads((RELEASE / "scope" / name).read_text())
            new = json.loads((EVIDENCE / f"prompts_{seed}.json").read_text())
            self.assertFalse(base.keys() & new.keys())
            self.assertEqual(digest({**base, **new}), run["decisions_sha256"])
            if seed == "29":
                agents = policies(None, {**base, **new})
                observed = {k: rollout(example, agents[k]) for k in ("native", "wide", "capped")}
                self.assertTrue(observed["native"]["robust_success"])
                self.assertEqual(observed["wide"]["termination"], "abstained")
                self.assertTrue(observed["capped"]["robust_success"])

    def test_trace_hash_covers_the_actual_call_not_the_clock(self):
        row = rollout(surplus()[0], StaticPolicy())
        self.assertTrue(row["robust_success"])
        original = full_report([row])
        row["wall_seconds"] += 5
        self.assertEqual(full_report([row]), original)
        row["trace"][2]["decision"]["arguments"]["value"] += 1
        self.assertNotEqual(full_report([row]), original)

    def test_case_totals_and_price_pairing(self):
        stats = json.loads((EVIDENCE / "summary.json").read_text())
        rows = read_jsonl(EVIDENCE / "graphs.jsonl")
        self.assertEqual(stats["cases_sha256"], digest(rows))
        panels = [[r for r in rows if r["surcharge"] == amount] for amount in (0, 10)]
        self.assertEqual(len({r["id"] for r in panels[0]}), 144)
        self.assertEqual([r["id"] for r in panels[0]], [r["id"] for r in panels[1]])
        for amount, panel in zip((0, 10), panels):
            self.assertEqual(stats[f"refresh_plus_{amount}"], aggregate(panel))
            self.assertTrue(all(r["worst"]["proved"] == r["worst"]["exact_action"] for r in panel))

    def test_web_data_rebuilt_from_sql(self):
        html = (EVIDENCE / "demo.html").read_text(encoding="utf-8")
        self.assertEqual(render(html), html)


if __name__ == "__main__":
    unittest.main()
