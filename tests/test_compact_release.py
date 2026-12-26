"""Fast release checks for CI. scripts/verify_compact.py replays every case."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_compact import replay_sql
from train_compact import CONFIG, PROTOCOL, sha
from toolshift.compact_eval import fixtures, totals, verify_tapes
from toolshift.io import canonical, digest, read_jsonl


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT / "experiments/compact"
        cls.grids = fixtures(ROOT, PROTOCOL["stress_digest"])

    def test_recorded_complete_grids_and_sample_replay(self):
        for split, grid in self.grids.items():
            first = {}
            for i, episode in enumerate(grid):
                first.setdefault(episode["suite"], i)
            tapes = {}
            for name in (*PROTOCOL["arms"], *PROTOCOL["controls"]):
                folder = self.root / name / "eval"
                report = json.loads((folder / "summary.json").read_text())
                path = folder / f"{split}.jsonl"
                self.assertEqual(report["protocol_sha256"], sha(CONFIG))
                self.assertEqual(report["files"][split], sha(path))
                rows = read_jsonl(path)
                self.assertEqual([e["episode_id"] for e in grid], [r["episode_id"] for r in rows])
                self.assertEqual(canonical(report["results"][split]["overall"]), canonical(totals(rows)))
                tapes[name] = [rows[i] for i in first.values()]
            verify_tapes([grid[i] for i in first.values()], tapes)

    def test_main_adapter_identity_including_blind_control(self):
        main = self.root / "crossed800"
        training = json.loads((main / "training.json").read_text())
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            self.assertEqual(sha(main / "adapter" / name), training["adapter_sha256"][name])
        for arm in ("crossed800", "crossed800_blind"):
            report = json.loads((self.root / arm / "eval/summary.json").read_text())
            self.assertEqual(report["adapter_sha256"], training["adapter_sha256"]["adapter_model.safetensors"])

    def test_viewer_gets_real_sql_rows_for_previous_and_current_actions(self):
        cases = self.grids["historical"]
        old = read_jsonl(ROOT / "experiments/lora_main/adapter/episodes.jsonl")
        current = read_jsonl(self.root / "crossed800/eval/historical.jsonl")
        for episode, previous, candidate in zip(cases, old, current):
            for row in (previous, candidate):
                result = replay_sql(episode, row)
                self.assertEqual(result["actual"], row["success"])
                self.assertEqual(not result["violations"], row["invariant_ok"])
                self.assertEqual(result["protected"]["id"], episode["task"]["protected_id"])
                if row["success"]:
                    self.assertEqual(result["value"], episode["task"]["target_value"])
                    self.assertCountEqual(result["items"], episode["task"]["required_items"])


class ScopeTests(unittest.TestCase):
    def test_paired_grid_counts_and_coverage(self):
        from scope_ablation import grid
        from toolshift.dataset import generate_episodes
        from toolshift.training import assert_group_disjoint

        rows = grid()
        self.assertEqual(len({r["episode_id"] for r in rows}), 1344)
        self.assertEqual(len({r["group_id"] for r in rows}), 42)
        assert_group_disjoint(rows, generate_episodes(60), fixtures(ROOT, PROTOCOL["stress_digest"])["stress"])
        for r in rows:
            self.assertEqual({x["default_scope"] for x in r["support"]}, {r["world"]["default_scope"]})
            self.assertIn(r["world"], r["support"])

    def test_paired_evidence_identity_and_cost_regressions(self):
        from scope_ablation import RELEASE, grid
        from scope_sensitivity import ARMS

        directory = RELEASE / "scope"
        summary = json.loads((directory / "summary.json").read_text())
        sensitivity = json.loads((directory / "sensitivity.json").read_text())
        self.assertEqual(summary["script_sha256"], sha(ROOT / "scripts/scope_ablation.py"))
        self.assertEqual(sensitivity["script_sha256"], sha(ROOT / "scripts/scope_sensitivity.py"))
        for seed, arm in ARMS.items():
            training = json.loads((RELEASE / arm / "training.json").read_text())
            self.assertEqual(sensitivity["adapters"][arm],
                             training["adapter_sha256"]["adapter_model.safetensors"])
            saved = directory / ("decisions.json" if seed == 17 else f"decisions_{seed}.json")
            self.assertEqual(digest(json.loads(saved.read_text())), sensitivity["decisions"][str(seed)])
        self.assertEqual(summary["decisions_sha256"], sensitivity["decisions"]["17"])
        pairs = read_jsonl(directory / "pairs.jsonl")
        self.assertEqual(digest(pairs), summary["pairs_sha256"])
        combined = [e for split in fixtures(ROOT, PROTOCOL["stress_digest"]).values() for e in split]
        self.assertEqual([r["id"] for r in pairs], [e["episode_id"] for e in combined + grid()])
        extra = [r for r in pairs[len(combined):] if r["wide"]["cost"] > r["static"]["cost"]]
        self.assertEqual(len(extra), 24)
        self.assertEqual({(r["feasible"], r["visible"], r["budget"], r["mask"],
                           r["wide"]["actions"]) for r in extra}, {(False, True, 1, "unit+mode", "AF")})

    def test_path_audit_removes_seen_starts_and_checks_both_successors(self):
        from scope_ablation import path_audit

        paths = {("earlier", "wide"): ["initial", "old"]}
        rows = []
        for key, first, second in (("old_start", "old", "new"), ("overlap", "new", "old"),
                                   ("train", "new", "t"), ("novel", "new", "newer")):
            rows.append({"id": key, "group": key, "feasible": True, "native": {"robust": False},
                         "wide": {"robust": True}})
            paths[key, "native"] = [first]
            paths[key, "wide"] = ["other", second]
        audit = path_audit(rows, paths, {"t"}, {"earlier"})
        self.assertEqual(audit["seen_later"]["gains"], 2)
        self.assertEqual(audit["unseen_throughout"]["gains"], 1)

    def test_literal_action_matching_penalizes_commuting_writes(self):
        from scope_sensitivity import write_order_free

        self.assertEqual(write_order_free("ABMI"), "ABIM")
        for seq in ("ABIM", "AF", "F", "MA", "ML"):
            self.assertEqual(write_order_free(seq), seq)
        self.assertNotEqual(write_order_free("ABMI"), write_order_free("BAMI"))
        root = ROOT / "experiments/compact"
        policy = read_jsonl(root / "crossed800/eval/historical.jsonl")
        rule = read_jsonl(root / "static/eval/historical.jsonl")
        successful = [(p["actions"], r["actions"]) for p, r in zip(policy, rule)
                      if p["robust_success"] and r["robust_success"]]
        self.assertEqual(len(successful), 45)
        self.assertTrue(all(x != y and write_order_free(x) == write_order_free(y)
                            for x, y in successful))

    def test_widening_changes_only_the_policy_copy(self):
        from scope_ablation import Intervention
        from toolshift.compact import encode
        from toolshift.dataset import task_for
        from toolshift.domains import candidate_worlds
        from toolshift.protocol import observation
        from toolshift.sandbox import Sandbox

        class Probe:
            def choose(self, seen):
                self.received = seen
                return encode(seen).menu["A"]

        task = task_for(4, "travel")
        support = candidate_worlds("travel", "units")
        with Sandbox(task, support[0]) as env:
            public = observation(env.public_context(), [], support, 4)
        before = canonical(public)
        probe = Probe()
        policy = Intervention("wide", probe, {})
        self.assertIn(policy.choose(public), public["candidates"])
        self.assertEqual(canonical(public), before)
        public["context"]["uncertainty_contract"]["allowed"]["default_scope"] = ["all", "current"]
        self.assertEqual(public, probe.received)

    def test_wider_default_can_exclude_implicit_writes_but_preserves_optimal_cost(self):
        from toolshift.dataset import task_for
        from toolshift.domains import candidate_worlds
        from toolshift.oracle import ExactOracle
        for suite in ("no_drift", "mixed"):
            all_scopes = candidate_worlds("travel", "default_scope" if suite == "no_drift" else suite)
            for budget in range(4):
                task = task_for(4, "travel", query_budget=budget)
                both = ExactOracle(task, all_scopes).decide()
                for scope in ("current", "all"):
                    support = [w for w in all_scopes if w.default_scope == scope]
                    single = ExactOracle(task, support).decide()
                    self.assertEqual(both.worst_cost, single.worst_cost)
                    self.assertEqual(both.kind == "pause", single.kind == "pause")
                    if suite == "no_drift" and scope == "current":
                        self.assertTrue(any("scope" not in a.args for a in single.safe_actions))
                        self.assertTrue(all("scope" in a.args for a in both.safe_actions))


if __name__ == "__main__":
    unittest.main()
