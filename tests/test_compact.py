"""The policy only sees public DTOs. Evaluation alone sees the sampled world."""
from copy import deepcopy
from dataclasses import replace
import unittest

from toolshift.compact import LETTERS, encode, token_ids
from toolshift.compact_data import (_teacher, counterfactual_records, examples,
                                    stress_episodes)
from toolshift.compact_eval import measure, summarize, verify_tapes
from toolshift.dataset import episode_objects, generate_episodes, task_for
from toolshift.domains import candidate_worlds
from toolshift.io import canonical
from toolshift.policies import StaticPolicy
from toolshift.protocol import observation
from toolshift.sandbox import Sandbox
from toolshift.schema import Query
from toolshift.training import assert_group_disjoint


def initial(task, worlds, actual=0, query=None):
    with Sandbox(task, worlds[actual]) as env:
        if query:
            env.query(Query(query))
        return observation(env.public_context(), env.history, worlds,
                           task.query_budget - env.query_spent)


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.task = task_for(177, "travel")
        self.worlds = candidate_worlds("travel", "mixed")
        self.public = initial(self.task, self.worlds)

    def test_public_slots_preserve_each_candidate_and_ignore_listing_order(self):
        for domain in ("travel", "calendar", "catalog"):
            for budget in (0, 1, 4):
                obj = initial(task_for(33, domain, query_budget=budget),
                              candidate_worlds(domain))
                original = deepcopy(obj)
                state = encode(obj)
                self.assertEqual(obj, original)
                self.assertCountEqual(map(canonical, state.menu.values()),
                                      map(canonical, obj["candidates"]))
                self.assertEqual(state.aliases(list(state.menu.values())), "".join(state.menu))
                obj["candidates"].reverse()
                self.assertEqual(encode(obj), state)
                if budget == 4:
                    self.assertEqual("".join(state.menu), LETTERS)
                    self.assertIn("scope", state.menu["G"]["arguments"])
                    self.assertNotIn("scope", state.menu["H"]["arguments"])

    def test_no_peeking_before_or_after_a_partial_query(self):
        starts = [encode(initial(self.task, self.worlds, i)) for i in range(8)]
        self.assertTrue(all(x == starts[0] for x in starts))
        replies = [initial(self.task, self.worlds, i, "inspect_units") for i in range(8)]
        self.assertEqual(len({encode(x).prompt for x in replies}), 2)
        self.assertEqual(len({encode(x, blind=True).prompt for x in replies}), 1)
        self.assertEqual(encode(replies[0]).menu, encode(replies[7]).menu)
        self.assertNotIn("trip_main", starts[0].prompt)
        self.assertNotIn(str(self.task.target_value), starts[0].prompt)

    def test_full_reply_replaces_all_three_fields(self):
        view = initial(self.task, self.worlds, 7, "read_contract")
        self.assertIn("unit=60 mode=replace scope=all", encode(view).prompt)
        self.assertIn("budget=1", encode(view).prompt)
        self.assertNotIn("E", encode(view).menu)
        view["history"][0]["observation"]["contract"]["collection_update"] = "other"
        with self.assertRaises(ValueError):
            encode(view)

    def test_reject_privileged_inputs_unsupported_contract_and_duplicate_slots(self):
        for key in ("world_id", "acceptable_decisions", "suite", "task_id", "oracle"):
            view = deepcopy(self.public)
            view["history"].append({key: 123})
            with self.assertRaises(ValueError):
                encode(view)
        with self.assertRaises(ValueError):
            encode(initial(self.task, (self.worlds[0], self.worlds[-1])))
        self.public["candidates"].append(self.public["candidates"][0])
        with self.assertRaises(ValueError):
            encode(self.public)

    def test_close_over_both_write_orders_and_only_train_rows(self):
        rows = list(_teacher(self.task, candidate_worlds("travel", "no_drift")[:1]))
        self.assertEqual({len(r["observation"]["history"]) for r in rows}, {0, 1})
        self.assertEqual({encode(r["observation"]).aliases(r["acceptable_decisions"])
                          for r in rows}, {"GHKL", "GH", "KL"})
        with self.assertRaises(ValueError):
            examples([dict(rows[0], split="test")])
        with self.assertRaises(ValueError):
            counterfactual_records([stress_episodes()[0]])

    def test_no_alias_conflicts_even_between_different_source_objects(self):
        rows = [next(_teacher(task_for(i, "travel"), self.worlds[:1])) for i in (5, 8)]
        self.assertEqual(len(set(examples(rows))), 1)
        rows[-1]["acceptable_decisions"] = [{"type": "stop", "status": "pause"}]
        with self.assertRaises(ValueError):
            examples(rows)

    def test_migration_support_without_joint_unknowns(self):
        worlds = self.worlds[::4]  # unit differs; update and default scope fixed
        labels = next(_teacher(self.task, worlds))["acceptable_decisions"]
        self.assertEqual(labels, [Query("inspect_units").decision()])
        no_budget = replace(self.task, query_budget=0)
        self.assertEqual(next(_teacher(no_budget, worlds))["acceptable_decisions"][0]["type"],
                         "stop")

    def test_holdout_domain_groups_and_initial_states(self):
        stress = stress_episodes()
        self.assertEqual(len(stress), 108)
        self.assertEqual(len({e["group_id"] for e in stress}), 18)
        self.assertEqual(len({e["episode_id"] for e in stress}), 108)
        assert_group_disjoint(generate_episodes(60), stress)
        prompts = set()
        for e in stress:
            task, _, support = episode_objects(e)
            state = encode(initial(task, support))
            self.assertIn("unit=?", state.prompt)
            self.assertIn("mode=?", state.prompt)
            prompts.add(state.prompt)
        self.assertEqual(len(prompts), 12)

    def test_replay_recomputes_receipts_and_catches_missing_or_forged_rows(self):
        grid = stress_episodes()[:2]
        rows = measure({"holdout": grid}, StaticPolicy())["holdout"]
        self.assertEqual(summarize(rows, set())["overall"]["robust"], 2)
        verify_tapes(grid, {"static": rows})
        changed = deepcopy(rows)
        changed[0]["query_count"] += 1
        for bad in (rows[:-1], rows[::-1], changed,
                    [dict(rows[0], actions=rows[0]["actions"] + "F"), rows[1]]):
            with self.assertRaises(ValueError):
                verify_tapes(grid, {"static": bad})

    def test_single_token_check(self):
        class BadTokenizer:
            def encode(self, text, **kwargs):
                return [1]
        with self.assertRaises(ValueError):
            token_ids(BadTokenizer())


if __name__ == "__main__":
    unittest.main()
