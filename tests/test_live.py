"""Unit, transaction, and explicit counterexample checks for the live protocol."""
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from toolshift.domains import make_task
from toolshift.live import (Catalog, Intent, METHODS, OTHER, TARGET, Receipt, Version,
                            dirty_fields, prepare)
from toolshift.live_benchmark import assess, trial, version
from toolshift.sandbox import Sandbox
from toolshift.schema import Action, WorldSpec


class LiveTests(unittest.TestCase):
    def test_changed_default_is_irrelevant_only_with_explicit_scope(self):
        run = trial(0, 4, "effect", 3, 1)
        self.assertEqual((run["outcome"], run["rejected"]), ("done", 0))
        self.assertFalse(run["records"][OTHER]["price_locked"])
        intent = Intent()
        proposal = prepare(intent, version(0).receipt(0))
        implicit, explicit = proposal.actions()
        implicit = Action(implicit.tool, {"record_id": TARGET, "value": implicit.args["value"]})
        world = WorldSpec("test", "catalog", default_scope="all")
        base = replace(make_task("catalog"), target_value=intent.cents,
                       required_items=("verified", "spring", "summer"))
        with Sandbox(base, world) as core:
            core.act(implicit)
            core.act(explicit)
            self.assertIn("non_target_changed", core.verify()["violations"])

    def test_change_never_refunded_by_conflicting_attempt(self):
        run = trial(0, 1, "blind")
        self.assertEqual(run["records"][TARGET]["cents"], 1470000)
        self.assertEqual(run["outcome"], "wrong")
        guarded = trial(0, 1, "effect")
        self.assertEqual(guarded["records"][TARGET]["cents"], 14700)
        self.assertEqual(guarded["trace"][0]["fields"], ["factor"])
        self.assertEqual(guarded["trace"][1]["value"], 147)

    def test_unrelated_label_means_different_things(self):
        append = trial(0, 16, "effect", 3, 1)
        self.assertEqual(append["outcome"], "done")
        self.assertIn("blue", append["records"][TARGET]["tags"])
        self.assertEqual(trial(0, 16, "fields", 3, 1)["outcome"], "paused")
        replace_old = trial(2, 16, "skip_tags")
        self.assertEqual(replace_old["issues"], ["lost"])
        self.assertEqual(trial(18, 16, "skip_tags")["issues"], ["resurrected"])
        guarded = trial(2, 16, "effect", 3, 1)
        self.assertEqual(guarded["outcome"], "paused")
        self.assertFalse(guarded["records"][TARGET]["price_locked"])
        self.assertEqual(trial(2, 16, "effect")["outcome"], "done")

    def test_requested_tag_was_added_or_removed(self):
        self.assertEqual(trial(0, 8, "blind")["issues"], ["duplicate"])
        self.assertEqual(trial(8, 8, "blind")["issues"], ["lost"])
        for start in (0, 8):
            self.assertEqual(trial(start, 8, "effect", 3, 1)["outcome"], "paused")
            for limit in (1, 2):
                self.assertEqual(trial(start+2, 8, "effect", 3, limit)["outcome"], "done")

    def test_wrong_refresh_projection_is_not_just_a_latency_difference(self):
        bad = trial(0, 18, "old_mode", 5, 2)
        good = trial(0, 18, "effect", 5, 2)
        self.assertEqual(bad["trace"][0]["fields"], ["mode"])
        self.assertEqual((bad["outcome"], bad["rejected"]), ("paused", 2))
        self.assertEqual(good["trace"][0]["fields"], ["mode", "tags"])
        self.assertEqual(good["outcome"], "done")
        # Reversed change: refreshing irrelevant tags would consume too much.
        self.assertEqual(trial(2, 18, "effect", 4, 2)["outcome"], "done")
        self.assertEqual(trial(2, 18, "old_mode", 4, 2)["outcome"], "paused")

    def test_global_rebind_is_a_strong_control(self):
        for mask in (0, 1, 2, 3, 4, 8, 16, 18, 31):
            for reads in (3, 4, 5, 6):
                a, b = [trial(0, mask, name, reads) for name in ("effect", "epoch_effect")]
                self.assertEqual((a["records"], a["reads"]), (b["records"], b["reads"]))
                self.assertLessEqual(a["rejected"], b["rejected"])
        self.assertEqual(trial(0, 4, "epoch_effect", 3, 1)["outcome"], "paused")
        rebound = trial(0, 4, "epoch_effect", 3, 2)
        self.assertEqual((rebound["outcome"], rebound["attempts"], rebound["reads"]),
                         ("done", 2, 3))
        self.assertEqual(rebound["trace"][1]["read"]["revision"], 1)

    def test_no_phantom_query_charges_and_no_silent_partial_batch(self):
        for method in METHODS:
            result = trial(0, 31, method, 3, 1)
            self.assertEqual(result["reads"], 3)
            self.assertTrue(all(not s["fields"] for s in result["trace"]))
        split = trial(2, 16, "split", 3, 2)
        self.assertTrue(split["records"][TARGET]["price_locked"])
        self.assertEqual(split["outcome"], "partial")
        self.assertEqual(trial(2, 16, "effect", 3, 2)["outcome"], "paused")
        self.assertEqual(trial(0, 31, "effect", 4, 2)["reads"], 3)

    def test_missing_anchor_removes_necessity_of_mode_condition(self):
        # A counterexample outside this extension's declared domain.
        base = replace(make_task("catalog"), initial_items=(),
                       required_items=("spring", "summer"), target_value=14700)
        omitted_anchor = [Action("set_price", {"record_id": TARGET, "value": 14700}),
                          Action("update_tags", {"record_id": TARGET,
                                                 "items": ["spring", "summer"]})]
        for mode in ("append", "replace"):
            with Sandbox(base, WorldSpec("x", "catalog", update_mode=mode)) as original:
                for action in omitted_anchor:
                    original.act(action)
                self.assertTrue(original.verify()["success"])
        with self.assertRaises(ValueError):
            Version(1, "append", frozenset())

    def test_independent_verifier_not_fooled_by_accepted_wrong_parameter(self):
        # Freshness alone does not validate the act of converting a user's price.
        with Catalog(version(0)) as service:
            wrong = replace(prepare(Intent(), service.snapshot()), value=147)
            self.assertTrue(service.submit("effect", wrong).ok)
            self.assertEqual(assess(service.records(), Intent(), version(0)), ("wrong", ["price"]))

    def test_paid_snapshot_omits_default_and_actual_state_id(self):
        with Catalog(version(0)) as a, Catalog(version(4)) as b:
            self.assertEqual(a.snapshot(), b.snapshot())
            self.assertEqual(set(a.snapshot().as_dict()), {"revision", "factor", "mode", "tags"})

    def test_invalid_calls_and_budget(self):
        for invalid in (True, 14, -1, 0, 0.0):
            with self.assertRaises(ValueError):
                Intent(invalid)
        for invalid in (-1, 32, True):
            with self.assertRaises(ValueError):
                version(invalid)
        with self.assertRaises(ValueError):
            trial(0, 1, "blind", reads=2)
        with self.assertRaises(ValueError):
            trial(0, 1, "blind", rounds=3)
        with self.assertRaises(ValueError):
            Receipt(0, True, "append", frozenset({"verified"}))
        with Catalog(version(0)) as store:
            plan = prepare(Intent(), store.snapshot())
            for method, part in (("other", "both"), ("effect", "price"), ("split", "both")):
                with self.assertRaises(ValueError):
                    store.submit(method, plan, part=part)
            with self.assertRaises(ValueError):
                store.submit("effect", plan, refresh_budget=True)
            with self.assertRaises(ValueError):
                dirty_fields(plan, plan.evidence, projection="guess")


class TransactionTests(unittest.TestCase):
    def test_real_rollback_after_price_update(self):
        with Catalog(version(2)) as store:
            before = store.records()
            store.db.execute("CREATE TRIGGER refuse BEFORE UPDATE OF tags ON catalog "
                             "BEGIN SELECT RAISE(ABORT, 'injected'); END")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "injected"):
                store.submit("effect", prepare(Intent(), store.snapshot()))
            self.assertEqual(store.records(), before)
            self.assertEqual(store.snapshot().revision, 0)
            self.assertFalse(store.db.in_transaction)

    def test_checked_effect_survives_opposing_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.sqlite"
            with Catalog(version(2), str(path)) as store:
                peer = sqlite3.connect(str(path), isolation_level=None, timeout=0)
                try:
                    plan = prepare(Intent(), store.snapshot())
                    Catalog.change(peer, version(18))
                    rejected = store.submit("effect", plan, refresh_budget=1)
                    self.assertFalse(rejected.ok)
                    self.assertEqual(rejected.refreshed, ("tags",))
                    # Trigger a genuine competing BEGIN after reads but before SQL writes.
                    errors = []
                    def contend():
                        try:
                            peer.execute("BEGIN IMMEDIATE")
                        except sqlite3.OperationalError as exc:
                            errors.append(str(exc))
                        else:
                            peer.rollback()
                        return 1
                    store.db.create_function("contend", 0, contend)
                    store.db.execute("CREATE TRIGGER try_write BEFORE UPDATE OF cents ON catalog "
                                     "BEGIN SELECT contend(); END")
                    self.assertTrue(store.submit("effect", prepare(Intent(), rejected.receipt)).ok)
                    self.assertEqual(len(errors), 1)
                    self.assertIn("locked", errors[0].lower())
                    tags, price = peer.execute("SELECT tags,cents FROM catalog WHERE id=?",
                                               (TARGET,)).fetchone()
                    self.assertEqual(sorted(json.loads(tags)), ["blue", "spring", "summer", "verified"])
                    self.assertEqual(price, 14700)
                finally:
                    peer.close()

    def test_reject_twice_if_world_changes_after_refresh(self):
        with Catalog(version(0)) as store:
            plan = prepare(Intent(), store.snapshot())
            store.change(store.db, version(16))
            reply = store.submit("epoch_effect", plan, refresh_budget=0)
            self.assertEqual(reply.refreshed, ())
            self.assertIsNotNone(reply.receipt)
            self.assertNotIn("blue", reply.receipt.tags)
            store.change(store.db, version(18))
            submit = store.submit("epoch_effect", prepare(Intent(), reply.receipt))
            self.assertEqual(submit.status, "round_limit")
            self.assertFalse(store.records()[TARGET]["price_locked"])

    def test_repeat_submission_does_not_unlock_or_reapply(self):
        with Catalog(version(0)) as store:
            plan = prepare(Intent(), store.snapshot())
            store.submit("effect", plan)
            committed = store.records()
            # The live labels have changed; a new plan still cannot overwrite locked fields.
            fresh = prepare(Intent(), store.snapshot())
            with self.assertRaisesRegex(ValueError, "locked"):
                store.submit("effect", fresh)
            self.assertEqual(store.records(), committed)
            self.assertFalse(store.db.in_transaction)


if __name__ == "__main__":
    unittest.main()
