"""Record and independently replay a complete menu-selector evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import json

from .compact import encode
from .compact_data import stress_episodes
from .dataset import episode_objects, generate_episodes
from .evaluation import rollout
from .io import canonical, digest
from .oracle import ExactOracle
from .training import assert_group_disjoint


def fixtures(root: Path, stress_digest: str) -> dict:
    old = json.loads((root / "experiments/lora_main/evaluation_protocol.json").read_text())
    original = generate_episodes(60)
    indexed = {e["episode_id"]: e for e in original}
    paired = [indexed[k] for k in old["episode_ids"]]
    if len(set(old["episode_ids"])) != 51 or any(e["split"] != "test" for e in paired):
        raise ValueError("Unexpected historical evaluation protocol")
    stress = stress_episodes()
    assert_group_disjoint(original, stress)
    if digest(stress) != stress_digest or len({e["episode_id"] for e in stress}) != 108:
        raise ValueError("Stress grid differs from protocol")
    return {"historical": paired, "stress": stress}


class Memorizer:
    """Match the exact compact training prompt. Unknown inputs cause a pause."""

    def __init__(self, records):
        self.table = {prompt: targets[0] for prompt, _, targets in records}

    def choose(self, observed):
        state = encode(observed)
        return state.menu[self.table.get(state.prompt, "F")]


class Tape:
    """Stored action choices only. The environment regenerates all responses."""

    def __init__(self, letters):
        self.letters = iter(letters)

    def choose(self, observed):
        return encode(observed).menu[next(self.letters)]


class Recorder:
    def __init__(self, policy, *, blind=False):
        self.policy = policy
        self.blind = blind
        self.actions = ""
        self.prompts = []
        self.public = []

    def choose(self, observed):
        state = encode(observed, blind=self.blind)
        self.prompts.append(digest(state.prompt))
        self.public.append(digest(observed))
        action = self.policy.choose(observed)
        self.actions += state.aliases([action])
        return action


def record(episode, policy, planner, *, blind=False):
    agent = Recorder(policy, blind=blind)
    row = rollout(episode, agent, "compact", oracle=planner)
    if row["termination"] in {"invalid_decision", "policy_error"}:
        raise ValueError(f"Invalid policy call in {episode['episode_id']}: {row['trace'][-1]}")
    fields = ("episode_id", "group_id", "suite", "domain", "termination", "success",
              "robust_success", "oracle_feasible", "invariant_ok", "uncertified_actions",
              "action_count", "query_count", "query_cost")
    return {**{k: row[k] for k in fields}, "actions": agent.actions,
            "prompt_digests": agent.prompts,
            "replay_digest": digest([episode, agent.public, row["trace"], row["verification"]])}


def totals(rows):
    return {
        "episodes": len(rows),
        "groups": len({r["group_id"] for r in rows}),
        "unique_initial_prompts": len({r["prompt_digests"][0] for r in rows}),
        "feasible": sum(r["oracle_feasible"] for r in rows),
        "actual": sum(r["success"] for r in rows),
        "robust": sum(r["robust_success"] for r in rows),
        "abstained": sum(r["termination"] == "abstained" for r in rows),
        "infeasible_with_write": sum(not r["oracle_feasible"] and r["action_count"] > 0
                                     for r in rows),
        "invariant_violation": sum(not r["invariant_ok"] for r in rows),
        "uncertified_write_episodes": sum(r["uncertified_actions"] > 0 for r in rows),
        "query_count": sum(r["query_count"] for r in rows),
        "query_cost": sum(r["query_cost"] for r in rows),
        "query_episodes": sum(r["query_count"] > 0 for r in rows),
        "decisions": sum(len(r["actions"]) for r in rows),
    }


def summarize(rows, training_prompts):
    suites = defaultdict(list)
    for row in rows:
        suites[row["suite"]].append(row)
    return {
        "overall": totals(rows),
        "by_suite": {s: totals(cases) for s, cases in sorted(suites.items())},
        "seen_initial_episodes": sum(r["prompt_digests"][0] in training_prompts for r in rows),
        "first_actions": dict(Counter(r["actions"][0] for r in rows)),
        "seen_decisions": sum(p in training_prompts for r in rows for p in r["prompt_digests"]),
    }


def measure(fixtures_by_split, policy, *, blind=False):
    """A shared planner per scenario is only used by the verifier inside rollout."""
    result = {}
    for split, scenarios in fixtures_by_split.items():
        rows = []
        for _, block in groupby(scenarios, lambda e: canonical([e["task"], e["support"]])):
            batch = list(block)
            task, _, worlds = episode_objects(batch[0])
            planner = ExactOracle(task, worlds)
            rows.extend(record(e, policy, planner, blind=blind) for e in batch)
        result[split] = rows
    return result


def verify_tapes(scenarios, tapes):
    """Fail closed on missing, duplicated, reordered or changed traces and scores."""
    for arm, rows in tapes.items():
        if [r["episode_id"] for r in rows] != [e["episode_id"] for e in scenarios]:
            raise ValueError(f"{arm}: incomplete or reordered grid")
    previous = None
    for i, episode in enumerate(scenarios):
        key = canonical([episode["task"], episode["support"]])
        if previous != key:
            task, _, worlds = episode_objects(episode)
            planner = ExactOracle(task, worlds)
            previous = key
        for arm, rows in tapes.items():
            expected = rows[i]
            actual = record(episode, Tape(expected["actions"]), planner,
                            blind=arm.endswith("_blind"))
            if canonical(actual) != canonical(expected):
                raise ValueError(f"{arm}: replay mismatch at {episode['episode_id']}")


class SlotLinear:
    """Softmax over aliases with additive, one-hot compact input fields.

    This deliberately simple control tests whether the learned improvement
    requires an LM once domain-specific payload copying has been removed.
    """

    def __init__(self, records, order, batch_size=4):
        import math
        from .training import set_softmax_loss_gradient
        self.weights = defaultdict(float)
        accumulator = defaultdict(float)
        for start in range(0, len(order), batch_size):
            gradients = defaultdict(float)
            for index in order[start:start + batch_size]:
                prompt, menu, good = records[index]
                scores = self.scores(prompt, menu)
                _, deriv = set_softmax_loss_gradient(scores, [menu.index(k) for k in good])
                for key, grad in zip(menu, deriv):
                    for field in prompt.split():
                        gradients[key, field] += grad / batch_size
            for feature, grad in gradients.items():
                accumulator[feature] += grad * grad
                self.weights[feature] -= 0.2 * grad / (math.sqrt(accumulator[feature]) + 1e-8)

    def scores(self, prompt, menu):
        return [sum(self.weights.get((key, field), 0.) for field in prompt.split())
                for key in menu]

    def choose(self, observed):
        state = encode(observed)
        scores = dict(zip(state.menu, self.scores(state.prompt, state.menu)))
        return state.menu[max(scores, key=scores.get)]
