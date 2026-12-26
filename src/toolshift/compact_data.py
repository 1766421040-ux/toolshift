"""Training-only counterfactuals and a disjoint, two-unknown stress grid."""
from __future__ import annotations

from dataclasses import replace
from itertools import product

from .compact import encode
from .dataset import episode_objects, semantic_group, task_for
from .domains import DOMAINS
from .io import canonical, digest
from .oracle import ExactOracle
from .protocol import observation, oracle_labels
from .sandbox import Sandbox
from .schema import Action, Query, WorldSpec
from .training import validate_training_records


def _worlds(domain, units, modes, scopes, visible):
    return tuple(WorldSpec(f"case-{i}", domain, u, m, s, visible)
                 for i, (u, m, s) in enumerate(product(units, modes, scopes)))


def stress_episodes() -> list[dict]:
    """Untouched source IDs, all with units AND update mode uncertain.

    Each row of the grid uses a different task. Retain all actual worlds.
    Scope may be fixed current, fixed all, or uncertain.
    """
    grid = [
        ("exact_all", 2, ("all",), True),
        ("slack_current", 3, ("current",), True),
        ("exact_both", 2, ("current", "all"), True),
        ("short", 1, ("current", "all"), True),
        ("offline", 4, ("current", "all"), False),
        ("slack_all", 4, ("all",), True),
    ]
    episodes = []
    for domain, config in DOMAINS.items():
        for i, (name, budget, scopes, visible) in enumerate(grid):
            task = task_for(260000 + i, domain, query_budget=budget, template=2)
            group = semantic_group(task)
            worlds = _worlds(domain, (1, config["alternate_factor"]),
                             ("append", "replace"), scopes, visible)
            for world in worlds:
                episodes.append({
                    "episode_id": digest(["stress-v1", group, name, world.to_dict()])[:24],
                    "group_id": group, "domain": domain, "suite": name,
                    "split": "test", "evaluation_category": "two_unknowns",
                    "task": task.to_dict(), "world": world.to_dict(),
                    "support": [w.to_dict() for w in worlds],
                })
    return episodes


def _teacher(task, worlds):
    """Select optimal queries first at equal minimax cost. Training only."""
    planner = ExactOracle(task, worlds)
    # Preserve both possible write orders whenever the teacher permits both.
    for world, numeric_first in product(worlds, (False, True)):
        with Sandbox(task, world) as sandbox:
            for _ in range(10):
                left = task.query_budget - sandbox.query_spent
                choice = planner.decide(sandbox.history, query_budget=left)
                if choice.kind == "done":
                    break
                public = observation(sandbox.public_context(), sandbox.history, worlds, left)
                labels = ([q.decision() for q in choice.queries]
                          if choice.queries else oracle_labels(choice))
                group = semantic_group(task)
                yield {"id": digest([group, public]), "split": "train", "group_id": group,
                       "observation": public, "acceptable_decisions": labels}

                def order(label):
                    numeric = "value" in label.get("arguments", {})
                    return (numeric != numeric_first, canonical(label))

                action = min(labels, key=order)
                if action["type"] == "stop":
                    break
                if action["type"] == "query":
                    sandbox.query(Query.from_dict(action))
                else:
                    sandbox.act(Action.from_dict(action))
            else:
                raise RuntimeError("Teacher failed to terminate")


def counterfactual_records(training_episodes):
    """Cross the fields, with uncertainty in at most one of units and mode."""
    sources = {"travel": {}, "catalog": {}}
    for episode in training_episodes:
        if episode["split"] != "train" or episode["domain"] not in sources:
            raise ValueError("Train groups from the original two domains only")
        task, _, _ = episode_objects(episode)
        if episode["group_id"] != semantic_group(task) or task.domain != episode["domain"]:
            raise ValueError("Invalid source group")
        sources[task.domain][episode["group_id"]] = task
    records = {}
    for domain, groups in sources.items():
        if not groups:
            raise ValueError("Both training domains are required")
        tasks = [groups[k] for k in sorted(groups)]
        alt = DOMAINS[domain]["alternate_factor"]
        combinations = product(((1,), (alt,), (1, alt)),
                               (("append",), ("replace",), ("append", "replace")),
                               (("current",), ("all",), ("current", "all")),
                               (True, False), (0, 1, 2, 3, 4))
        for index, (units, modes, scopes, visible, budget) in enumerate(combinations):
            if len(units) > 1 and len(modes) > 1:
                continue
            task = replace(tasks[index % len(tasks)], query_budget=budget)
            worlds = _worlds(domain, units, modes, scopes, visible)
            for row in _teacher(task, worlds):
                if records.setdefault(row["id"], row) != row:
                    raise ValueError("Conflicting supervision")
    return list(records.values())


def examples(rows):
    """Keep source multiplicity but reject label conflicts after projection."""
    validate_training_records(rows)
    seen = {}
    examples = []
    for row in rows:
        state = encode(row["observation"])
        targets = state.aliases(row["acceptable_decisions"])
        if seen.setdefault(state.prompt, targets) != targets:
            raise ValueError("Different labels for the same compact state")
        examples.append((state.prompt, "".join(state.menu), targets))
    return examples
