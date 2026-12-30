"""A start-of-task budget check for the compact two-write protocol."""
from __future__ import annotations

from copy import deepcopy

from .protocol import STOP, validate_public_observation


def initial_query_cost(observed: dict) -> int | None:
    """Return the minimum worst cost under the v1 Cartesian contract.

    None means an essential field is unobservable. The caller supplies a
    fresh v1 observation, not a general tool schema or a partial trajectory.
    Correlated contracts can invalidate the additive lower bound.
    """
    validate_public_observation(observed)
    if observed["history"]:
        raise ValueError("Preflight requires an initial observation")
    ctx = observed["context"]
    support = ctx["uncertainty_contract"]
    allowed = support["allowed"]
    if not support["cartesian"] or len(allowed["observable"]) != 1:
        raise ValueError("Expected independent fields and known visibility")
    required = {"unit_factor": "inspect_units", "update_mode": "inspect_update_mode"}
    needed = [query for key, query in required.items() if len(allowed[key]) > 1]
    if not needed:
        return 0
    if not allowed["observable"][0]:
        return None
    prices = {q["name"]: q["cost"] for q in ctx["queries"]}
    return min(prices["read_contract"], sum(prices[name] for name in needed))


class BudgetedPolicy:
    """Pause impossible tasks before calling the model. Never repair its answers."""

    def __init__(self, policy, *, widen_scope=False, cap_budget=False):
        self.policy = policy
        self.widen_scope = widen_scope
        self.cap_budget = cap_budget

    def choose(self, observed):
        if not observed["history"]:
            cost = initial_query_cost(observed)
            if cost is None or cost > observed["remaining_budget"]:
                return dict(STOP)
        if self.widen_scope or self.cap_budget:
            observed = deepcopy(observed)
        if self.widen_scope:
            support = observed["context"]["uncertainty_contract"]
            if not support["cartesian"]:
                raise ValueError("Cannot widen a joint contract")
            support["allowed"]["default_scope"] = ["all", "current"]
        if self.cap_budget:
            # Every query is affordable at this threshold. Only the input
            # changes; the sandbox still charges each call to the actual budget.
            threshold = max(q["cost"] for q in observed["context"]["queries"])
            observed["remaining_budget"] = min(observed["remaining_budget"], threshold)
        return self.policy.choose(observed)
