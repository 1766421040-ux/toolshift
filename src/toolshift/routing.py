"""Price public evidence before taking an irreversible action.

These planners accept the same validated public model as diagnostic_benchmark.
The hidden row is not an input. All arithmetic on prices and ranks is rational.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

from .diagnostic_benchmark import (
    _classes, _cost, _cost_fields, _leaf, _node_cost, _partition, compile_tree,
)


class Bounds(NamedTuple):
    lower: Fraction
    upper: Fraction

    def estimate(self, weight):
        return self.lower + weight * (self.upper - self.lower)


class PairCover:
    """Bounds on worst query cost for any surviving set of hypotheses.

    A conflicting pair must be distinguished on at least one path. Conversely,
    asking a set of probes separating every such pair always suffices.
    """

    def __init__(self, model: dict):
        self.rows = tuple(range(len(model["support"])))
        self.queries = sorted(model["queries"], key=lambda q: q["name"])
        self.cost = tuple(_cost(q["cost"]) for q in self.queries)
        classes = _classes(model)
        self.pairs = [(i, j) for i, j in combinations(self.rows, 2) if classes[i] != classes[j]]
        # Bit k marks whether the query separates conflicting pair k.
        self.covers = [
            sum(1 << k for k, (i, j) in enumerate(self.pairs) if q["answers"][i] != q["answers"][j])
            for q in self.queries
        ]
        self.priced = sorted(zip(self.cost, self.covers))
        options = [(p + q, a | b) for (p, a), (q, b) in combinations(self.priced, 2)]
        # A feasible fallback if the custom model needs more than two probes.
        union = 0
        for bits in self.covers:
            union |= bits
        options.append((sum(self.cost, Fraction()), union))
        self.options = sorted(self.priced + options)
        self.cache = {}

    def bounds(self, rows: tuple) -> Bounds | None:
        if rows in self.cache:
            return self.cache[rows]
        members = set(rows)
        need = sum(1 << k for k, (i, j) in enumerate(self.pairs) if i in members and j in members)
        if not need:
            result = Bounds(Fraction(), Fraction())
        else:
            # Sweep probes in increasing price. The first prefix covering all
            # pairs ends at max_pair min_{separating probe} price, a lower bound.
            result = None
            union = 0
            for price, bits in self.priced:
                union |= bits
                if union & need == need:
                    upper = next(c for c, cover in self.options if cover & need == need)
                    result = Bounds(price, upper)
                    break
        self.cache[rows] = result
        return result


def fit_weight(public_models) -> tuple[Fraction, int]:
    """Fit one scalar by least squares to the optimal cost at each training root."""
    numerator, denominator, informative = Fraction(), Fraction(), 0
    for model in public_models:
        cover = PairCover(model)
        bounds = cover.bounds(cover.rows)
        if bounds is None:
            raise ValueError("Teacher requires solvable public models")
        gap = bounds.upper - bounds.lower
        if not gap:
            continue
        teacher = _node_cost(compile_tree(model, "exact_action")["tree"])
        if teacher is None or not bounds.lower <= teacher <= bounds.upper:
            raise ValueError("Invalid cost bounds")
        numerator += gap * (teacher - bounds.lower)
        denominator += gap * gap
        informative += 1
    if not denominator:
        raise ValueError("No training graph separates the cost bounds")
    return numerator / denominator, informative


def route(model: dict, weight: Fraction, *, prove=False, fields_only=False) -> dict:
    """Compile either a ranked tree or an exact search with learned ordering.

    The rank estimates which candidate to try first. Only a lower bound
    compared with the cost of an actual tree can rule out another candidate.
    No predicted cost is passed to the budget checker.
    """
    if not isinstance(weight, Fraction) or not 0 <= weight <= 1:
        raise ValueError("Expected a rational weight in [0, 1]")
    if fields_only and prove:
        raise ValueError("Field order is a baseline, not an exact search")
    cover = PairCover(model)
    stats = {"pruned": 0}

    @lru_cache(None)
    def solve(rows: tuple):
        interval = cover.bounds(rows)
        if interval is not None and not interval.upper:
            return _leaf(model, rows)
        pause = {"type": "pause", "remaining_rows": list(rows),
                 "reason": "unidentifiable", **_cost_fields(None)}
        if interval is None:
            return pause
        options = []
        for q, cost in zip(cover.queries, cover.cost):
            cells = _partition(q, rows)
            if len(cells) == 1:
                continue
            if fields_only:
                order = ("field_unit_factor", "field_update_mode")
                if q["name"] in order:
                    options.append((order.index(q["name"]), cost, q["name"], cost, cells))
                continue
            children = [cover.bounds(cell) for cell in cells.values()]
            # Solvability of the parent implies that of every child.
            lower = cost + max(b.lower for b in children)
            estimate = cost + max(b.estimate(weight) for b in children)
            options.append((estimate, cost, q["name"], lower, cells))

        best, winner = None, pause
        for _, cost, name, lower, cells in sorted(options):
            if best is not None and lower >= best:
                stats["pruned"] += 1
                continue
            children = {answer: solve(subset) for answer, subset in cells.items()}
            amounts = [_node_cost(child) for child in children.values()]
            if None not in amounts:
                actual = cost + max(amounts)
                if best is None or actual < best:
                    best = actual
                    winner = {"type": "query", "query": name, "cost": float(cost),
                              "remaining_rows": list(rows), "children": children,
                              **_cost_fields(actual)}
            if not prove:
                break
        return winner

    tree = solve(cover.rows)
    method = "bounded" if prove else "ranked"
    return {"method": "fields" if fields_only else method,
            "tree": tree, "worst_cost": tree["worst_cost"],
            "states_examined": solve.cache_info().currsize,
            "bounds_evaluated": len(cover.cache), **stats}
