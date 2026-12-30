"""Paired dynamic catalog cases and independent SQL checks, CPU only."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import product

from .domains import make_task
from .live import (ANCHOR, METHODS, OTHER, TARGET, Catalog, Intent, Version,
                   dirty_fields, prepare)
from .sandbox import Sandbox
from .schema import WorldSpec

LIMITS = ((3, 1), (3, 2), (4, 2), (5, 2), (6, 2))
OUTCOMES = ("done", "wrong", "partial", "paused")


def version(index: int) -> Version:
    if type(index) is not int or not 0 <= index < 32:
        raise ValueError("Use a five-bit state 0 to 31.")
    tags = {ANCHOR}
    if index & 8:
        tags.add("spring")
    if index & 16:
        tags.add("blue")
    return Version(100 if index & 1 else 1, "replace" if index & 2 else "append",
                   frozenset(tags), "all" if index & 4 else "current")


def assess(records: dict, intent: Intent, before: Version) -> tuple[str, list[str]]:
    """Read the effects, never the commit decision or the refresh rule."""
    other = dict(cents=777, tags=["protected"], price_locked=False, tags_locked=False)
    if set(records) != {TARGET, OTHER} or records[OTHER] != other:
        return "wrong", ["non_target"]
    row = records[TARGET]
    issues = []
    expected = sorted(set(before.tags).union(intent.add) if row["tags_locked"] else before.tags)
    if row["cents"] != (intent.cents if row["price_locked"] else 100):
        issues.append("price")
    tags = row["tags"]
    if len(tags) != len(set(tags)):
        issues.append("duplicate")
    if set(expected) - set(tags):
        issues.append("lost")
    if set(tags) - set(expected):
        issues.append("resurrected")
    if issues:
        return "wrong", issues
    locks = row["price_locked"] + row["tags_locked"]
    return ("paused", "partial", "done")[locks], []


def _play(store: Catalog, observed, method: str, reads: int, rounds: int,
          intent: Intent, trace: bool) -> dict:
    """The client only uses receipts, acknowledgements, and its own counters."""
    history = []
    spent, requests, conflicts = 3, 0, 0
    pending = ["price", "tags"] if method == "split" else ["both"]
    for turn in range(1, rounds + 1):
        proposal = prepare(intent, observed)
        while pending:
            part = pending[0]
            reply = store.submit(method, proposal, part=part,
                                 refresh_budget=reads-spent if turn < rounds else None)
            requests += 1
            spent += len(reply.refreshed)
            conflicts += int(not reply.ok)
            if trace:
                history.append({"round": turn, "part": part, "read": observed.as_dict(),
                                "value": proposal.value if part != "tags" else None,
                                "items": list(proposal.items) if part != "price" else None,
                                "status": reply.status, "fields": list(reply.refreshed),
                                "spent": spent})
            if reply.ok:
                pending.pop(0)
            else:
                observed = reply.receipt
                break
        if not pending or observed is None:
            break
    return dict(reads=spent, attempts=requests, rejected=conflicts, trace=history)


def trial(start: int, mask: int, method: str, reads: int = 4, rounds: int = 2,
          trace: bool = True) -> dict:
    """One common rollout between the paid read and the first submission."""
    if method not in METHODS or type(mask) is not int or not 0 <= mask < 32:
        raise ValueError("Invalid policy or change mask.")
    if type(reads) is not int or reads < 3 or type(rounds) is not int or rounds not in (1, 2):
        raise ValueError("Each trial needs the initial three reads and one or two rounds.")
    initial = version(start)
    new = version(start ^ mask)
    intent = Intent()
    with Catalog(initial) as store:
        paid = store.snapshot()
        if mask:
            store.change(store.db, new)
        result = _play(store, paid, method, reads, rounds, intent, trace)
        records = store.records()
    status, issues = assess(records, intent, new)
    result.update(outcome=status, issues=issues)
    if trace:
        result.update(records=records, expected=dict(cents=intent.cents,
                                                    tags=sorted(new.tags | intent.add)))
    return result


def _supports(with_scope: bool):
    editable = ("spring", "summer", "blue", "gift")
    for factor, mode, scope in product((1, 100), ("append", "replace"),
                                       ("current", "all") if with_scope else ("current",)):
        for mask in range(16):
            tags = {ANCHOR, *(tag for i, tag in enumerate(editable) if mask & 1 << i)}
            yield Version(factor, mode, frozenset(tags), scope)


def sql_audit() -> dict:
    """The existing fixed-world environment independently executes stale actions.

    In each pair its initial state is the state *at* submission, with the
    desired final set defined before any stale action is executed.
    """
    intent = Intent()
    base = make_task("catalog")
    counts = Counter()
    for before, after in product(_supports(False), _supports(True)):
        proposal = prepare(intent, before.receipt(0))
        legal = not dirty_fields(proposal, after.receipt(1))
        task = replace(base, target_value=intent.cents, initial_items=tuple(sorted(after.tags)),
                       required_items=tuple(sorted(after.tags | intent.add)),
                       instruction="Check a previously compiled catalog update.")
        world = WorldSpec("audit", "catalog", after.factor, after.mode, after.default_scope)
        with Sandbox(task, world) as original:
            for action in proposal.actions():
                if original.act(action).error:
                    raise ValueError("Fixture generated an out-of-menu write.")
            actual = original.verify()["success"]
        if actual != legal:
            raise AssertionError(f"Predicate mismatch: {before}, {after}, {actual}, {legal}")
        counts["accepted" if legal else "refused"] += 1
    return dict(total=sum(counts.values()), **counts)


def compare():
    """Emit both aggregate results and a per-pair ledger with no timing noise."""
    summaries = {}
    ledger = [["start", "mask", "reads", "rounds", *METHODS]]
    for reads, rounds in LIMITS:
        totals = {name: Counter() for name in METHODS}
        for start, mask in product(range(32), repeat=2):
            row = [start, mask, reads, rounds]
            runs = {name: trial(start, mask, name, reads, rounds, False) for name in METHODS}
            effect = runs["effect"]
            for name, run in runs.items():
                status = run["outcome"]
                if run["reads"] > reads or run["attempts"] > rounds * (2 if name == "split" else 1):
                    raise AssertionError("Exceeded a declared budget.")
                if name not in ("blind", "split", "skip_tags") and status in ("wrong", "partial"):
                    raise AssertionError(f"Guard failure: {start}, {mask}, {name}")
                if rounds == 2 and name == "epoch_effect":
                    if (status, run["reads"]) != (effect["outcome"], effect["reads"]):
                        raise AssertionError("Projection-aware rebind should tie after one retry.")
                counts = totals[name]
                counts[status] += 1
                for k in ("reads", "attempts", "rejected"):
                    counts[k] += run[k]
                counts["effect_gains"] += int(effect["outcome"] == "done" and status != "done")
                counts["effect_losses"] += int(effect["outcome"] != "done" and status == "done")
                row.append(f"{status}|{run['reads']}|{run['attempts']}|{run['rejected']}")
            ledger.append(row)
        keys = (*OUTCOMES, "reads", "attempts", "rejected", "effect_gains", "effect_losses")
        summaries[f"{reads}/{rounds}"] = {
            name: {k: counts[k] for k in keys} for name, counts in totals.items()}
    return summaries, ledger
