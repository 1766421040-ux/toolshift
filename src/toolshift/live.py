"""A catalog that may change between read and commit.

This is an isolated extension, not a change to the fixed-world Sandbox.
A trusted client compiles a plan from a paid receipt. The service can refuse
that plan and return a fresh receipt, but never rewrites its arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import sqlite3
from typing import Optional

from .schema import Action, canonical

FIELDS = ("factor", "mode", "tags")
METHODS = ("blind", "split", "epoch_all", "epoch_delta", "epoch_effect",
           "fields", "effect", "old_mode", "skip_tags")
TARGET = "product_main"
OTHER = "product_other"
ANCHOR = "verified"


def _valid_names(names: frozenset[str]) -> bool:
    return isinstance(names, frozenset) and all(
        isinstance(name, str) and 0 < len(name) <= 100 for name in names)


@dataclass(frozen=True)
class Intent:
    cents: int = 14700
    add: frozenset[str] = frozenset({"spring", "summer"})

    def __post_init__(self) -> None:
        if (type(self.cents) is not int or not 0 < self.cents <= 10**8 or self.cents % 100
                or not _valid_names(self.add) or not self.add or ANCHOR in self.add):
            raise ValueError("Use a representable positive price and non-anchor additions.")


@dataclass(frozen=True)
class Receipt:
    revision: int
    factor: int
    mode: str
    tags: frozenset[str]

    def __post_init__(self) -> None:
        if (type(self.revision) is not int or self.revision < 0
                or type(self.factor) is not int or self.factor not in (1, 100)
                or self.mode not in ("append", "replace") or not _valid_names(self.tags)
                or ANCHOR not in self.tags):
            raise ValueError("Invalid catalog receipt.")

    def as_dict(self) -> dict:
        return dict(revision=self.revision, factor=self.factor, mode=self.mode,
                    tags=sorted(self.tags))


@dataclass(frozen=True)
class Version:
    """Fixture state, including the default scope hidden from the client."""
    factor: int
    mode: str
    tags: frozenset[str]
    default_scope: str = "current"

    def __post_init__(self) -> None:
        self.receipt(0)
        if self.default_scope not in ("current", "all"):
            raise ValueError("Invalid default scope.")

    def receipt(self, revision: int) -> Receipt:
        return Receipt(revision, self.factor, self.mode, self.tags)


@dataclass(frozen=True)
class Proposal:
    evidence: Receipt
    add: frozenset[str]
    value: int
    items: tuple[str, ...]

    def actions(self) -> tuple[Action, Action]:
        # The server checks these scopes; a changed default must not leak in.
        base = {"record_id": TARGET, "scope": "current"}
        return (Action("set_price", dict(base, value=self.value)),
                Action("update_tags", dict(base, items=list(self.items))))


def prepare(intent: Intent, receipt: Receipt) -> Proposal:
    items = (intent.add - receipt.tags if receipt.mode == "append"
             else receipt.tags | intent.add)
    if len(items) > 20:
        raise ValueError("Plan exceeds the catalog menu.")
    return Proposal(receipt, intent.add, intent.cents // receipt.factor, tuple(sorted(items)))


def dirty_fields(plan: Proposal, now: Receipt, *, projection: str = "current") -> tuple[str, ...]:
    """Which values does a recompiled proposal really need from this snapshot?

    'current' is deliberate: if the next compiler must switch from append
    to replace, it needs to know changes OUTSIDE the requested tags.
    The old-mode variant is an ablation of the refresh decision only.
    """
    seen = plan.evidence
    if projection == "all":
        changed = now.tags != seen.tags
    elif projection in ("current", "old"):
        mode = now.mode if projection == "current" else seen.mode
        if mode == "append":
            changed = now.tags & plan.add != seen.tags & plan.add
        else:
            changed = now.tags - plan.add != seen.tags - plan.add
    else:
        raise ValueError("Unknown comparison.")
    flags = (seen.factor != now.factor, seen.mode != now.mode, changed)
    return tuple(name for name, flag in zip(FIELDS, flags) if flag)


@dataclass(frozen=True)
class Reply:
    status: str
    refreshed: tuple[str, ...] = ()
    receipt: Optional[Receipt] = None

    @property
    def ok(self) -> bool:
        return self.status == "committed"


def _conflict(method: str, plan: Proposal, live: Receipt, part: str) -> Optional[tuple[str, ...]]:
    """None permits this write. An empty tuple means refresh just the epoch."""
    if method == "blind":
        return None
    if method.startswith("epoch_"):
        if plan.evidence.revision == live.revision:
            return None
        if method == "epoch_all":
            return FIELDS
        return dirty_fields(plan, live, projection="all" if method == "epoch_delta" else "current")
    if method in ("fields", "skip_tags"):
        exact = dirty_fields(plan, live, projection="all")
        if method == "skip_tags" and not {"mode", "factor"}.intersection(exact):
            return None
        return exact or None
    needs = dirty_fields(plan, live)
    if part == "price" and "factor" not in needs:
        return None
    if part == "tags":
        needs = tuple(key for key in needs if key != "factor")
    if method == "old_mode" and needs:
        return dirty_fields(plan, live, projection="old")
    return needs or None


class Catalog:
    """A trusted, finite, single-request SQLite service.

    One transaction covers precondition checks, both lock bits, and the
    revision bump. For the split control each call covers only one field.
    No client or fixture code runs while an application transaction is open.
    """

    def __init__(self, initial: Version, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(str(path), isolation_level=None, timeout=0.25)
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("CREATE TABLE contract (revision INTEGER NOT NULL, "
                                "factor INTEGER NOT NULL, mode TEXT NOT NULL, scope TEXT NOT NULL)")
                self.db.execute("CREATE TABLE catalog (id TEXT PRIMARY KEY, cents INTEGER NOT NULL, "
                                "tags TEXT NOT NULL, price_locked INTEGER NOT NULL, "
                                "tags_locked INTEGER NOT NULL)")
                self.db.execute("INSERT INTO contract VALUES (0,?,?,?)",
                                (initial.factor, initial.mode, initial.default_scope))
                self.db.executemany("INSERT INTO catalog VALUES (?,?,?,0,0)", [
                    (TARGET, 100, canonical(sorted(initial.tags))),
                    (OTHER, 777, canonical(["protected"])),
                ])
        except BaseException:
            self.db.close()
            raise

    def __enter__(self) -> "Catalog":
        return self

    def __exit__(self, *args) -> None:
        self.db.close()

    @staticmethod
    def change(db: sqlite3.Connection, new: Version) -> None:
        """Rollout fixture: publish a revision and optional external label edits."""
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE contract SET revision=revision+1, factor=?, mode=?, scope=?",
                       (new.factor, new.mode, new.default_scope))
            changed = db.execute("UPDATE catalog SET tags=? WHERE id=? AND tags_locked=0",
                                 (canonical(sorted(new.tags)), TARGET))
            if changed.rowcount != 1:
                raise ValueError("Label set is no longer editable.")

    def snapshot(self) -> Receipt:
        # A single SELECT, not three independent autocommit reads.
        revision, factor, mode, tags = self.db.execute(
            "SELECT revision, factor, mode, tags FROM contract, catalog WHERE id=?",
            (TARGET,)).fetchone()
        return Receipt(revision, factor, mode, frozenset(json.loads(tags)))

    def records(self) -> dict:
        """For the evaluator. Keep order and duplicates when reading actual effects."""
        return {rid: dict(cents=cents, tags=json.loads(tags), price_locked=bool(price),
                          tags_locked=bool(items))
                for rid, cents, tags, price, items in self.db.execute("SELECT * FROM catalog")}

    def _write(self, action: Action, live: Receipt) -> None:
        if action.args.get("scope") != "current" or action.args.get("record_id") != TARGET:
            raise ValueError("Live writes require the explicit target scope.")
        if action.tool == "set_price":
            price = action.args["value"] * live.factor
            cursor = self.db.execute("UPDATE catalog SET cents=?, price_locked=1 "
                                     "WHERE id=? AND price_locked=0", (price, TARGET))
        elif action.tool == "update_tags":
            items = list(action.args["items"])
            if live.mode == "append":
                items = sorted(live.tags) + items
            cursor = self.db.execute("UPDATE catalog SET tags=?, tags_locked=1 "
                                     "WHERE id=? AND tags_locked=0", (canonical(items), TARGET))
        else:
            raise ValueError("Unknown tool.")
        if cursor.rowcount != 1:
            raise ValueError("Request for a locked or missing record.")

    def submit(self, method: str, plan: Proposal, *, refresh_budget: Optional[int] = None,
               part: str = "both") -> Reply:
        """Use None to disable retries; a zero budget still permits free rebinding.

        Conflict detection and the optional refresh occur in one transaction.
        On conflicts the server only returns the newly purchased fields and
        a new revision, retaining the old receipt's values elsewhere.
        """
        if method not in METHODS or (part not in ("price", "tags")
                                     if method == "split" else part != "both"):
            raise ValueError("Invalid strategy or commit unit.")
        if refresh_budget is not None and (type(refresh_budget) is not int or refresh_budget < 0):
            raise ValueError("Invalid refresh budget.")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            live = self.snapshot()
            refresh = _conflict(method, plan, live, part)
            if refresh is not None:
                if refresh_budget is None or len(refresh) > refresh_budget:
                    return Reply("round_limit" if refresh_budget is None else "read_limit")
                patch = {key: getattr(live, key) for key in refresh}
                renewed = replace(plan.evidence, revision=live.revision, **patch)
                return Reply("conflict", refresh, renewed)
            price, tags = plan.actions()
            if part in ("both", "price"):
                self._write(price, live)
            if part in ("both", "tags"):
                self._write(tags, live)
            self.db.execute("UPDATE contract SET revision=revision+1")
            return Reply("committed")
