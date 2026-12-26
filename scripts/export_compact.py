"""Export the paired model decisions and their replayed SQLite effects offline."""
from __future__ import annotations

import argparse
from pathlib import Path

from verify_compact import PROTOCOL, ROOT, compare_archived, fixtures, read_jsonl, replay_sql, require, verify_tapes

from toolshift.compact_eval import Tape
from toolshift.evaluation import rollout
from toolshift.oracle import ExactOracle
from toolshift.dataset import episode_objects
from toolshift.io import canonical


def widened_outcomes(root, scenarios):
    """Show the post-hoc ablation when it is available; regrade the saved choices."""
    path = root / "scope/pairs.jsonl"
    if not path.exists():
        return []
    indexed = {r["id"]: r["wide"] for r in read_jsonl(path)}
    rows = []
    previous = None
    for episode in scenarios:
        key = canonical([episode["task"], episode["support"]])
        if key != previous:
            task, _, support = episode_objects(episode)
            planner = ExactOracle(task, support)
            previous = key
        saved = indexed[episode["episode_id"]]
        row = rollout(episode, Tape(saved["actions"]), oracle=planner)
        require(row["termination"] in {"abstained", "committed"} and
                row["robust_success"] == saved["robust"] and row["query_cost"] == saved["cost"],
                "Scope ablation replay mismatch")
        rows.append(dict(row, actions=saved["actions"]))
    return rows


def cases(root):
    result = {}
    for split, scenarios in fixtures(ROOT, PROTOCOL["stress_digest"]).items():
        tapes = {name: read_jsonl(root / name / "eval" / (split + ".jsonl"))
                 for name in ("crossed800", "crossed800_blind", "static")}
        verify_tapes(scenarios, tapes)
        if split == "historical":
            compare_archived(scenarios, tapes["crossed800"])
            tapes["previous"] = read_jsonl(ROOT / "experiments/lora_main/adapter/episodes.jsonl")
        elif outcomes := widened_outcomes(root, scenarios):
            tapes["wide"] = outcomes
        rows = []
        for i, e in enumerate(scenarios):
            t, w, _ = episode_objects(e)
            rows.append({"id": e["episode_id"], "domain": t.domain, "suite": e["suite"],
                         "feasible": tapes["static"][i]["oracle_feasible"],
                         "budget": t.query_budget, "value": t.target_value, "items": t.required_items,
                         "world": [w.unit_factor, w.update_mode, w.default_scope, w.observable],
                         "arms": {arm: replay_sql(e, tape[i]) for arm, tape in tapes.items()}})
        result[split] = rows
    return result


def export(root, output):
    template = Path(__file__).with_name("compact_report.html").read_text(encoding="utf-8")
    payload = canonical(cases(root)).replace("<", "\\u003c")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*DATA*/", payload))
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "experiments/compact")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/compact.html")
    args = parser.parse_args()
    export(args.root, args.output)
