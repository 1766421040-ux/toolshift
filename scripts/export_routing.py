"""Rebuild the offline calendar exercise from real sandbox operations."""
from __future__ import annotations

import argparse
from pathlib import Path

from route_benchmark import EVIDENCE, calendar, planners, train
from toolshift.diagnostic_benchmark import complete_plan, execute_plan, run_episode
from toolshift.io import canonical, digest, read_jsonl

CASE = "calendar-24-32"
METHODS = ("fit17", "proved", "fields", "greedy_action", "exact_action")
BEGIN = '<script type="application/json" id="cases">'
END = '</script>'


def dataset():
    weights, _ = train()
    archive = {r["surcharge"]: r for r in read_jsonl(EVIDENCE / "graphs.jsonl")
               if r["id"] == CASE}
    panels = []
    for extra in (0, 10):
        problem = calendar(24, 32, extra)
        model = problem.public_model()
        if digest(model) != archive[extra]["public_sha256"]:
            raise ValueError("Case definition changed")
        runs = {}
        for name, tree in planners(model, weights):
            if name not in METHODS:
                continue
            paths = []
            for i in range(len(problem.worlds)):
                r = run_episode(problem, tree, i)
                if not r["robust_success"]:
                    raise ValueError("Unverified route")
                paths.append([entry["name"] for entry in r["query_history"]])
            if tree["worst_cost"] != archive[extra]["worst"][name]:
                raise ValueError("Cost changed")
            runs[name] = {"worst": tree["worst_cost"], "paths": paths}
        panels.append({"runs": runs, "prices": {q.name: q.cost for q in problem.queries}})
    writes = []
    for i, world in enumerate(problem.worlds):
        plan = complete_plan(model, i)
        checked = execute_plan(problem.task, world, plan)
        if not checked["verification"]["success"]:
            raise ValueError("SQL verification failed")
        writes.append({"payload": [step["args"] for step in plan],
                       "records": checked["state"]["records"]})
    return {"panels": panels, "writes": writes, "task": model["task"], "worlds": model["support"],
            "answers": {q.name: q.answers for q in problem.queries}}


def render(template: str):
    head, block = template.split(BEGIN)
    _, tail = block.split(END, 1)
    return head + BEGIN + canonical(dataset()).replace("<", "\\u003c") + END + tail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new file instead of verifying")
    args = parser.parse_args()
    original = (EVIDENCE / "demo.html").read_text(encoding="utf-8")
    html = render(original)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(html)
    elif html != original:
        raise ValueError("Replayed data differs from the demo")
    print("Verified 24 calendar versions, two prices, five policies and both SQL writes.")
