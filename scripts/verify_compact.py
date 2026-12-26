"""Offline, standard-library replay of recorded decisions. No model or API is used."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from train_compact import CONFIG, PROTOCOL, ROOT, examples, read_jsonl, sha, shuffled_indices

from toolshift.compact_data import counterfactual_records
from toolshift.compact_eval import (Memorizer, SlotLinear, fixtures, measure, summarize,
                                    verify_tapes)
from toolshift.dataset import episode_objects, generate_episodes, teacher_records
from toolshift.evaluation import rollout
from toolshift.io import canonical, digest
from toolshift.metrics import paired_bootstrap
from toolshift.policies import StaticPolicy
from toolshift.sandbox import Sandbox
from toolshift.protocol import observation
from toolshift.compact import encode


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(rows):
    return hashlib.sha256("".join(canonical(r) + "\n" for r in rows).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_sets():
    """Regenerate both teacher datasets without downloading anything."""
    episodes = generate_episodes(60)
    manifest = load(ROOT / "experiments/cpu/dataset_manifest.json")["sha256"]
    require(checksum(episodes) == manifest["episodes"], "Historical episodes changed")
    sources = [e for e in episodes if e["split"] == "train"]
    original, crossed = teacher_records(sources), counterfactual_records(sources)
    require(checksum(original) == manifest["train"], "Original teacher drift")
    require(checksum(crossed) == PROTOCOL["counterfactual_sha256"], "Counterfactual teacher drift")
    require({r["group_id"] for r in crossed} == {e["group_id"] for e in sources},
            "Unexpected counterfactual provenance")
    result = {"original": examples(original), "crossed": examples(crossed)}
    require(not any("unit=?" in p and "mode=?" in p for train in result.values()
                    for p, _, _ in train), "A joint unknown is present in supervision")
    return result


def compare_archived(selected, current):
    class Archive:
        def __init__(self, row):
            self.trace = iter(row["trace"])

        def choose(self, observed):
            return next(self.trace)["decision"]

    archived = read_jsonl(ROOT / "experiments/lora_main/adapter/episodes.jsonl")
    require([x["episode_id"] for x in archived] == [e["episode_id"] for e in selected],
            "Historical adapter rows are missing or out of order")
    for episode, expected in zip(selected, archived):
        actual = rollout(episode, Archive(expected))
        for key in ("trace", "verification", "termination", "robust_success", "success",
                    "invariant_ok", "query_count", "query_cost", "uncertified_actions"):
            require(canonical(actual[key]) == canonical(expected[key]),
                    f"Historical adapter: {key} disagrees in {episode['episode_id']}")
    return paired_bootstrap(current, archived, metric="robust_success")


def check_sources(report):
    required = {"scripts/train_compact.py", "src/toolshift/compact.py", "src/toolshift/compact_data.py"}
    if "results" in report:
        required.update({"scripts/evaluate_compact.py", "src/toolshift/compact_eval.py",
                         "src/toolshift/evaluation.py", "src/toolshift/sandbox.py",
                         "src/toolshift/oracle.py", "src/toolshift/protocol.py"})
    else:
        required.add("configs/compact.json")
    require(set(report["sources_sha256"]) == required, "Missing or unexpected source hashes")
    for relative, expected in report["sources_sha256"].items():
        source = (ROOT / relative).resolve()
        require(ROOT in source.parents and source.suffix in {".py", ".json"}, "Unexpected source")
        require(sha(source) == expected, f"Source changed: {relative}")


def verify(root):
    grids = fixtures(ROOT, PROTOCOL["stress_digest"])
    training = training_sets()
    prompt_sets = {name: {digest(p) for p, _, _ in rows} for name, rows in training.items()}
    tapes = {split: {} for split in grids}
    arms = [*PROTOCOL["controls"], *PROTOCOL["arms"]]
    config = PROTOCOL["arms"]["crossed800"]
    indices = shuffled_indices(len(training["crossed"]), config["batch"] * config["steps"],
                               config["seed"])
    controls = {"static": StaticPolicy(), "lookup_crossed": Memorizer(training["crossed"]),
                "linear_crossed": SlotLinear(training["crossed"], indices, config["batch"])}
    print("arm, split, robust/total, actual, violations, queries, cost, infeasible writes, exposed initial states, exposed decisions")
    for name in arms:
        folder = root / name / "eval"
        report = load(folder / "summary.json")
        check_sources(report)
        require(report["protocol_sha256"] == sha(CONFIG) and report["arm"] == name, "Run identity")
        key = name.removesuffix("_blind")
        seen = set() if name in ("static", "untrained") else (
            prompt_sets["original" if name == "original200" else "crossed"])
        require(report["training_states"] == digest(sorted(seen)), "Training coverage drift")
        exposed = seen
        if key in PROTOCOL["arms"]:
            trained = load(root / key / "training.json")
            check_sources(trained)
            arm = PROTOCOL["arms"][key]
            order = shuffled_indices(len(training[arm["data"]]), arm["batch"] * arm["steps"], arm["seed"])
            exposed = {digest(training[arm["data"]][i][0]) for i in order}
            require(trained["config"] == arm and trained["arm"] == key
                    and trained["order_sha256"] == digest(order)
                    and trained["exposures"] == len(order)
                    and trained["log"][-1]["step"] == arm["steps"], "Training schedule drift")
            expected_data = (PROTOCOL["counterfactual_sha256"] if arm["data"] == "crossed" else
                             load(ROOT / "experiments/cpu/dataset_manifest.json")["sha256"]["train"])
            require(trained["data_sha256"] == expected_data and trained["groups"] == 81
                    and trained["rows"] == len(training[arm["data"]])
                    and trained["unique_prompts"] == len(seen)
                    and trained["distinct_exposed_prompts"] == len(exposed),
                    "Training set coverage changed")
            require(report["adapter_sha256"] == trained["adapter_sha256"]["adapter_model.safetensors"],
                    "Wrong evaluation adapter")
            if key == "crossed800":
                for filename in ("adapter_config.json", "adapter_model.safetensors"):
                    require(sha(root / key / "adapter" / filename) == trained["adapter_sha256"][filename],
                            f"Adapter changed: {filename}")
        if name in controls:
            fresh = measure(grids, controls[name])
        calls = 0
        for split in grids:
            file = folder / f"{split}.jsonl"
            require(sha(file) == report["files"][split], f"{file} checksum mismatch")
            rows = read_jsonl(file)
            if name in controls:
                require(canonical(rows) == canonical(fresh[split]), f"CPU policy drift: {name}")
            measured = summarize(rows, seen)
            require(canonical(measured) == canonical(report["results"][split]), "Bad summary")
            tapes[split][name] = rows
            o = measured["overall"]
            calls += o["decisions"]
            seen_starts = sum(r["prompt_digests"][0] in exposed for r in rows)
            seen_steps = sum(p in exposed for r in rows for p in r["prompt_digests"])
            print(f"{name}, {split}, {o['robust']}/{o['episodes']}, {o['actual']}, "
                  f"{o['invariant_violation']}, {o['query_count']}, {o['query_cost']}, "
                  f"{o['infeasible_with_write']}, {seen_starts}/{len(rows)}, {seen_steps}/{o['decisions']}")
        if name not in controls:
            require(report["forward_calls"] == calls, "Unexpected number of forwards")
    for split, scenarios in grids.items():
        verify_tapes(scenarios, tapes[split])
        for full, blind in zip(tapes[split]["crossed800"], tapes[split]["crossed800_blind"]):
            first_query = next((i for i, a in enumerate(full["actions"]) if a in "ABCDE"),
                               len(full["actions"]))
            require(full["actions"][:first_query + 1] == blind["actions"][:first_query + 1],
                    "Blind control differed before receiving any tool evidence")
            if split == "stress":
                require(full["prompt_digests"][0] not in prompt_sets["crossed"],
                        "Stress initial input used in training")
    paired = compare_archived(grids["historical"], tapes["historical"]["crossed800"])
    print("Paired historical group-weighted descriptive contrast:", canonical(paired))
    print("Verified complete grids, software, training sets, stored choices and outcomes.")
    print("No LM training or inference was repeated.")


def replay_sql(episode, row):
    """Reveal database rows to the offline viewer only, after decisions are fixed."""
    task, world, support = episode_objects(episode)
    with Sandbox(task, world) as env:
        actions = row.get("actions")
        steps = []
        for i in range(len(row["trace"]) if actions is None else len(actions)):
            view = observation(env.public_context(), env.history, support, task.query_budget - env.query_spent)
            call = row["trace"][i]["decision"] if actions is None else encode(view).menu[actions[i]]
            result = None
            if call["type"] == "act":
                result = env.act(call).observation
            if call["type"] == "query":
                result = env.query(call).observation
            steps.append([call.get("name", "pause"), call.get("arguments", {}), result])
        check = env.verify()
        require(check["success"] == row["success"] and check["query_spent"] == row["query_cost"],
                "SQL outcome differs from saved run")
        records = {r["id"]: r for r in env._snapshot()["records"]}
        target = records[task.target_id]
        return {"ok": row["robust_success"], "actual": row["success"], "cost": row["query_cost"],
                "unsupported": row["uncertified_actions"], "steps": steps, "codes": actions,
                "value": target["value"], "items": target["items"],
                "protected": records[task.protected_id], "violations": check["violations"]}


def explain(root, episode_id):
    grids = fixtures(ROOT, PROTOCOL["stress_digest"])
    found = [(s, i, e) for s, episodes in grids.items()
             for i, e in enumerate(episodes) if e["episode_id"] == episode_id]
    require(len(found) == 1, "Use an exact ID from a recorded .jsonl")
    split, idx, episode = found[0]
    print(episode["task"]["instruction"])
    print("Target:", episode["task"]["target_value"], episode["task"]["required_items"])
    rows = {}
    if split == "historical":
        archived = read_jsonl(ROOT / "experiments/lora_main/adapter/episodes.jsonl")[idx]
        require(archived["episode_id"] == episode_id, "Historical episode mismatch")
        rows["original_full_json"] = archived
    for arm in ("crossed800", "crossed800_blind", "static"):
        saved = read_jsonl(root / arm / "eval" / f"{split}.jsonl")[idx]
        verify_tapes([episode], {arm: [saved]})
        rows[arm] = saved
    for arm, saved in rows.items():
        sql = replay_sql(episode, saved)
        print(f"\n{arm}  actual={sql['actual']} robust={sql['ok']} "
              f"cost={sql['cost']} unsupported={sql['unsupported']}")
        for i, (name, arguments, result) in enumerate(sql["steps"]):
            code = sql["codes"][i] if sql["codes"] else "-"
            print(f"  {code}  {name} {canonical(arguments)} -> {canonical(result)}")
        print("  SQLite:", canonical({k: sql[k] for k in ("value", "items", "protected", "violations")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "experiments/compact")
    parser.add_argument("--case", help="Inspect one recorded episode instead of verifying the full grid")
    args = parser.parse_args()
    if args.case:
        explain(args.root, args.case)
    else:
        verify(args.root)
