"""Offline SmolLM2 LoRA fitting. Rebuild the counterfactual grid with --prepare."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolshift.compact import LETTERS, token_ids
from toolshift.compact_data import counterfactual_records, examples, stress_episodes
from toolshift.io import digest, read_jsonl, write_json, write_jsonl
from toolshift.training import _base_model_identity, assert_group_disjoint

CONFIG = ROOT / "configs/compact.json"
PROTOCOL = json.loads(CONFIG.read_text(encoding="utf-8"))
DATA = ROOT / "data/generated/main"
EXTRA = DATA.parent / "extra.jsonl"
BASE_MANIFEST = ROOT / "artifacts/smollm2-135m-lora/artifact_manifest.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_inputs():
    manifest = json.loads((ROOT / "experiments/cpu/dataset_manifest.json").read_text())
    for name in ("episodes", "train"):
        if sha(DATA / (name + ".jsonl")) != manifest["sha256"][name]:
            raise ValueError(f"Drift in original {name}")
    episodes = read_jsonl(DATA / "episodes.jsonl")
    splits = [[e for e in episodes if e["split"] == s] for s in ("train", "dev", "test")]
    stress = stress_episodes()
    if digest(stress) != PROTOCOL["stress_digest"]:
        raise ValueError("Unexpected stress grid")
    assert_group_disjoint(*splits, stress)
    return splits[0]


def check_base(base):
    manifest = json.loads(BASE_MANIFEST.read_text())
    if _base_model_identity(str(base), None)["local_files_sha256"] != manifest["base_model_files_sha256"]:
        raise ValueError("Unexpected model snapshot")
    if sha(base / "tokenizer.json") != PROTOCOL["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer")


def prepare():
    training = checked_inputs()
    rows = counterfactual_records(training)
    if {row["group_id"] for row in rows} != {e["group_id"] for e in training}:
        raise ValueError("Unexpected counterfactual sources")
    pairs = examples(rows)
    checksum = write_jsonl(EXTRA, rows)
    if checksum != PROTOCOL["counterfactual_sha256"]:
        raise ValueError("Counterfactual data differ from registered inputs")
    print(f"{len(pairs)} rows, {len(set(pairs))} unique compact states, {checksum}")


def packed(records, tokenizer):
    """Left pad for the last real token. Loss is never taken on a pad token."""
    import torch
    prompts = [tokenizer.encode(x[0], add_special_tokens=False) for x in records]
    width = max(map(len, prompts))
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(row)) + row for row in prompts])
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in prompts])
    legal = torch.tensor([[c in m for c in LETTERS] for _, m, _ in records])
    good = torch.tensor([[c in g for c in LETTERS] for _, _, g in records])
    if not good.any(dim=1).all() or (good & ~legal).any():
        raise ValueError("Empty or out-of-menu target")
    return ids, mask, legal, good


def loss(scores, legal, good):
    """Negative log of the total probability of the teacher set within the menu."""
    import torch
    all_mass = torch.logsumexp(scores.masked_fill(~legal, -torch.inf), dim=-1)
    target_mass = torch.logsumexp(scores.masked_fill(~good, -torch.inf), dim=-1)
    return (all_mass - target_mass).mean()


def shuffled_indices(size, total, seed):
    order = list(range(size))
    rng = random.Random(seed)
    stream = []
    while len(stream) < total:
        rng.shuffle(order)
        stream.extend(order)
    return stream[:total]


def fit(name, base, device, output):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_base(base)
    training = checked_inputs()
    config = PROTOCOL["arms"][name]
    path = DATA / "train.jsonl" if config["data"] == "original" else EXTRA
    if path == EXTRA and sha(path) != PROTOCOL["counterfactual_sha256"]:
        raise ValueError("Counterfactual training file changed")
    rows = read_jsonl(path)
    if {r["group_id"] for r in rows} != {e["group_id"] for e in training}:
        raise ValueError("Training provenance changed")
    encoded = examples(rows)
    batch, steps, seed = config["batch"], config["steps"], config["seed"]
    order = shuffled_indices(len(encoded), batch * steps, seed)
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    ids, masks, menus, targets = packed(encoded, tokenizer)
    letters = torch.tensor(token_ids(tokenizer), device=device)
    original = AutoModelForCausalLM.from_pretrained(
        str(base), local_files_only=True, torch_dtype=torch.float32)
    model = get_peft_model(original, LoraConfig(task_type="CAUSAL_LM", **PROTOCOL["lora"]))
    model.to(device).train()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = PROTOCOL["optimizer"]
    optimizer = torch.optim.AdamW(params, lr=opt["max_lr"], weight_decay=opt["weight_decay"],
                                  foreach=False)
    warmup = round(steps * opt["warmup_fraction"])
    log, recent, sampled = [], [], []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        ratio = (step / warmup if step <= warmup else
                 .5 * (1 + math.cos(math.pi * (step - 1 - warmup) / (steps - warmup))))
        optimizer.param_groups[0]["lr"] = opt["max_lr"] * ratio
        selected = order[(step - 1) * batch:step * batch]
        train_ids, attention, legal, good = (
            x[selected].to(device) for x in (ids, masks, menus, targets))
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=train_ids, attention_mask=attention,
                       position_ids=(attention.cumsum(-1) - 1).clamp(min=0),
                       use_cache=False, logits_to_keep=1).logits[:, -1]
        value = loss(logits.index_select(-1, letters), legal, good)
        if not math.isfinite(value.item()):
            raise RuntimeError(f"Non-finite loss on step {step}")
        recent.append(value.item())
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, opt["clip"], error_if_nonfinite=True)
        optimizer.step()
        if device == "mps":
            sampled.append(torch.mps.driver_allocated_memory())
            if step % 25 == 0:
                torch.mps.empty_cache()
        if step % 50 == 0 or step in (1, steps):
            record = {"step": step, "mean_since_previous": sum(recent) / len(recent),
                      "lr": optimizer.param_groups[0]["lr"]}
            recent.clear()
            log.append(record)
            print(name, record, "driver bytes", max(sampled, default=0), flush=True)
    adapter = folder / "adapter"
    model.save_pretrained(str(adapter), safe_serialization=True)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    cfg.update(base_model_name_or_path=PROTOCOL["base"], revision=PROTOCOL["revision"])
    cfg["target_modules"] = sorted(cfg["target_modules"])
    write_json(adapter / "adapter_config.json", cfg)
    source = [CONFIG, Path(__file__).resolve(),
              *(ROOT / "src/toolshift" / n for n in ("compact.py", "compact_data.py"))]
    write_json(folder / "training.json", {
        "arm": name, "config": config, "device": device, "dtype": "float32",
        "sources_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source},
        "base_revision": PROTOCOL["revision"], "data_sha256": sha(path),
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p)
                     for p in ("torch", "transformers", "peft", "accelerate")},
        "trainable_parameters": sum(p.numel() for p in params),
        "rows": len(rows), "groups": len({r["group_id"] for r in rows}),
        "unique_prompts": len(set(encoded)), "exposures": len(order),
        "distinct_exposed_prompts": len({encoded[i][0] for i in order}),
        "order_sha256": digest(order), "token_ids": token_ids(tokenizer),
        "padded_length": ids.shape[-1], "sampled_max_driver_bytes_after_steps": max(sampled, default=None),
        "training_and_export_seconds": time.perf_counter() - started, "log": log,
        "adapter_sha256": {n: sha(adapter / n)
                           for n in ("adapter_config.json", "adapter_model.safetensors")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--arm", choices=PROTOCOL["arms"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/compact")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.model_dir is None:
        parser.error("Specify a local --model-dir")
    else:
        fit(args.arm, args.model_dir, args.device, args.output)
