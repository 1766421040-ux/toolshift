"""Regenerate the paired SQL experiment or print one rejected and repaired plan."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolshift.live import METHODS, TARGET
from toolshift.live_benchmark import compare, sql_audit, trial, version

EVIDENCE = ROOT / "experiments/live"


def run(output=None):
    report, cases = compare()
    data = io.StringIO()
    csv.writer(data, lineterminator="\n").writerows(cases)
    ledger = data.getvalue()
    summary = {"weighting": "equal count per enumerated state pair", "schedules": 1024,
               "trials": (len(cases)-1) * len(METHODS), "limits": report,
               "audit": sql_audit(),
               "cases_sha256": hashlib.sha256(ledger.encode()).hexdigest(),
               "protocol_sha256": hashlib.sha256(
                   (EVIDENCE / "protocol.md").read_text(encoding="utf-8").encode()).hexdigest()}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        (output / "cases.csv").write_bytes(ledger.encode())
        (output / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    else:
        if (summary != json.loads((EVIDENCE / "summary.json").read_text(encoding="utf-8"))
                or ledger != (EVIDENCE / "cases.csv").read_text(encoding="utf-8")):
            raise SystemExit("Computed paired ledger or totals differ from the recorded experiment.")
        print("逐例记录与汇总一致。")
    print("SQLite 回合", summary["trials"], "独立验证", summary["audit"])
    print("完成数（每档1024组）与预算 4/2 下的总冲突次数")
    print(f"{'method':16}", " ".join(f"{k:>5}" for k in report), "conflicts")
    for method in METHODS:
        print(f"{method:16}", " ".join(f"{r[method]['done']:5d}" for r in report.values()),
              report["4/2"][method]["rejected"])


def example(start, mask, reads, rounds, policy, raw):
    names = [policy] if policy else ["blind", "split", "epoch_delta", "epoch_effect", "effect"]
    results = {k: trial(start, mask, k, reads, rounds) for k in names}
    if raw:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    for label, v in [("查证时", version(start)), ("提交时", version(start ^ mask))]:
        print(label, f"每个输入单位折合 {v.factor} 美分，{v.mode}，默认 {v.default_scope}，标签",
              sorted(v.tags))
    print("目标价格 14700 美分，在提交时的标签上加入 spring 和 summer。")
    print("读数上限", reads, "轮次上限", rounds, "初始读数 3")
    for name, result in results.items():
        print("\n" + name)
        for op in result["trace"]:
            args = []
            if op["value"] is not None:
                args.append(f"价格参数 {op['value']}")
            if op["items"] is not None:
                args.append(f"标签参数 {op['items']}")
            detail = {"committed": "提交成功", "read_limit": "拒绝，读数不足",
                      "round_limit": "拒绝，轮次已用完", "conflict": "拒绝，重新生成计划"}[op["status"]]
            if op["status"] == "conflict":
                detail += "，刷新 " + (", ".join(op["fields"]) or "版本号")
            print(f"  第 {op['round']} 轮", "，".join(args), "→", detail, "累计读数", op["spent"])
        row = result["records"][TARGET]
        print("  SQLite 终态", row["cents"], "美分，标签", row["tags"],
              "，判定", result["outcome"], *result["issues"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", nargs=2, type=int, metavar=("START", "MASK"))
    group.add_argument("--output", type=Path, help="A fresh directory, never overwritten")
    parser.add_argument("--reads", type=int, default=4)
    parser.add_argument("--rounds", type=int, choices=[1, 2], default=2)
    parser.add_argument("--policy", choices=METHODS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.case:
        example(*args.case, args.reads, args.rounds, args.policy, args.json)
    else:
        run(args.output)
