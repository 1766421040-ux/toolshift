"""Create an offline viewer from rerun SQLite examples and the paired ledger."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toolshift.live import METHODS
from toolshift.live_benchmark import LIMITS, OUTCOMES, trial, version

HERE = ROOT / "experiments/live"

SCENES = [
    (2, 16, "替换时，别人刚加了 blue", "blind", "4/2",
     "只把查到的旧标签和新标签一起传回去，会覆盖刚加入的 blue。整单一起写也挡不住这次覆盖。"),
    (0, 16, "追加时，同样多了 blue", "fields", "3/1",
     "改为追加，旧参数只包含 spring 和 summer。blue 不影响本次追加，核对完整标签集合却会拒绝。"),
    (0, 8, "别人先加了 spring", "skip_tags", "4/2",
     "写法仍是追加。若只核对单位和写法，spring 会重复一次。重新读取标签后只需追加 summer。"),
    (18, 16, "别人撤下了 blue", "blind", "4/2",
     "替换时沿用旧名单，会把撤掉的 blue 加回来。这里要求保留提交前的其他标签，不能复活旧标签。"),
    (0, 18, "写法切换，同时多了 blue", "old_mode", "5/2",
     "追加改为替换后，需要知道请求外的标签。若仍按旧写法决定重读哪些值，会漏读 blue，再提交一次依旧被拒。"),
    (0, 1, "价格输入从美分改成美元", "blind", "4/2",
     "相同的数值参数 14700 现在会被解释为 14700 美元。新计划把参数改为 147，账本才是 14700 美分。"),
    (0, 4, "只改默认作用范围", "epoch_effect", "3/2",
     "每个请求都写明只改当前商品。全局版本条件会多拒绝一次；允许免费换回执后再试，两种做法都能完成。"),
    (2, 16, "分开写，读数只够首次查证", "split", "3/2",
     "分开校验会先锁定价格，再拒绝过时的标签参数。读数不足以重查标签时，只有价格被改动。"),
    (0, 31, "五项条件同时变化", "old_mode", "6/2",
     "单位、写法和作用范围均有变化，请求内外的标签也都变了。三项读数都要刷新，完整刷新在本例中同样有效。"),
    (0, 0, "没有任何变化", "epoch_all", "3/1",
     "没有变更时，应当一次通过。用这一例检查额外核对是否平白增加了返回给客户端的读数。"),
]


def payload():
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    csv_text = (HERE / "cases.csv").read_text(encoding="utf-8")
    for key, file in (("cases", csv_text), ("protocol", (HERE / "protocol.md").read_text(encoding="utf-8"))):
        if hashlib.sha256(file.encode()).hexdigest() != summary[key + "_sha256"]:
            raise ValueError(f"{key} changed since the recorded run")
    rows = csv.DictReader(io.StringIO(csv_text))
    if tuple(rows.fieldnames[4:]) != METHODS:
        raise ValueError("Strategy list changed.")
    ledger = {}
    totals = {(r, t, m): Counter() for r, t in LIMITS for m in METHODS}
    for row in rows:
        start, mask, reads, rounds = key = tuple(int(row[col]) for col in ("start", "mask", "reads", "rounds"))
        if (key in ledger or (reads, rounds) not in LIMITS or
                not (0 <= start < 32 and 0 <= mask < 32)):
            raise ValueError("Invalid pair or duplicate in CSV.")
        ledger[key] = row
        for m in METHODS:
            outcome, cost, attempts, rejected = row[m].split("|")
            if outcome not in OUTCOMES:
                raise ValueError(outcome)
            actual = totals[reads, rounds, m]
            actual[outcome] += 1
            actual.update(reads=int(cost), attempts=int(attempts), rejected=int(rejected))
            done = row["effect"].split("|")[0] == "done"
            actual["effect_gains"] += int(done and outcome != "done")
            actual["effect_losses"] += int(not done and outcome == "done")
    if len(ledger) != 1024 * len(LIMITS) or len(ledger)*len(METHODS) != summary["trials"]:
        raise ValueError("Incomplete coverage.")
    for (r, t, m), total in totals.items():
        if dict(+total) != dict(+Counter(summary["limits"][f"{r}/{t}"][m])):
            raise ValueError(f"Changed totals for {r}/{t}/{m}")
    scenes = []
    for start, mask, title, left, budget, note in SCENES:
        frames = []
        for i in (start, start ^ mask):
            v = version(i)
            frames.append(dict(factor=v.factor, mode=v.mode, tags=sorted(v.tags), scope=v.default_scope))
        trials = {}
        for reads, rounds in LIMITS:
            found = {}
            for m in METHODS:
                sample = trial(start, mask, m, reads, rounds)
                cell = "|".join(str(sample[k]) for k in ("outcome", "reads", "attempts", "rejected"))
                if cell != ledger[start, mask, reads, rounds][m]:
                    raise ValueError("Recorded outcome differs from fresh SQL.")
                found[m] = sample
            trials[f"{reads}/{rounds}"] = found
        scenes.append(dict(start=start, mask=mask, title=title, left=left,
                           budget=budget, note=note, frames=frames, trials=trials))
    return {"summary": summary, "methods": METHODS, "scenes": scenes}


def render():
    template = (HERE / "template.html").read_text(encoding="utf-8")
    data = json.dumps(payload(), ensure_ascii=False, separators=(",", ":"))
    return template.replace("__LIVE_DATA__", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = render()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(result)
    elif (HERE / "demo.html").read_text(encoding="utf-8") != result:
        raise SystemExit("Viewer differs from recomputed data or source.")
    print("Checked paired CSV, totals, and fresh SQLite runs for all example controls.")
