# ToolShift

把商品价格改成 147 美元，再补上两个季节标签。旧版工具接收美分，标签默认追加。
新版接收美元，标签默认替换。请求格式没有变，两次写入都返回了 `"ok": true`。

| 读 SQLite 终态 | 价格（美分） | 原有的 `verified` 标签 |
| --- | ---: | --- |
| 任务要求 | 14,700 | 保留 |
| 沿用旧参数 | 1,470,000 | 丢失 |
| 查过单位和更新方式再写 | 14,700 | 保留 |

在 ToolShift 的沙盒里，每个字段只能提交一次。Agent 知道接口可能发生哪些变化，也知道每项查询的成本，但看不见当前版本。它得先判断哪些参数可以直接填，哪些还需要查证。

ToolShift is a SQLite testbed for agents using tools whose behavior can change without a schema change. It checks the final database and the evidence available at each write.

## 回放这笔写入

在仓库根目录运行，Python 3.9+ 的标准库即可。第一条命令打印四条轨迹，第二条把更多案例导出到 `runs/compact.html`。两条命令都读取已保存的模型输出。

```sh
python3 scripts/verify_compact.py --case 151375bb41561b378d43dbc5
python3 scripts/export_compact.py --output runs/compact.html
```

看 `crossed800` 的前两次查询。`inspect_units` 返回 `dollars`，所以它提交 `147`。`inspect_update_mode` 返回 `replace`，所以它把旧标签和两个新标签一起提交。遮住查询结果后，同一模型把单位查了四遍，随后暂停。

`static` 先写价格，`crossed800` 先写标签。两笔写入互不影响，按动作序列逐字判分会错判其中一种。评测器因此分两次检查。

1. **实际成功 `success`** 要求目标字段都已提交，值正确，其他记录和已有内容受到保护。
2. **稳健成功 `robust_success`** 还要求每次写入都有依据。评测器列出当时还没有排除的版本，检查写完以后是否仍有一套策略，能在剩余预算内应对所有这些版本。这个条件只审计走过的路径。暂停和恰好猜中都不计入稳健成功。

[判分与有限规划器](docs/oracle_semantics.md) · [逐步回放截图](docs/figures/compact-replay.png) · [环境与策略能看到什么](docs/architecture.md)

## 模型在什么时候会查证

这 51 个合成回合来自 13 个任务组，其中 6 个回合无法拿到充分证据。下表的查询次数包括失败回合。

| 策略 | 实际成功 | 稳健成功 | 破坏保护约束 | 查询次数 |
| --- | ---: | ---: | ---: | ---: |
| 首版 SmolLM2-135M LoRA，完整 JSON，200 步 | 23 | 8 | 15 | 0 |
| 紧凑状态和单词元动作，800 步，种子 17 | 45 | 45 | 0 | 60 |
| 同一模型，遮住回执 | 9 | 9 | 0 | 144 |
| 静态规则 | 45 | 45 | 0 | 60 |

紧凑版同时改了输入、监督数据和训练量。把种子换成 29 或 43，历史任务的稳健成功数仍是 45。换成单位和更新方式同时未知、预算及默认作用范围也有变化的 108 个回合，三个种子分别只完成了 **24、36、60** 个。静态规则完成了全部 60 个可行回合。

每次写入都可以指定 `scope=current`，原本无需知道工具的默认范围。但把提示中的默认范围统一写成两种可能值 `[all, current]`，种子 17 就从完成 24 个变成 60 个，查询数也从 72 增至 144。部分查询花在了预算根本不够的回合。调用模型前先检查最低查证成本，仍然完成 60 个，查询减到 120 次，与静态规则持平。

这项改动也有反例。另取 48 个任务，把预算设为 100，种子 29 直接完成 40 个，放宽范围后只剩 32 个。在此基础上把模型看到的剩余预算限制在最贵单次查询的价格 3，48 个全部完成。沙盒仍按真实预算扣费。这是固定权重后的输入实验。

```sh
python3 scripts/verify_compact.py
python3 scripts/check_budget.py
python3 scripts/check_budget.py --full
```

最后一条命令用已保存的决策复查[首版全部 1,258 个测试回合](experiments/routing/cli.json)。加入预算检查和输入处理的种子 17 模型稳健完成 1,110 个，查询 1,480 次，没有越界写入。结果与静态规则相同。这些测试和前面的历史回合有重叠，样本数不能相加。

[紧凑模型的训练和失败案例](experiments/compact/) · [更换默认范围的配对实验](experiments/compact/scope/) · [预算与排序实验](experiments/routing/README.md) · [适配器](experiments/compact/crossed800/adapter/)

## 自己运行一轮沙盒

```sh
git clone https://github.com/1766421040-ux/toolshift.git
cd toolshift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
toolshift serve --port 8765
```

打开 <http://127.0.0.1:8765>，在 `catalog` 下选择 `mixed` 和版本 `7`，分别运行 `legacy` 和 `static`。服务只监听本机。界面每次新建数据库，适合单独改变版本，观察同一策略的写入结果。

按 Ctrl+C 停掉服务后，可以生成一批任务，测试自己的策略。下面用 `static` 生成可供对比的报告。

```sh
toolshift generate --seeds 3 --output data/generated/demo
toolshift evaluate --episodes data/generated/demo/episodes.jsonl \
  --policy static --split test --output runs/demo-static
toolshift report runs/demo-static/summary.json --output runs/demo-report.html
python -m unittest discover -s tests
```

## 为什么还需要另一套查询任务

首版的出行、商品和日程任务共用两种写入机制。单位和更新方式可以分别查询，显式指定范围就能绕过默认值变化。
[首版全量对照](docs/results.md)里，精确规划器也只能追平静态规则。两者平均查询成本都是 1.1765，一次读取全部契约则要花 3 个成本单位。分开查更便宜，平均调用次数却从 1 增至 1.1765。

[耦合查询实验](docs/diagnostic_graph.md)改变了这条前提。一次低价查询可能排除整批版本，从而改变下一步值得查什么。[四个版本的手算例子](docs/scope_and_next_gate.md)展示了如何选第一条查询。

在出行和商品任务上拟合一个查询排序参数，再用 144 张日程查询图测试。每图包含 12 至 24 个候选版本，以所有版本中最贵的完成路径来比较。原价下，贪心策略有 77 张图达到最优，拟合排序和直接按成本上界排序均达到 144 张。只把完整查询涨价 10 个单位，种子 17 的拟合排序和固定上界都降到 142 张。两项对照里，学习都没超过固定规则。

```sh
python3 scripts/route_benchmark.py --case 24 32 --surcharge 10 --budget 8 --row 2
python3 scripts/route_benchmark.py
```

第一条命令对应[离线回放](experiments/routing/demo.html?raw=1)里的第 02 行。`fit17` 的方案最坏要花 9，预算只有 8，于是暂停。把预算改成 9 再跑，这条路径实际只花了 3。策略事前看不到执行器选的是哪一行，不能赌自己会走这条便宜的路径。`proved` 继续搜索并排除无法改进的分支，找到最坏成本为 8 的方案。第二条命令复算[整组对照](experiments/routing/)，逐版本在 SQLite 中验证写入。

- [数据生成与分组](docs/data_card.md)和[实验协议](docs/research_protocol.md)给出语义去重、留出范围与评测单位。
- [首版训练说明](docs/training.md)和[模型卡](artifacts/smollm2-135m-lora/)保留完整 JSON 训练和评测路径。紧凑版使用[另一份配置](configs/compact.json)。
- [研究记录](research-log.md)和[复现检查](provenance/publication_validation.json)记录早期版本与验证环境。

代码与自建合成数据生成器采用 MIT。任务与数据库独立编写，候选版本在实验前公开给策略。结果限于这些受控变化。[来源与许可](docs/reference_audit.md)列出 ToolSandbox、AppWorld、AgentGym 等项目的借鉴范围。模型权重遵循各自的许可证。
