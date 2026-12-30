# ToolShift

**简体中文** · [English](README.en.md)

**在线演示**　[比较两种写入](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift.html) · [用 8 点预算查清参数](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift-routing.html) · [全部项目](https://1766421040-ux.github.io/1766421040-ux/#projects)

ToolShift 用本地 SQLite 沙盒测试智能体调用工具时的两类错误。接口参数没变，价格单位却从美分变成美元，智能体能否在预算内查清楚？如果已经查过，提交前又有人改了数据，服务能否识别哪些参数仍然有效？每个字段一经写入就会锁定。评测会检查数据库终态和每次写入的依据。

![同一件商品在提交前多了 blue 标签。左侧用旧参数写入，右侧拒绝过时的计划，重读标签后再提交。](docs/preview.png)

[离线回放](https://raw.githubusercontent.com/1766421040-ux/toolshift/main/experiments/live/demo.html)包含 10 个场景。保存为 `demo.html` 后用浏览器打开。试着调低读取预算，逐步比较两种策略的参数、读取次数和 SQLite 最终写入的内容。

## 先复现一次丢失更新

在仓库根目录运行以下命令。下文的 `scripts/` 复算命令只需 Python 3.9 及以上版本的标准库，无需下载模型。

```sh
python3 scripts/check_live.py --case 2 16
```

目标是把商品定价为 147 美元，加入 `spring` 和 `summer`，保留提交时的其他标签。查证时只有 `verified`，提交前另一人加了 `blue`。工具使用**替换**语义。

- `blind` 把价格和标签放在同一事务里提交。两项写入都成功，旧名单却覆盖了 `blue`，评测输出 `wrong lost`。
- `effect` 在事务里先检查旧参数是否仍然适用。第一次拒绝时只返回最新标签，客户端重建名单，第二次提交得到 14,700 美分和四个标签，输出 `done`。初次查证用了三个读数，重读标签花了一个。

把命令换成 `python3 scripts/check_live.py --case 0 16 --reads 3 --rounds 1`，同样新增 `blue`，接口改为**追加**。这次只需传两个季节标签，旧参数可以直接提交。在命令末尾加上 `--policy fields`，要求整个标签集合相同的策略会拒绝这笔正确写入。

## 怎样判断旧参数还能不能用

设查证时的标签为 $T$，提交前的标签为 $U$，待添加的标签为 $A$。目标是得到 $U\cup A$，每个标签只出现一次。价格单位和更新方式保持不变时，工具的写法决定了要核对哪部分数据。

| 写法 | 按旧快照生成的参数 | 旧参数仍然有效的条件 |
| --- | --- | --- |
| 追加 | $A\setminus T$ | $T\cap A=U\cap A$，请求中的标签没有被别人添加或删除 |
| 替换 | $T\cup A$ | $T\setminus A=U\setminus A$，请求以外的标签没有变 |

价格单位或更新方式变了，服务拒绝旧计划，按**新写法**决定要重读哪些值。所有请求显式指定 `scope=current`，所以默认作用范围变化不会波及其他商品。检查、写入和字段锁定在同一个 SQLite 事务内完成。

[动态实验](experiments/live/README.md)枚举 32 种初态与 32 种变化组合，包含没有变化的情形。每种方法都在相同的 1,024 对状态上运行。下表给每组最多四个读数、两轮提交。一次读数指返回给客户端的一个字段值，整个标签列表计一个。版本号免费，服务内部检查不计费。

| 条件与刷新方式 | 整单完成 | 错写 | 只写了一项 | 两项都没写 | 拒绝次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无条件整单提交 `blind` | 128 | 896 | 0 | 0 | 0 |
| 分开校验并提交两个字段 `split` | 512 | 0 | 128 | 384 | 896 |
| 核对完整字段，重读变化字段 `fields` | 384 | 0 | 0 | 640 | 960 |
| 全局版本号，按动作刷新 `epoch_effect` | 512 | 0 | 0 | 512 | 992 |
| 按动作核对并刷新 `effect` | 512 | 0 | 0 | 512 | 896 |

与 `fields` 逐例比较，`effect` 多完成 128 组，没有反向退化。这一比较同时改变了提交条件和刷新方式。把刷新方式固定后，`epoch_effect` 和 `effect` 都完成 512 组，读数合计同为 3,456。按动作核对少了 96 次拒绝。在三个读数、一轮提交的条件下，两者分别完成 32 组和 128 组。

该结论限于[实验协议](experiments/live/protocol.md)。外部变化只可能发生在首次查证与首次提交之间，之后环境固定。工具契约和商品数据归同一服务管理，初始和变更后的名单均含请求外的 `verified`。条件只验证[本项目编译器](src/toolshift/live.py)生成的计划是否过时，无法发现任意模型自行算错的参数。跨服务原子性、线上冲突频率和延迟均未评测。

如果维护的是已有工具的适配器，可以用这批场景做回归测试。先固定查询时的快照和原始参数，再分别改变单位、更新方式或一项标签，检查哪些请求被拒绝、哪些正确写入、重试时是否读到了必要信息。若能直接改造服务端接口，也值得先评估统一价格单位并提供“补齐标签”操作。

```sh
python3 scripts/check_live.py
python3 scripts/export_live.py
```

第一条重跑 9 种策略、5 档预算下的 46,080 个回合，比对[逐例记录](experiments/live/cases.csv)与[汇总](experiments/live/summary.json)，再用原沙盒独立执行 8,192 份参数，核对提交条件。第二条重跑回放中的 450 种配置并检查 HTML 与记录一致。[复算实现](src/toolshift/live_benchmark.py)和[事务与反例测试](tests/test_live.py)可单独检查。

## 智能体写入前掌握了哪些证据

原沙盒的出行、商品和日程任务在**单个回合内保持版本不变**。智能体知道候选版本、动作菜单和查询成本，看不到当前选中的版本。它需要决定先查什么、何时可以写入，以及预算不足时是否暂停。

```sh
python3 scripts/verify_compact.py --case 151375bb41561b378d43dbc5
python3 scripts/export_compact.py --output runs/compact.html
```

第一条用已保存的模型决策重新执行四条轨迹。第二条将更多案例导出到新的 `runs/compact.html` 文件。仍以 147 美元的商品为例，旧模型沿用美分和追加写法，工具两次都返回 `"ok": true`。

| 回放中的策略 | SQLite 终价（美分） | 原有的 `verified` |
| --- | ---: | --- |
| 旧模型 `original_full_json` | 1,470,000 | 丢失 |
| 紧凑模型 `crossed800` | 14,700 | 保留 |
| 静态规则 `static` | 14,700 | 保留 |

`crossed800` 查到 `dollars` 后把价格参数改为 `147`，查到 `replace` 后把旧标签和两个新标签一起传回。遮住回执后，同一模型连续查了四次单位，随后暂停。`static` 先写价格，`crossed800` 先写标签，两种顺序都正确。因此评测分两步。

1. **实际成功 `success`** 要求两个字段都已提交，终值正确，其他记录和已有内容受到保护。
2. **稳健成功 `robust_success`** 还要求每次写入都有依据。评测器取当时尚未排除的所有版本，检查执行该动作后，是否仍存在一套能在剩余预算内应对所有这些版本的策略。它只审计实际走过的路径。猜中和暂停均不计为稳健成功。

[环境和策略接口](docs/architecture.md) · [判分与有限规划器](docs/oracle_semantics.md) · [逐步回放截图](docs/figures/compact-replay.png)

### 模型是否用到了查询结果

[历史测试](experiments/compact/)有 13 个任务组、51 个合成回合，其中 6 个无法获得充分证据。查询次数包含失败和暂停的回合。

| 策略 | 实际成功 | 稳健成功 | 破坏保护约束的回合 | 查询次数 |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M LoRA，完整 JSON，200 步 | 23 | 8 | 15 | 0 |
| 紧凑状态与单词元动作，800 步，种子 17 | 45 | 45 | 0 | 60 |
| 同一模型，遮住回执 | 9 | 9 | 0 | 144 |
| 静态规则 | 45 | 45 | 0 | 60 |

紧凑版同时改变了输入、监督数据和训练量，无法把收益单独归给某项。种子 17、29、43 在历史测试中都稳健完成 45 个。换到 108 个单位和更新方式同时未知、预算和默认范围也有变化的回合，三个种子分别只完成 **24、36、60** 个，静态规则完成全部 60 个可行回合。

每次写入都能指定当前记录，默认范围不会影响正确参数。在[冻结权重的输入实验](experiments/compact/scope/)中，把提示里的默认范围统一写成两种可能值 `[all, current]`，种子 17 从完成 24 个变成 60 个，查询数也从 72 增至 144。调用前再检查最低查证成本，完成数仍为 60，查询减到 120 次，与静态规则持平。

[高预算实验](experiments/routing/README.md)给出了一个反例。另取 48 个回合，预算设为 100，种子 29 原本完成 40 个，放宽范围后只剩 32 个。在此基础上把模型看见的预算限制为最贵单次查询的费用 3，48 个全部完成。沙盒仍按真实预算扣费。这里的任务无需为后续操作预留更高的查询费用。

```sh
python3 scripts/verify_compact.py
python3 scripts/check_budget.py
python3 scripts/check_budget.py --full
```

这些命令复查保存的决策。最后一条覆盖[首版全部 1,258 个测试回合](experiments/routing/cli.json)。加入预算检查和输入处理的种子 17 模型稳健完成 1,110 个，查询 1,480 次，没有越界写入，与静态规则持平。各批数据有重叠，回合数不能相加。

## 当一次查询能排除多个版本

[首版全量对照](docs/results.md)中，单位和更新方式可以分别查询。精确规划器与静态规则平均查询成本都是 1.1765，完整读取工具契约的成本为 3。前两者平均调用 1.1765 次，完整读取只需 1 次。成本单位和调用次数衡量的是两件事。

[耦合查询实验](docs/diagnostic_graph.md)允许一次低价查询排除整批版本，改变下一步值得查什么。[四版本手算例子](docs/scope_and_next_gate.md)解释如何选择第一条查询。

```sh
python3 scripts/route_benchmark.py --case 24 32 --surcharge 10 --budget 8 --row 2
python3 scripts/route_benchmark.py
```

第一条命令重现[日程回放](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift-routing.html)的样例 02，也可[下载离线页](experiments/routing/demo.html?raw=1)查看。`fit17` 选出的查询树最贵分支要花 9，预算为 8 时只好暂停。把预算改为 9，这一行实际只花 3。策略事前看不到执行器选中哪一行，需要为所有候选版本留足预算。`proved` 继续搜索并排除无法改进的分支，找到最坏成本为 8 的方案。

第二条重新拟合排序参数，复算[整组对照](experiments/routing/)，逐版本在 SQLite 中验证写入。在出行和商品任务上拟合，在 144 张日程查询图上测试，每图含 12 至 24 个候选版本。原价下，贪心策略有 77 张图达到最优，拟合排序和固定成本上界排序均达到 144 张。只把完整查询涨价 10 个单位，种子 17 的拟合排序和固定上界均降到 142 张。两项对照中，学习都没有超过固定规则。

## 在本机运行沙盒

```sh
git clone https://github.com/1766421040-ux/toolshift.git
cd toolshift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
toolshift serve --port 8765
```

打开 <http://127.0.0.1:8765>。选择 `catalog`、`mixed` 和版本 `7`，分别运行 `legacy` 和 `static`。服务只监听本机，每次运行都新建数据库。这里演示回合内版本固定的任务，动态提交请打开页面顶部的单文件回放。

按 Ctrl+C 停止服务后，可以生成一小批任务，用静态规则建立对照，再换成自己的策略。下面用 3 个种子生成 68 个测试回合，其中 60 个稳健完成，8 个暂停。

```sh
toolshift generate --seeds 3 --output data/generated/demo
toolshift evaluate --episodes data/generated/demo/episodes.jsonl \
  --policy static --split test --output runs/demo-static
toolshift report runs/demo-static/summary.json --output runs/demo-report.html
python -m unittest discover -s tests
```

## 数据、训练与许可

- [数据生成与分组](docs/data_card.md)和[实验协议](docs/research_protocol.md)说明语义去重、留出范围与评测单位。
- [首版训练说明](docs/training.md)和[模型卡](artifacts/smollm2-135m-lora/)保留完整 JSON 路径。紧凑模型另有[训练配置](configs/compact.json)和[适配器](experiments/compact/crossed800/adapter/)。
- [研究记录](research-log.md)和[早期复现检查](provenance/publication_validation.json)记录各自的版本与环境。

代码与自建合成数据生成器采用 [MIT 许可证](LICENSE)。模型权重沿用各自的许可。[来源与许可说明](docs/reference_audit.md)列出了 ToolSandbox、AppWorld、AgentGym 等工作的借鉴范围。这里使用自建任务和数据库，结果只覆盖公开候选版本中的受控变化。
