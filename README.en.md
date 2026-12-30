# ToolShift

[简体中文](README.md) · **English**

**Demos in Chinese** · [Compare two writes](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift.html) · [Plan queries on a budget of 8](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift-routing.html) · [All projects](https://1766421040-ux.github.io/1766421040-ux/?lang=en#projects)

ToolShift is a local SQLite testbed for agents that use tools whose behavior can change without a schema change. Can an agent find out whether a price is in cents or dollars before it runs out of budget? If someone edits the record after the agent reads it, can the service tell whether the proposed write is still valid? Each accepted write locks its field. The evaluator checks the final database and the evidence available at each write.

![An external edit adds blue. The unguarded write loses that tag. The guarded write refreshes the list and commits on the second attempt.](docs/preview.png)

The [offline replay](https://raw.githubusercontent.com/1766421040-ux/toolshift/main/experiments/live/demo.html) contains ten scenarios. Save it as `demo.html` and open it in a browser. Change the read budget and compare the arguments, read counts and final SQLite rows for both policies.

## Reproduce a lost update

Run this from the repository root. All verification commands under `scripts/` on this page use the Python 3.9+ standard library. They require no model downloads.

```sh
python3 scripts/check_live.py --case 2 16
```

Set the price to 147 dollars, add `spring` and `summer`, and preserve all other tags present at commit time. The agent originally saw only `verified`. Another writer adds `blue` before submission. The tool **replaces** the tag list.

- `blind` commits both writes in one transaction. Both succeed, but the stale list overwrites `blue`. The evaluator reports `wrong lost`.
- `effect` checks the proposal inside the transaction. The first attempt is rejected and returns just the updated tags. The client rebuilds the list and commits 14,700 cents and all four tags on the second attempt. The evaluator reports `done`. The initial snapshot cost three reads and the refresh cost one.

Run `python3 scripts/check_live.py --case 0 16 --reads 3 --rounds 1` to keep the same external edit and switch the tool to **append**. The original payload contains only the two seasonal tags, so the first attempt can succeed. Add `--policy fields` to see the full-list comparison reject this valid write.

## When can an old proposal still be used?

Let $T$ be the tags observed at the first read, $U$ the tags just before commit, and $A$ the requested additions. The target is $U\cup A$, with each tag present exactly once. If the price unit and update mode stay fixed, the mode determines which tags matter.

| Mode | Payload compiled from the old snapshot | Condition for reusing the payload |
| --- | --- | --- |
| Append | $A\setminus T$ | $T\cap A=U\cap A$ holds when membership of the requested tags is unchanged |
| Replace | $T\cup A$ | $T\setminus A=U\setminus A$ holds when the other tags are unchanged |

When the price unit or update mode changes, the service rejects the old plan. The **new** mode determines what to refresh. Each request specifies `scope=current`, so a change to the default scope cannot affect other products. The check, both writes and both field locks share one SQLite transaction.

The [live experiment](experiments/live/README.md) crosses 32 starting states with 32 change masks, including no change. Each policy faces the same 1,024 ordered pairs. The table allows four reads and two submission rounds per pair. One read is one field value returned to the client. A whole tag list counts as one value. The revision number and internal server checks are free.

| Check and refresh policy | Complete | Incorrect | Partial | No writes | Rejections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unconditional transaction `blind` | 128 | 896 | 0 | 0 | 0 |
| Check and commit each field separately `split` | 512 | 0 | 128 | 384 | 896 |
| Compare full fields and refresh changed fields `fields` | 384 | 0 | 0 | 640 | 960 |
| Global revision with action-specific refresh `epoch_effect` | 512 | 0 | 0 | 512 | 992 |
| Action-specific check and refresh `effect` | 512 | 0 | 0 | 512 | 896 |

Compared pair by pair with `fields`, `effect` completes 128 additional cases and loses none. Both the check and the refresh rule changed in that comparison. Holding the refresh rule fixed, `epoch_effect` and `effect` each complete 512 cases and return 3,456 field values in total. The action-specific check avoids 96 rejections. With three reads and one submission round, the two policies complete 32 and 128 cases respectively.

The [protocol](experiments/live/protocol.md) allows an external change only between the initial read and the first submission. One service controls both tool metadata and product data. The initial and externally edited lists always contain `verified`, a tag outside the request. The predicate checks whether a plan from the [trusted compiler](src/toolshift/live.py) has gone stale. A model that calculates the wrong price can still pass a freshness check. This experiment does not measure cross-service atomicity, production conflict rates or latency.

For regression testing a tool adapter, hold the original snapshot and arguments fixed. Change the unit, the update mode or one tag, then check which requests were rejected, which writes were correct and whether a retry received enough information. If you control the service API, first consider exposing a single price unit and an operation that adds only missing tags.

```sh
python3 scripts/check_live.py
python3 scripts/export_live.py
```

The first command reruns 46,080 episodes across nine methods and five budgets, compares the [paired ledger](experiments/live/cases.csv) and [totals](experiments/live/summary.json), and independently executes 8,192 proposals in the original sandbox to check the predicate. The second reruns all 450 viewer configurations and checks the generated HTML. See the [benchmark code](src/toolshift/live_benchmark.py) and [transaction and counterexample tests](tests/test_live.py).

## What did the agent know before writing?

In the original travel, catalog and calendar tasks, **the tool version stays fixed throughout an episode**. The agent knows the candidate versions, available actions and query costs. Only the chosen version is hidden. It has to decide what to inspect, when to write and when to pause.

```sh
python3 scripts/verify_compact.py --case 151375bb41561b378d43dbc5
python3 scripts/export_compact.py --output runs/compact.html
```

The first command replays four recorded trajectories. The second exports more cases to a new `runs/compact.html` file. In this 147-dollar example, the original model assumes cents and append semantics. Both tools return `"ok": true`.

| Replayed policy | Final price in SQLite, cents | Existing `verified` tag |
| --- | ---: | --- |
| Original model `original_full_json` | 1,470,000 | Lost |
| Compact model `crossed800` | 14,700 | Preserved |
| Rule-based policy `static` | 14,700 | Preserved |

`crossed800` observes `dollars` and passes `147`. It observes `replace` and sends the old tag along with both new ones. With query results masked, the same model checks the unit four times and pauses. The rule writes the price first and the model writes the tags first. Both orders work, so the evaluator checks two things.

1. **Actual success** (`success`) requires both fields to be committed with correct values while protecting existing content and other records.
2. **Robust success** (`robust_success`) also requires evidence for each write. Given every version still consistent with the observations, the evaluator checks whether a strategy exists after that action that can finish within the remaining budget for all those versions. The audit covers the path actually taken. A lucky guess or a pause earns no robust success.

[Environment and policy interfaces](docs/architecture.md) · [Scoring and finite planner](docs/oracle_semantics.md) · [Replay screenshot](docs/figures/compact-replay.png)

### Does the model use the query results?

The [historical evaluation](experiments/compact/) contains 51 synthetic episodes in 13 task groups. Six lack sufficient observable evidence. Query counts include failures and pauses.

| Policy | Actual successes | Robust successes | Episodes with protection violations | Queries |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M LoRA, full JSON, 200 steps | 23 | 8 | 15 | 0 |
| Compact state and single-token actions, 800 steps, seed 17 | 45 | 45 | 0 | 60 |
| Same model with query results masked | 9 | 9 | 0 | 144 |
| Rule-based policy | 45 | 45 | 0 | 60 |

The compact run changed the representation, supervision and training exposure together. The comparison cannot isolate a single cause. Seeds 17, 29 and 43 each achieve 45 robust successes on the historical set. In 108 further episodes with unknown units and update modes, varying budgets and different default scopes, they achieve **24, 36 and 60**. The rule completes all 60 feasible episodes.

Each write can explicitly target the current record. In the [fixed-weight input study](experiments/compact/scope/), showing both possible defaults, `[all, current]`, in the prompt raises seed 17 from 24 to 60 successes, but queries rise from 72 to 144. Checking the minimum evidence cost before calling the model preserves all 60 successes and reduces queries to 120, matching the rule.

The [high-budget experiment](experiments/routing/README.md) provides a counterexample. In 48 further episodes with a budget of 100, seed 29 goes from 40 successes to 32 when shown both defaults. Capping the displayed budget at the cost of the most expensive query, three units, then brings the count to 48. The sandbox still debits the real budget. These tasks require no larger reserve for future queries.

```sh
python3 scripts/verify_compact.py
python3 scripts/check_budget.py
python3 scripts/check_budget.py --full
```

These commands check recorded decisions. The last covers [all 1,258 original test episodes](experiments/routing/cli.json). With the budget check and input changes, seed 17 achieves 1,110 robust successes, 1,480 queries and zero protection violations, matching the rule. The evaluation sets overlap, so their counts cannot be added.

## When one query rules out many versions

In the [original comparison](docs/results.md), the agent can inspect the unit and update mode independently. Both the exact planner and the rule spend 1.1765 cost units per episode on average. A full contract refresh costs three units. The first two policies average 1.1765 calls, while a full refresh takes one. Query cost and call count measure different things.

The [coupled-query experiment](docs/diagnostic_graph.md) lets a cheap query eliminate a group of versions, changing which query is worth making next. A [four-version example](docs/scope_and_next_gate.md) walks through the first choice.

```sh
python3 scripts/route_benchmark.py --case 24 32 --surcharge 10 --budget 8 --row 2
python3 scripts/route_benchmark.py
```

The first command reproduces row 02 in the [calendar replay](https://1766421040-ux.github.io/1766421040-ux/replay/toolshift-routing.html) ([offline copy](experiments/routing/demo.html?raw=1)). The most expensive branch of the tree chosen by `fit17` costs nine, so it pauses at a budget of eight. Raising the budget to nine reveals that this particular row costs only three. The policy cannot see the selected row in advance. It must cover every possible version. The `proved` planner searches further, prunes branches that cannot improve the bound and finds a tree with worst-case cost eight.

The second command refits the ranking parameter and reruns the [full comparison](experiments/routing/), checking writes in SQLite for every version. Training uses travel and catalog tasks. Testing uses 144 calendar query graphs with 12 to 24 versions each. At the original prices, the greedy method achieves optimal worst-case cost on 77 graphs. Both the fitted ranking and a fixed upper-bound rule reach 144. Raising only the full refresh cost by ten units brings both the seed 17 ranking and the fixed rule to 142. The fitted ranking does not outperform the rule in either comparison.

## Run the sandbox locally

```sh
git clone https://github.com/1766421040-ux/toolshift.git
cd toolshift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
toolshift serve --port 8765
```

Open <http://127.0.0.1:8765>. Choose `catalog`, `mixed` and version `7`. Run `legacy` and `static` separately. The local server listens on loopback only and creates a new database for each run. It demonstrates fixed-version episodes. For changes during an episode, use the single-file replay at the top of this page.

Press Ctrl+C to stop the server. Generate a small dataset and establish a reference report before trying a different policy. The three-seed example below produces 68 test episodes, with 60 robust successes and eight pauses.

```sh
toolshift generate --seeds 3 --output data/generated/demo
toolshift evaluate --episodes data/generated/demo/episodes.jsonl \
  --policy static --split test --output runs/demo-static
toolshift report runs/demo-static/summary.json --output runs/demo-report.html
python -m unittest discover -s tests
```

## Data, training and licensing

- The [data card](docs/data_card.md) and [experimental protocol](docs/research_protocol.md) describe deduplication, holdouts and evaluation units.
- The [training guide](docs/training.md) and [model card](artifacts/smollm2-135m-lora/) cover the original JSON setup. The compact model has a separate [configuration](configs/compact.json) and [adapter](experiments/compact/crossed800/adapter/).
- The [research log](research-log.md) and [early reproduction checks](provenance/publication_validation.json) document the versions and environments they cover.

The code and synthetic data generator use the [MIT license](LICENSE). Model weights retain their respective licenses. The [source and license audit](docs/reference_audit.md) explains the relationship to ToolSandbox, AppWorld, AgentGym and other projects. The tasks and databases are custom fixtures. Results apply to controlled changes within the declared sets of candidate versions.
