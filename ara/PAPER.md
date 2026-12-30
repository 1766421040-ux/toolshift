# ToolShift v0.1 research archive

On 20 October 2026 a fixed policy matched the exact planner on the first
SQLite benchmark. A second experiment changed which versions a query
could distinguish and how much the query cost. In a separate LoRA pilot,
the model made 102 writes across 51 episodes without asking a single
question.

- [Task, observations and assumptions](logic/problem.md)
- [Which claims survived the comparisons](logic/claims.md)
- [Why the training loop projects only supervised positions](logic/solution/heuristics.md)
- [Experiment sequence](trace/exploration_tree.yaml) and [run record](trace/sessions/2026-10-20_001.yaml)
- [Files behind each result](evidence/README.md)

The project owner selected the research question. AI tools proposed
the finite benchmark design, implemented the code and synthetic environments,
ran the experiments and prepared documentation. This archive covers the
first release. [Compact action selection](../experiments/compact/) and
[query routing](../experiments/routing/) have separate records.
