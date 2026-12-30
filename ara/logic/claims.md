# What the first release established

The [v0.1 archive](../PAPER.md) records the AI-assisted design and execution
of these experiments. The IDs below map the results to the original
[protocol](../../docs/research_protocol.md).

## C01 / H1. When full version identification costs more

Explicit scope can make two versions equivalent for the requested
write. In the [coupled benchmark](../../experiments/diagnostic_graph/summary.json),
the optimal action tree cost less than the optimal version tree in 17 of
67 configurations, with both methods passing the same state checks.
The [first CPU test](../../experiments/cpu/) also compares field-specific
queries against a full refresh.

## C02 / H2. How a valid write can block completion

A price written in the wrong unit can leave all protected rows intact.
Once the field locks, even learning the unit cannot repair the order.
This is why the [planner](../../docs/oracle_semantics.md) asks whether
a common completion strategy exists after a candidate write.
[Independent checks](../../tests/) exercise this condition on finite
examples. A certified write that leaves any surviving version without a
feasible completion would invalidate the certificate.

## C03 / H3. Does learning reduce the cost?

The three linear runs averaged 19.87% robust success on v1. In a separate
[comparison of 51 episodes](../../experiments/lora_main/comparison.json),
the 135M LoRA completed 23 tasks, eight of them robustly. It issued no
queries. Static rules robustly completed 45 of those same tasks.

The LoRA pilot ran for 200 optimizer steps with one seed on MPS. A cost
comparison requires matched robust completion, which these learned
policies did not reach. Later experiments use [different state and action
representations](../../experiments/compact/).
