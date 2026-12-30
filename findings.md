# What determines the cost of a safe write?

If an API accepts an explicit record scope, two versions that differ only
in their default scope admit the same write. Asking which version is active
can waste a query. A change of unit is different. The first accepted value
locks the field, so a wrong value can make the task impossible while leaving
every protected row intact.

## Query cost and number of calls

On the [1,258 held-out v1 episodes](docs/results.md), a static policy matched
the exact planner. Both robustly completed 1,110 episodes and paused on the
remaining 148. Individual field queries cost one unit. Reading the whole
contract costs three. The static policy spent 60.78% less than a full
refresh while making more calls on average.

The [coupled experiment](docs/diagnostic_graph.md) changed the groups of
versions each query can distinguish and the cost of asking it. The cheapest
plan for completing both writes cost less than full version identification
in 17 of 67 configurations. All five approaches passed the final-state
checks in every world with sufficient budget.

## What changed with training

The [original LoRA](experiments/lora_main/) wrote twice in each of 51
episodes without asking a question. It achieved the goal 23 times, but
only eight trajectories passed the evidence checks. Three seeds of the
[compact policy](experiments/compact/) each reached 45 robust completions.
When receipts were hidden from the primary model, that count fell to nine.

On a separate set of 108 combinations, those seeds completed 24, 36 and
60 episodes. Widening the input's default scope helped the primary model
reach all 60 feasible tasks at the cost of 24 additional calls over the
static rule. A [preflight budget check](experiments/routing/) eliminated
those calls. Both operations change the input pipeline while leaving model
weights fixed.

## When the order of queries matters

The [routing experiment](experiments/routing/) fits a scalar cost estimate
on small travel and catalog graphs and tests it on larger calendar graphs.
At the original prices, using the fixed upper bound matched the fitted
estimate on all 144 graphs. Charging ten more units for full refresh left
both the primary fit and the fixed upper bound suboptimal on two graphs.
Branch-and-bound search recovered both optima.

All of these comparisons rely on a finite, public set of possible versions
and deterministic replies. The current planner cannot certify a write
against an unlisted version or a noisy reply.
