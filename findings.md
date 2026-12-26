# Findings

## Current understanding

The approved project studies acquiring enough evidence to choose a correct
action after a tool's semantics change. Identifying every version detail is
unnecessary when all remaining possible worlds permit a common action.
Correctness must include future task reachability and protected state.

## Evidence status

The implemented finite system has been exercised on 1,258 held-out v1
episodes and a separate 1,870-episode coupled diagnostic extension.
Task-relevant rules match the v1 oracle and reduce benchmark query cost
60.78% versus full refresh at the same completion rate. Learned linear
policies are substantially worse. See [measured results](docs/results.md).

H1 is supported within the declared finite model: action-sufficient
information can cost less than complete semantic-version identification.
H2 is implemented and checked with irreversible wrong-write counterexamples:
no immediate side effect alone does not establish future completion.
H3 is not established. A small actual LoRA run is evidence that the training
and evaluation machinery works, not evidence that learning is necessary.

In the [compact action experiment](experiments/compact/README.md), three LoRA
seeds each completed 45 of the same 51 historical episodes robustly, up from
8 with the original policy. On a separate 108-episode combination test, they
completed 24, 36 and 60 episodes. A [frozen-weight intervention](experiments/compact/scope/README.md)
recovered the missed completions while still spending 24 more queries than the
static rule. The observed gains involved reuse of familiar decision states.

## Strong competing explanation

This competing explanation holds in v1. It remains strong in the coupled
extension: exact trees are cheap and small. The resulting contribution is
the auditable implementation, information-consistent set supervision,
reproducible controlled comparison and candid failure analysis.

## Open questions

- Can a learned policy add value on independently held-out evidence graphs,
  given the same information as cheap compiled trees?
- Can training escape premature stopping and evidence-free guessing without
  spending more queries than a static policy?
- How does the result change when candidate supports are incomplete or
  observations noisy, where the present exact certificate no longer applies?
- Do larger models and multiple seeds change the conclusion? CUDA experiments
  and the full planned teacher ablations remain unrun.
