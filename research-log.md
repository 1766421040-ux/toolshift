# Research log

## 2026-10-20 — evidence before a write

The first experiments asked when a task can be completed before the
agent knows its exact API version, whether a locally valid write can
block completion, and whether a learned policy can beat a strong
static rule. The owner selected this question. AI tools implemented the
testbed and ran the comparisons on an Apple M4 Pro with 24 GB of unified
memory.

The [reference audit](docs/reference_audit.md) distinguished AppWorld's
infrastructure license from its task redistribution terms. ToolShift uses
independently generated tasks and SQLite fixtures throughout.

## Information and data audit

An initial teacher design could narrow hypotheses by a private suite, making
identical public histories receive incompatible labels. The final protocol
publishes the complete anonymous allowed support equally to all policies.
Teacher records are deduplicated by observation, with set-consistency checks.
Known finite support is now an explicit deployment assumption.

Initial small periodic task variations were replaced before the frozen
experiments by domain-specific deterministic random streams, content hashing
and group splits. Mixed cases are generated only from already-held-out source
groups. The final manifest has 180 source groups; changed prefixes are not
called held-out template families.

## CPU experiment and outer reflection

All 1,258 test episodes / 74 source groups ran under the frozen protocol.
Static task-relevant inspection equals the finite oracle: 1,110 feasible
successes and 148 justified pauses. At equal success, mean query cost is
60.78% below full refresh. The three learned linear seeds have only 19.87%
mean robust success. This rejects an incremental learning claim on v1.

The strong competing explanation was retained, not weakened. A separate
coupled evidence-graph protocol was then locked and implemented: 67 cases,
374 worlds, 1,870 real SQL episodes. Action sufficiency lowers worst cost
relative to exact version identification in 17 cases, and relative to
action-aware greedy in 15. An exact compiled tree remains cheap (at most
15 nodes), so this extension still does not establish a need for learning.
It does not alter the original dataset or model experiment.

## Actual MPS training and failure recovery

After a four-step real model smoke run, a 200-step SmolLM2-135M LoRA protocol
and held-out IDs were registered. Selection was revised before any model
test results to improve group coverage: 51 episodes / 13 groups, stratified
by domain and suite. Training uses one seed, rank 8 and assistant-only set
supervision, with no truncation.

The first attempt failed with MPS OOM at step 37. Only assistant prediction
positions now materialize full-vocabulary logits; numerical loss and adapter
update equivalence were checked. Cache release at step boundaries was added.
The same seeded protocol restarted from step zero and completed 200 steps
in 554.40 seconds. Failure and corrective evidence are preserved.

The locked model rollout completed: base paused on all 51 episodes. The adapter
achieved 23 actual successes but only 8 audited robust successes, violated
protected state in 15 episodes, and never queried. All six impossible cases
still received writes. This is a negative result for evidence acquisition,
even though execution frequency and actual-world success increased.
Scoring was not changed after observing test results. The exported adapter
was reloaded and used for real CPU inference; its weights/tokenizer match the
training artifact by hash.

## Delivery validation

84 standard-library tests ran: 83 passed, one optional HF test skipped in the
default environment. Independent tiny policy-tree enumeration and 270
world/parameter rollouts match finite-oracle calculations. Browser testing
verified both successful adapted writes and failed legacy writes. The comparison used the same task and version for both policies.

The Python 3.12 environment with training dependencies passed all 84 tests,
including the real tiny-model training/resume check. The public repository
was then downloaded into a fresh checkout at `02db41e`. All 147 tracked files
(29,947,472 bytes) matched the local delivery snapshot `d906769` by SHA-256.
The fresh checkout passed 83 standard-library tests with one optional HF
test skipped. Its generate/evaluate/report smoke run completed 68 test
episodes with 60 robust successes, eight pauses and no invariant violations.
GitHub CI passed on Python 3.9 and 3.12. The verification record is
[publication_validation.json](provenance/publication_validation.json).

The [v0.1 archive](ara/PAPER.md) records why these results left the learning hypothesis open. Later work changed [action encoding](experiments/compact/) and examined [query order and budget checks](experiments/routing/) in separate experiments.
