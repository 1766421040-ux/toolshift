# Train a ToolShift policy and inspect its decisions

For a first run, use the linear policy below. It trains on a CPU with
the standard library. The original LoRA scores a full JSON completion
for every candidate. The [compact policy](../experiments/compact/)
uses a different adapter and scores one action token at a time. Select
the matching policy when loading either adapter.

The [original training run](../experiments/lora_main/training_summary.json)
used an Apple M4 Pro with 24 GB of unified memory, SmolLM2-135M-Instruct, 200 optimizer steps, two original records per update,
rank-8 LoRA, fp32 MPS, 554.40 seconds of Trainer runtime. There were 1,053 eligible
training decisions in 81 source groups, but the fixed schedule consumed 400
decision exposures (0.380 epoch). Training did not process every eligible record.
The exported final adapter is in
[`artifacts/smollm2-135m-lora`](../artifacts/smollm2-135m-lora/README.md);
its model card gives the actual held-out results and limitations.

## Input contract

Start in the repository root after [installing the package](../README.md).
If you already generated the demo data, reuse it and skip the first command.

```sh
toolshift generate --seeds 3 --output data/generated/demo
```

Inspect a training row before looking at the model.

```python
import json

with open("data/generated/demo/train.jsonl") as rows:
    row = json.loads(next(rows))
print(sorted(row["observation"]))
print(len(row["observation"]["candidates"]), len(row["acceptable_decisions"]))
```

The first row has 14 public candidates and 4 accepted next steps.
`observation` contains `context`, `history`, `remaining_budget` and
`candidates`. The planner supplies `acceptable_decisions` as training
labels. Both learners build their inputs from the observation, even if the
record also carries preformatted `messages`.

The trainer rejects non-training rows, duplicate IDs, empty labels, labels
outside the menu, incompatible labels for identical inputs and known
privileged fields. When producing your own data, call
`assert_group_disjoint(train, dev, test)` before training. Keep sibling
versions of the same source task in one split and remove private state
before building the observation.

## CPU baseline

Use a fresh run directory. The commands below train for 12 epochs and
then execute a separate set of episodes in SQLite.

```sh
toolshift train-linear --data data/generated/demo/train.jsonl \
  --config configs/linear.json --output runs/linear
toolshift evaluate --episodes data/generated/demo/episodes.jsonl \
  --split test --policy linear --model runs/linear/model.json \
  --output runs/linear-test
```

This small fixture has 26 training rows from two groups and 68 test
episodes from four groups. For the larger comparison, see the
[v1 results](results.md). To inspect a single decision in the Python
session above, pass only the observation.

```python
from toolshift.model_policy import LinearPolicy

policy = LinearPolicy.load("runs/linear/model.json")
print(policy.choose(row["observation"]))
```

The score is a linear function of candidate fields and their hashed interactions
with public task/history text. Bookkeeping IDs are excluded. Hashing uses stable
BLAKE2-derived hashes; Python's process-randomized `hash()` is not used. The
version-2 feature map reserves separate budgets for static context, the declared
semantic support and recent observations; long documents cannot erase the
public uncertainty support from the feature vector. Old v1 checkpoints are
rejected rather than interpreted under a different feature map. The
learner receives no handcrafted interpretation of the sandbox's hidden world.
It can still exploit template regularities, so family and wording holdouts matter.

For acceptable set \(A^*\), loss is
\(-\log\sum_{a\in A^*}\operatorname{softmax}(s)_a\). This accepts any optimal next
decision and does not invent a unique teacher order. Sparse AdaGrad minimizes
the loss. If all candidates are acceptable, loss and gradient are zero.

`model.json` stores inference weights. `linear_checkpoint.json` additionally
stores AdaGrad accumulators, Python RNG state, epoch count, dataset fingerprint,
configuration and feature version. Checkpoints occur at epoch boundaries.
Use `epochs` to set the target total. This resumes the same data and
settings for eight more epochs.

```python
import json
from toolshift.training import train_linear

with open("configs/linear.json") as source:
    config = json.load(source)
config["epochs"] = 20
summary = train_linear("data/generated/demo/train.jsonl", "runs/linear",
                       config, resume_from="runs/linear")
```

Resuming updates `runs/linear/model.json`. To compare the new policy
with the 12-epoch run, evaluate again in a fresh output directory.

## Optional language-model training

Install `.[train]` in an isolated environment. See [pyproject.toml](../pyproject.toml)
for the supported versions of Transformers, PEFT, Accelerate and PyTorch.
CUDA QLoRA also needs `.[cuda]`. The CUDA configuration has not been
profiled on a 24 GB GPU.

The MPS smoke configuration runs four optimizer steps. Set
`model_name_or_path` to your local SmolLM2-135M-Instruct directory.

```python
import json
from toolshift.training import train_hf

with open("configs/lora_mps_smoke.json") as source:
    config = json.load(source)
config["model_name_or_path"] = "/path/to/local/model"
summary = train_hf("data/generated/demo/train.jsonl", "runs/mps-smoke", config)
```

`local_files_only` defaults to `true`. Downloading and selecting a model is a
separate explicit operation. Pin the repository revision or retain a manifest
of the local snapshot, and verify the exact model's license before use. The
Qwen 1.5B config points to the official Apache-2.0 model card; it is not evidence
that any 1.5B–3B model will fit or achieve the same behavior.

Prompts are built using the tokenizer's native chat template. Only the final
assistant decision and its end markers carry loss; system/user text and
padding receive `-100`. The implementation checks that full-message tokens
actually begin with the generation-prefix tokens. Unsupported templates fail
explicitly. Examples exceeding `max_length` fail; the code does not silently
truncate away the answer or train on all-`-100` labels.

Every acceptable answer is encoded separately. The custom Trainer sums token
log probabilities for each complete answer, then minimizes the negative log
sum across acceptable answers for each original record. It averages across
records, not across alternatives. The loss is a per-microbatch mean and Trainer
performs gradient accumulation. Different answer lengths can affect sequence
probabilities; this is reported as a limitation, not hidden by a different
inference normalization. Alternative expansion increases memory and runtime;
`max_alternatives` is a hard limit, never silent label deletion.

When the model supports `logits_to_keep`, training materializes the LM-head
output only from the position predicting the first assistant answer onward.
The prompt still participates in attention. A full-logit versus answer-logit
parameter-update comparison is included in the optional integration test.
On MPS, unused allocator cache is released after each optimizer step. This
followed an actual out-of-memory failure at step 37 of the first formal attempt;
the failure is retained in `experiments/lora_main/attempt_1_failure.json`.
The memory limit was not disabled and learning hyperparameters were unchanged.

MPS/CPU paths use ordinary fp32 LoRA and freeze base parameters through PEFT.
CUDA uses NF4, double quantization, an explicit compute dtype, and
`prepare_model_for_kbit_training`. The first profile should record peak memory,
tokens, alternatives per record, optimizer steps and elapsed time. CUDA numbers
cannot stand in for MPS unified-memory measurements.

## Full checkpoint resume

If the MPS job stops after step two, rerun the same configuration with the saved Trainer checkpoint.

```python
train_hf("data/generated/demo/train.jsonl", "runs/mps-smoke", config,
         resume_from="runs/mps-smoke/checkpoint-2")
```

The checkpoint must include Trainer state, optimizer, scheduler, RNG and the
ToolShift manifest. The manifest compares dataset, config, chat template,
tokenizer vocabulary, local base-weight hashes and package versions.
Configuration changes, including a changed total schedule,
are rejected. Trainer handles optimizer-step boundaries and restores its RNG,
sampler position and precision state. CUDA fp16 additionally uses Trainer's
scaler checkpoint. An adapter export alone is not full training state.

A resumed job's numerical equivalence must be measured for its actual device;
the exact stdlib resume test is not proof of CUDA/MPS bitwise determinism.
Never label a partially restored optimizer as exact continuation.
The public final adapter contains no optimizer, scheduler or RNG state; the
local full checkpoints under `runs/` are intentionally separate.

## Model policy

```python
import json
from toolshift.model_policy import HFCausalPolicy

policy = HFCausalPolicy("/path/to/local/model",
                        adapter_path="runs/mps-smoke/adapter",
                        load_in_4bit=False, device="mps", max_batch_size=2)
with open("data/generated/demo/train.jsonl") as rows:
    row = json.loads(next(rows))
decision = policy.choose(row["observation"])
```

This policy scores all public candidate JSON completions by joint log
probability, in bounded batches (default one candidate). For models exposing
`logits_to_keep`, it materializes only answer-prediction positions in the LM
head; the full input still passes through attention. Padding is masked and
score equivalence with the full-logit path is tested. A larger batch must be
profiled on the target hardware. It does not read acceptable labels,
enumerate hidden worlds or call the oracle after a mistake. Scoring a finite
menu is a constrained policy; it must not be described as unrestricted
free-form tool use. Candidate-scoring inference cost belongs in the report.

`policy.usage` counts score calls, candidates, forward passes, nonpadding input
tokens, padded forward tokens, supervised-answer positions and forward-scoring
wall time. Tokenization/model-loading time is excluded from this timer; report
total rollout wall time separately. `policy.reset_usage()` resets counters
without changing model state.

## Verified official API references

Checked 2026-10-20; package versions are logged separately at execution.

* [Transformers 4.57 Trainer](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)
  documents custom loss, processing classes, gradient accumulation and
  training/checkpoint configuration.
* [Transformers chat templates](https://huggingface.co/docs/transformers/main/chat_templating)
  defines generation prompts and training template use.
* [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization)
  documents k-bit preparation and LoRA configuration.
* [Transformers bitsandbytes](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)
  documents NF4, nested quantization and compute dtypes.
* [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
  provides the exact model identity and license.
* [SmolLM2-135M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
  identifies the smaller model used by the separate local smoke configuration.

Documentation inspection is not a substitute for running the selected package
versions and hardware path. `training_summary.json` records a completed run;
configuration files alone make no claim of completed training or improvement.
