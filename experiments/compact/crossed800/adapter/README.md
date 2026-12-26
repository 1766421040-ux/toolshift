---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
library_name: peft
---

# ToolShift compact slot policy

This PEFT adapter scores the 14 fixed action aliases in
[the public codec](../../../../src/toolshift/compact.py). It is intended only for
ToolShift's synthetic two-write protocol with a declared Cartesian uncertainty
set. Every choice ranks the currently available menu. The adapter does not
generate free-form API requests, and the codec itself performs payload binding.
Do not deploy the adapter to execute real writes.

Use [the pinned base tokenizer and weights](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
The adapter has 230,400 trainable parameters on q/v projections, rank 4, alpha 8,
dropout 0. Training used seed 17, 800 updates of four rows, with all source groups
restricted to the original train split. See the [training log](../training.json),
[held-out outcomes](../eval/summary.json), [protocol](../../../../configs/compact.json)
and [reproduction notes](../../README.md) for limitations and exact commands.
The artifact contains no optimizer state. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
