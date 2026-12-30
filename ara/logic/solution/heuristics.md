# H01. Project logits only at supervised positions

The first MPS attempt [ran out of memory at step 37](../../../experiments/lora_main/attempt_1_failure.json).
The training loss uses only positions that predict the assistant response
and its end markers. Computing a full vocabulary vector for every prompt
position therefore allocated memory for values the loss would discard.

The [training loop](../../../src/toolshift/training.py) keeps full attention
over the sequence, selects the hidden states that predict supervised
tokens and applies the vocabulary projection there. Unused MPS cache
is released at step boundaries.

A causal language model predicts the next token. Selecting rows by the
unshifted label mask would therefore change the loss. The
[validation run](../../../experiments/lora_main/validation.json) compares
both the loss and the parameter update. The repaired run completed
[200 steps](../../../experiments/lora_main/training_summary.json) on
MPS. The [archive](../../PAPER.md) records the implementation and testing
provenance.
