"""Fused repetition / frequency / presence penalty application on logits.

BEFORE: the multi-pass penalty path -- rebuild prompt/output bin counts from padded
token-id tensors with ``scatter_add_``, run the repetition-penalty CUDA op, then two
more passes over logits for frequency and presence penalties.

AFTER: a single Triton kernel over a (num_reqs, vocab_blocks) grid that applies all
three penalties in place, reading maintained per-request int32 bin counts gathered
through an index mapping.
"""
