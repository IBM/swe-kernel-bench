"""Packing of MoE top-k routing results into a single int32 tensor.

Each (token, top-k slot) is packed as ``(expert_id << 16) | bitcast<int16>(bfloat16(weight))``
so the downstream TRT-LLM MoE kernel can consume routing ids and weights in one tensor.
"""
