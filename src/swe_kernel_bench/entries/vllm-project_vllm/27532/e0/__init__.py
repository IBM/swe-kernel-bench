"""Gather + up-convert of the fp8_ds_mla paged MLA KV cache into a contiguous BF16 workspace.

The BEFORE is a PyTorch reference that walks the block table, dequantizes the 512 fp8-e4m3
no-PE values with their four per-128-element fp32 scales and copies the 64 trailing BF16
RoPE values.  The AFTER is the fused CUDA kernel
``vllm::cp_gather_and_upconvert_fp8_kv_cache`` added by vllm-project/vllm#27532.
"""
