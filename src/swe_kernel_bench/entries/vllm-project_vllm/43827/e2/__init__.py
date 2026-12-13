"""DeepSeek V4 sparse-attention compressor full-cache KV store.

Compress (softmax-weighted state-cache gather) -> RMSNorm -> GPT-J RoPE ->
bf16 / per-tensor FP8 quantization -> scatter into a contiguous 512-wide paged
KV cache row.
"""
