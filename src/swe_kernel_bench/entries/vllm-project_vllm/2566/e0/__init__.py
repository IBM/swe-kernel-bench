"""AWQ 4-bit quantized linear layer: fused 4-bit GEMM vs dequantize + FP16 matmul.

Extracted from vllm-project/vllm PR #2566, which replaced the fused low-batch AWQ
GEMM (``gemm_forward_4bit_cuda_m16n{64,128}k32``) with a ``dequantize_weights``
CUDA kernel followed by a dense FP16 ``torch.matmul`` for prompt/context-length
token counts.
"""
