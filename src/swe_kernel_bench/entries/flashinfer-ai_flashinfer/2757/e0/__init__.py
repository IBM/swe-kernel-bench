"""NVFP4 KV cache dequantization: eager PyTorch unpack/LUT/expand reference vs a
vectorized CUDA kernel using an E2M1 constant-memory LUT, shared-memory block
scale staging, and 32-bit bf16x2/half2 stores."""
