"""PolyNorm: fused polynomial normalization kernel.

Computes out = w0*RMSNorm(x^3) + w1*RMSNorm(x^2) + w2*RMSNorm(x) + b over the
last dimension. The BEFORE path is the PyTorch reference that upcasts to fp32
and materializes x**3, x**2 and x separately, normalizing each. The AFTER path
is a single CUDA kernel that fuses the three sum-of-powers reductions (x^2, x^4,
x^6) into one cub::BlockReduce<float3> pass plus one vectorized 128-bit
read/write pass.
"""
