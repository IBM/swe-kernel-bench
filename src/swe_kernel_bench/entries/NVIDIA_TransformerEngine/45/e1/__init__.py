"""RMSNorm backward: fused two-phase CUDA kernel vs. an unfused reference.

Given dz, x, rsigma and gamma for a row-wise RMS normalization, computes
dx = rsigma * (dy - mean(dy*y) * y) and dgamma = sum_rows(dz * y),
where y = rsigma * x and dy = gamma * dz.
"""
