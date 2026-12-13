"""Fused mHC H-matrix scaling (per-segment alpha, RMSNorm division, beta bias, sigmoid activations).

Compares an unfused PyTorch reference that slices H into H_pre/H_post/H_res and applies
separate elementwise ops on each slice against a single-pass Triton kernel pair
(forward + backward) operating on the (M, 32) padded H layout.
"""
