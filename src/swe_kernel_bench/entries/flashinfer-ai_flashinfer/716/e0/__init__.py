"""Fused SiLU-and-multiply activation with optional fused input/output scaling.

Computes ``silu(x[:, :d]) * x[:, d:]`` for a 2D input of shape ``(b, 2 * d)``,
optionally applying a scalar dequantization scale to the input and a scalar
requantization scale (plus dtype clamp) to the output in the same pass.
"""
