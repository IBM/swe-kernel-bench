"""DyT (Dynamic Tanh) backward pass: row-blocked Triton kernel vs. persistent 2D-grid kernel.

Backward of ``y = gamma * tanh(alpha * x) + beta``, producing ``dx``, ``dalpha``,
``dgamma`` and ``dbeta`` for a 2D input of shape ``(M, N)``.
"""
