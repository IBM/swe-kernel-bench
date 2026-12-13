"""DyT (Dynamic Tanh) forward: y = gamma * tanh(alpha * x) [+ beta].

Compares a row-per-program Triton forward kernel against an element-wise
formulation launched on a 2D grid that splits each row across programs and
skips the beta load entirely when beta is absent.
"""
