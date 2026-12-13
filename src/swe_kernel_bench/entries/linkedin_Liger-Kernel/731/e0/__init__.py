"""RMSNorm forward: per-row Triton kernel (one program per row) vs. a row-blocked
Triton kernel that processes BLOCK_ROW=16 rows per program.

Extracted from linkedin/Liger-Kernel PR #731 ("add block rms_norm for qk norm").
"""
