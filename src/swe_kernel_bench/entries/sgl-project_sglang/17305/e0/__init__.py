"""Tiled one-pass RMSNorm (no residual) for small hidden sizes.

Extracted from sglang PR #17305. The BEFORE path is the per-row FlashInfer
``RMSNorm`` CUDA kernel that ``sgl_kernel.rmsnorm`` compiles in; the AFTER path
is the ``_rms_norm_tiled_onepass`` Triton kernel the PR adds, which tiles
BLOCK_SIZE_SEQ rows x next_power_of_2(DIM) columns per program so that small
head dims (32/64/128) are no longer launch/occupancy bound.
"""
