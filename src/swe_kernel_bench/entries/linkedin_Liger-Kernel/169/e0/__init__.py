"""LayerNorm: eager torch.nn.LayerNorm baseline vs a fused Triton LayerNorm autograd op.

Forward computes mean/rstd and the affine normalization in one program per row; backward
runs a grid of sm_count programs, each looping over a slice of rows to produce DX and
per-program partial DW/DB that are reduced afterwards.
"""
