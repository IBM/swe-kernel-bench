"""mHC pre-map big-fuse finalize for HC=4.

Reduces split projection logits (``dot_mix``) and residual square sums
(``sqrsum``) into per-token RMS-scaled mix logits, turns them into a pre mix,
a post mix and a Sinkhorn-normalized 4x4 combination matrix, and contracts the
4-way residual with the pre mix to produce the layer input.
"""
