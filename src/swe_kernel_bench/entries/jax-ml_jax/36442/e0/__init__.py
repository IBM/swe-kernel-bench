"""Batched orgqr (product of elementary Householder reflectors) on GPU.

Forms Q explicitly from the packed Householder reflectors produced by a batched
geqrf. The baseline issues one unbatched vendor cusolver orgqr call per matrix in
a serial loop; the optimized path forms every Q in the batch with a single CUDA
kernel launch (one block per batch element, one thread per output column).
"""
