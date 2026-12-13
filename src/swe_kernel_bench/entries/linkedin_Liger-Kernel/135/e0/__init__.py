"""Embedding lookup: eager ``torch.nn.Embedding`` versus a tiled Triton gather/scatter.

Forward gathers rows of the embedding table for a flat batch of token indices;
backward scatter-accumulates the incoming gradient back into the table.
"""
