"""Recovered-token sampling for speculative-decoding rejection sampling.

Given per-token draft and target probability distributions, sample one
"recovered" token per draft position from the adjusted distribution
``max(target_prob - draft_prob, 0)``.
"""
