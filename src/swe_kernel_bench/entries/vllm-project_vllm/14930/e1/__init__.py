"""Greedy rejection sampling for speculative decoding.

Compares each draft token id against the target model's greedy (argmax) token
id for the same position, emitting the accepted target ids up to the first
mismatch and appending a bonus token when every draft token was accepted.
"""
