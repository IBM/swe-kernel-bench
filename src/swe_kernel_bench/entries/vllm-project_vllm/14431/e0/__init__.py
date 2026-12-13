"""Paged-attention decode Triton kernel: per-query-head programs vs. per-KV-head
programs with a grouped query tile and tl.dot (vLLM PR #14431)."""
