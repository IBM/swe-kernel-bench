"""Mamba selective_state_update: Triton reference vs. Hopper warp-specialized CUDA kernel.

Extracted from flashinfer-ai/flashinfer PR #2301. The BEFORE is the TRT-LLM-style
Triton `selective_state_update` reference the PR validates against; the AFTER is the
SM90+ producer/consumer kernel that streams the state tile with TMA through a
multi-stage shared-memory buffer.
"""
