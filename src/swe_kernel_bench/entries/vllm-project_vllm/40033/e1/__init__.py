"""NVFP4 dequantization (swizzle=False): eager-PyTorch nibble-unpack + table gather
versus a fused Triton kernel with 2D tiling and interleaved coalesced stores."""
