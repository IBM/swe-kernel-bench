# SPDX-License-Identifier: Apache-2.0
"""Fused dequant-gather for pack-quantized (INT2/4/8) embedding tables.

For a batch of token ids, gather rows of an int32-packed INT embedding table,
unpack the sub-byte weights, apply the per-channel or per-group weight scale,
and store the result in the output dtype.

BEFORE: eager PyTorch that materializes an int8 tensor via ``unpack_from_int32``
and then multiplies by the gathered scales.
AFTER:  a single-pass Triton kernel that unpacks and dequantizes in registers,
without any int8 intermediate and without densifying the packed weight.
"""
