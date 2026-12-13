"""fp8 blockwise (1x128) activation quantization for the LHS operand.

Row-wise fp8 e4m3 quantization with 128-element scaling groups along K, where the
reciprocal scales are written in column-major layout.
"""
