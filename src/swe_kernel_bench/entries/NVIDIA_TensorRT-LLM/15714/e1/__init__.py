"""Unpacking of a packed int4 tensor (two signed 4-bit values per int8 byte) into int8.

The last dimension of the output is twice that of the input: each packed byte yields the
sign-extended low nibble followed by the sign-extended high nibble.

BEFORE: a scalar single-threaded host loop; callers had to move the tensor to the CPU and
        copy the result back to the device.
AFTER:  a CUDA elementwise kernel with one thread per packed byte in a grid-stride loop.
"""
