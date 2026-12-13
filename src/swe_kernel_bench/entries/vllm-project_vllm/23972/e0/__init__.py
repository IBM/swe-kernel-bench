"""W4A8 int4 weight sign encoding (``unified_encode_int4b``).

Maps each packed 4-bit value of an int4-packed int32 weight tensor through the
"unified" sign encoding used by the CUTLASS mixed-dtype W4A8 mainloop: nibbles
1..7 become ``8 - v`` while 0 and 8..15 pass through unchanged.
"""
