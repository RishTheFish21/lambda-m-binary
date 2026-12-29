"""Pack 11 weight codes into a binary program: pack.py BYTES OUT.lmb code0 ... code10"""
import math, sys

size, out, codes = int(sys.argv[1]), sys.argv[2], [int(c) for c in sys.argv[3:]]
payload = 8 * size - 3
base = math.floor(2 ** (payload / 11))
assert len(codes) == 11 and all(0 <= c < base for c in codes)
number = 0
for c in codes:
    number = number * base + c
assert number < 1 << payload
open(out, "wb").write((0b011 << payload | number).to_bytes(size, "big"))
