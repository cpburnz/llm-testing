#!/usr/bin/env python3
"""
Inspect KV fields in a GGUF file, particularly array fields.
Usage: python inspect_kv.py model.gguf [key_filter]
"""
import sys
from gguf import GGUFReader, GGUFValueType

path = sys.argv[1]
key_filter = sys.argv[2] if len(sys.argv) > 2 else None

reader = GGUFReader(path)

for key, field in reader.fields.items():
    if key_filter and key_filter not in key:
        continue
    ftype = field.types[0]
    print(f"\nKey: {key!r}")
    print(f"  types: {field.types}")
    print(f"  #parts: {len(field.parts)}")
    for i, p in enumerate(field.parts):
        print(f"  part[{i}]: dtype={p.dtype} shape={p.shape} value={p[:8]}{'...' if len(p) > 8 else ''}")
