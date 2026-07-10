#!/usr/bin/env python3
"""
Copy .scale tensors from a source GGUF (A) into a destination GGUF (C),
writing a new output GGUF (D).

Requires the gguf package from llama.cpp:
    pip install gguf   or   add llama.cpp/gguf-py to PYTHONPATH

Usage:
    python copy_scale_tensors.py \
        --src  Nvidia-Qwen3.6-27B-NVFP4-A.gguf \
        --dst  Nvidia-Qwen3.6-27B-NVFP4-C.gguf \
        --out  Nvidia-Qwen3.6-27B-NVFP4-D.gguf
"""

import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source GGUF to copy .scale tensors FROM (A)")
    parser.add_argument("--dst", required=True, help="Destination GGUF to copy .scale tensors INTO (C)")
    parser.add_argument("--out", required=True, help="Output GGUF path (D)")
    parser.add_argument("--suffix", default=".scale", help="Tensor name suffix to copy (default: .scale)")
    args = parser.parse_args()

    try:
        import gguf
    except ImportError:
        print("ERROR: gguf package not found.")
        sys.exit(1)

    print(f"Reading source: {args.src}")
    src = gguf.GGUFReader(args.src, "r")
    print(f"Reading destination: {args.dst}")
    dst = gguf.GGUFReader(args.dst, "r")

    src_tensors = {t.name: t for t in src.tensors}
    dst_tensors = {t.name: t for t in dst.tensors}

    to_copy = {
        name: t for name, t in src_tensors.items()
        if name.endswith(args.suffix) and name not in dst_tensors
    }

    if not to_copy:
        print(f"No '{args.suffix}' tensors found in source missing from destination.")
        return

    print(f"\n{len(to_copy)} tensors to copy from source into output:")
    for name in sorted(to_copy):
        print(f"  {name}")

    arch = dst.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch.contents() if arch else ""

    if os.path.exists(args.out):
        os.remove(args.out)

    print(f"\nWriting: {args.out}")
    writer = gguf.GGUFWriter(args.out, arch=arch, endianess=dst.endianess)

    # Copy all KV metadata from dst using the same pattern as gguf_new_metadata.py
    for field in dst.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    # Copy all tensors from dst
    print(f"Copying {len(dst.tensors)} tensors from destination...")
    for t in dst.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

    # Register the extra .scale tensors from src
    print(f"Appending {len(to_copy)} '{args.suffix}' tensors from source...")
    for name, t in sorted(to_copy.items()):
        writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # Write tensor data from dst
    for t in dst.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=dst.endianess)

    # Write tensor data from src (.scale tensors)
    for name, t in sorted(to_copy.items()):
        writer.write_tensor_data(t.data, tensor_endianess=src.endianess)

    writer.close()

    out_size = os.path.getsize(args.out) / 1024**3
    dst_size = os.path.getsize(args.dst) / 1024**3
    print(f"\nDone.")
    print(f"  Input  (C): {dst_size:.3f} GiB  ({len(dst.tensors)} tensors)")
    print(f"  Output (D): {out_size:.3f} GiB  ({len(dst.tensors) + len(to_copy)} tensors)")
    print(f"  Added:      {len(to_copy)} tensors")

if __name__ == "__main__":
    main()
