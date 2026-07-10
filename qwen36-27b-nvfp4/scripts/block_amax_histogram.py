#!/usr/bin/env python3
"""
Histogram per-16-element-block amax values for attention tensors in a BF16 GGUF,
to check how many blocks would fall into ue4m3's subnormal range (or underflow
to zero) when quantized to NVFP4 by quantize_row_nvfp4_ref (which does NOT
apply per-tensor scale normalization).

Thresholds (block scale = amax / 6.0):
  - ue4m3 min normal:      2^-6  = 0.015625     -> amax < 0.09375 is subnormal
  - ue4m3 min subnormal:   2^-9  = 0.001953125  -> scale < 2^-10 rounds to zero
                                                   -> amax < ~0.005859 zeroes the block

Usage:
    python block_amax_histogram.py model.gguf --patterns attn_qkv attn_gate ssm_out

    podman run --rm -it --userns=keep-id \
        -v /mnt/data1/llm:/data \
        -v "$(pwd):/work:ro" \
        --entrypoint='' \
        ghcr.io/ggml-org/llama.cpp:full \
        python3 /work/scripts.ignore/block_amax_histogram.py \
        /data/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf
"""

import argparse
import sys
from collections import defaultdict

import numpy as np


BLOCK = 16  # NVFP4 sub-block size

# ue4m3 boundaries for the block scale (d = amax / 6.0)
UE4M3_MIN_NORMAL    = 2.0 ** -6         # 0.015625
UE4M3_MIN_SUBNORMAL = 2.0 ** -9         # smallest representable nonzero
UE4M3_ZERO_CUTOFF   = 2.0 ** -10        # below this, rounds to 0

AMAX_SUBNORMAL_THRESHOLD = 6.0 * UE4M3_MIN_NORMAL    # 0.09375
AMAX_ZERO_THRESHOLD      = 6.0 * UE4M3_ZERO_CUTOFF   # ~0.005859


DEFAULT_PATTERNS = [
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
]


def to_f32(t):
    """Convert a GGUF tensor (BF16/F16/F32) to a flat float32 numpy array."""
    data = t.data
    dt = str(data.dtype)
    if dt == "float32":
        return np.asarray(data, dtype=np.float32).ravel()
    if dt == "float16":
        return np.asarray(data, dtype=np.float32).ravel()
    # BF16 arrives as raw uint8 or uint16 depending on gguf version
    if dt == "uint8":
        u16 = data.view(np.uint16).ravel()
    elif dt == "uint16":
        u16 = data.ravel()
    else:
        raise ValueError(f"unhandled dtype {dt} for {t.name}")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def analyze(name, f32):
    n = f32.size - (f32.size % BLOCK)
    blocks = np.abs(f32[:n]).reshape(-1, BLOCK)
    amax = blocks.max(axis=1)

    total     = amax.size
    zero      = int((amax == 0).sum())
    underflow = int(((amax > 0) & (amax < AMAX_ZERO_THRESHOLD)).sum())
    subnormal = int(((amax >= AMAX_ZERO_THRESHOLD) & (amax < AMAX_SUBNORMAL_THRESHOLD)).sum())
    normal    = total - zero - underflow - subnormal

    return {
        "total": total,
        "zero": zero,               # all-zero blocks (harmless)
        "underflow": underflow,     # nonzero data, scale rounds to 0 -> block destroyed
        "subnormal": subnormal,     # scale representable but reduced precision
        "normal": normal,
        "amax_min_nonzero": float(amax[amax > 0].min()) if (amax > 0).any() else None,
        "amax_max": float(amax.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="BF16 GGUF file (e.g. the Attn-BF16 reference)")
    ap.add_argument("--patterns", nargs="*", default=DEFAULT_PATTERNS,
                    help="tensor name substrings to analyze")
    ap.add_argument("--per-tensor", action="store_true",
                    help="print every tensor individually (default: summarize per kind)")
    args = ap.parse_args()

    try:
        from gguf import GGUFReader
    except ImportError:
        print("ERROR: gguf package not found.")
        sys.exit(1)

    print(f"Reading: {args.gguf}")
    reader = GGUFReader(args.gguf, "r")

    print(f"\nThresholds (block amax):")
    print(f"  subnormal below: {AMAX_SUBNORMAL_THRESHOLD:.6f}  (scale < ue4m3 min normal {UE4M3_MIN_NORMAL})")
    print(f"  underflow below: {AMAX_ZERO_THRESHOLD:.6f}  (scale rounds to zero)")

    per_kind = defaultdict(lambda: defaultdict(int))
    per_kind_minmax = {}
    n_matched = 0

    header = f"{'tensor':45s} {'blocks':>10s} {'normal':>10s} {'subnorm':>9s} {'underfl':>8s} {'zero':>7s} {'sub%':>7s}"

    if args.per_tensor:
        print("\n" + header)
        print("-" * len(header))

    for t in reader.tensors:
        if not any(p in t.name for p in args.patterns):
            continue
        n_matched += 1

        try:
            f32 = to_f32(t)
        except ValueError as e:
            print(f"  skipping {t.name}: {e}")
            continue

        r = analyze(t.name, f32)

        kind = t.name.split(".", 2)[-1]  # e.g. 'attn_qkv.weight'
        k = per_kind[kind]
        for key in ("total", "zero", "underflow", "subnormal", "normal"):
            k[key] += r[key]
        mn, mx = per_kind_minmax.get(kind, (float("inf"), 0.0))
        if r["amax_min_nonzero"] is not None:
            mn = min(mn, r["amax_min_nonzero"])
        mx = max(mx, r["amax_max"])
        per_kind_minmax[kind] = (mn, mx)

        if args.per_tensor:
            subpct = 100.0 * (r["subnormal"] + r["underflow"]) / max(r["total"], 1)
            print(f"{t.name:45s} {r['total']:>10d} {r['normal']:>10d} {r['subnormal']:>9d} "
                  f"{r['underflow']:>8d} {r['zero']:>7d} {subpct:>6.2f}%")

    if n_matched == 0:
        print("\nNo tensors matched the given patterns.")
        return

    print(f"\n=== Summary by tensor kind ({n_matched} tensors analyzed) ===\n")
    header2 = f"{'kind':25s} {'blocks':>12s} {'normal':>12s} {'subnorm':>10s} {'underfl':>8s} {'zero':>7s} {'sub+uf %':>9s} {'amax range':>24s}"
    print(header2)
    print("-" * len(header2))
    for kind in sorted(per_kind):
        k = per_kind[kind]
        mn, mx = per_kind_minmax[kind]
        subpct = 100.0 * (k["subnormal"] + k["underflow"]) / max(k["total"], 1)
        rng = f"[{mn:.2e}, {mx:.2e}]" if mn != float("inf") else "n/a"
        print(f"{kind:25s} {k['total']:>12d} {k['normal']:>12d} {k['subnormal']:>10d} "
              f"{k['underflow']:>8d} {k['zero']:>7d} {subpct:>8.2f}% {rng:>24s}")

    total_all = sum(k["total"] for k in per_kind.values())
    affected  = sum(k["subnormal"] + k["underflow"] for k in per_kind.values())
    print(f"\nOverall: {affected} of {total_all} blocks "
          f"({100.0 * affected / max(total_all, 1):.3f}%) in subnormal/underflow range.")
    print("\nInterpretation:")
    print("  ~0%      -> subnormal precision loss is NOT the mechanism; look elsewhere")
    print("  >0.1%    -> plausible mechanism; pre-scale + .scale companion fix is worth testing")
    print("  underflow>0 -> blocks actively destroyed by quantize_row_nvfp4_ref")


if __name__ == "__main__":
    main()
