# FP8 → NVFP4 Conversion for `convert_hf_to_gguf.py`

## Summary

NVIDIA's ModelOpt NVFP4 checkpoints (e.g. `nvidia/Qwen3.6-27B-NVFP4`) are mixed-precision:
FFN tensors are native NVFP4, but attention and linear-attention tensors are FP8 (E4M3)
with a single per-tensor F32 scale. The stock converter has no repack path for those FP8
tensors, so they fall back to BF16, producing a 26.3 GiB GGUF.

This patch adds an FP8 → NVFP4 re-quantization path to `conversion/base.py`
(plus one arch hook in `conversion/qwen.py`), producing a fully-NVFP4 16.6 GiB GGUF that
is smaller, faster, and lower-perplexity than the closest existing alternatives.

Test model: `nvidia/Qwen3.6-27B-NVFP4` (Qwen3.6-27B hybrid full-attention + linear-attention
arch with an MTP layer). llama.cpp master (b9859 era), stock upstream apart from this patch.

## Checkpoint layout (NVIDIA ModelOpt)

208 FP8 tensors take the new path:

| HF tensor kind                    | count | GGUF name                          |
|-----------------------------------|-------|------------------------------------|
| `linear_attn.in_proj_qkv.weight`  | 48    | `blk.N.attn_qkv.weight`            |
| `linear_attn.in_proj_z.weight`    | 48    | `blk.N.attn_gate.weight`           |
| `linear_attn.out_proj.weight`     | 48    | `blk.N.ssm_out.weight`             |
| `self_attn.{q,k,v,o}_proj.weight` | 64    | `blk.N.attn_{q,k,v,output}.weight` |

Each FP8 tensor has: `weight` (F8_E4M3), `weight_scale` (F32 scalar, per-tensor dequant
scale), `input_scale` (F32 scalar, FP8 **activation** calibration — see below). There is
no `weight_scale_2` for these tensors.

FFN tensors are native NVFP4 and continue through the existing `_repack_nvfp4` passthrough,
unchanged. The MTP layer (`blk.48.*` / `nextn.*`) is not FP8/NVFP4 in the checkpoint and
correctly falls through to BF16.

## GGUF NVFP4 format (target)

Per 64-element super-block, 36 bytes:
- `uint8 d[4]` — four UE4M3 sub-block scales (one per 16 elements). UE4M3 is bit-compatible
  with `float8_e4m3fn` positive values (bias 7, subnormals = man × 2⁻⁹).
- `uint8 qs[32]` — 64 E2M1 nibbles. Within each 16-element sub-block: element `j` (first
  half) in the low nibble, element `8+j` (second half) in the high nibble of `qs[j]`.
- E2M1 nibble = `(sign << 3) | magnitude_idx`, magnitudes `{0, .5, 1, 1.5, 2, 3, 4, 6}`.

Additionally, llama.cpp loads an optional per-tensor F32 companion tensor
`<name>.scale` (via a generic optional-tensor pass in `llama-model.cpp`) and applies it as
a per-tensor multiplier. `<name>.input_scale` companions are **loaded but never applied**
by current llama.cpp (verified empirically: bit-identical perplexity with and without them).

## The patch

### 1. `_fp8_to_nvfp4_pack` in `base.py` (new)

Quantizes a float32 `[out_features, in_features]` tensor to NVFP4 raw bytes, mirroring
`quantize_row_nvfp4_ref` in `ggml-quants.c`:

1. Reshape to `[R, n_super, 4, 16]`.
2. Per-sub-block scale: `amax / 6.0`.
3. **Per-tensor normalization**: `scale2 = max(block_scales) / 448.0`; divide all block
   scales by `scale2` so the largest lands exactly at e4m3's max normal (448). This keeps
   every stored scale in e4m3's normal range (avoids subnormal precision loss / underflow
   to zero for small-magnitude blocks). Guard against all-zero tensors
   (`scale2 = max(scale2, tiny)`).
4. Encode scales: `torch.float8_e4m3fn` round-trip, `view(torch.uint8) & 0x7F` → `d_ue`.
   Decode back to f32 (`d_f32`) and use the *decoded* value as the quantization divisor
   (self-consistent regardless of rounding-mode differences vs `ggml_fp32_to_ue4m3`).
   Where `d_f32 == 0`, substitute 1.0 for the division only (block quantizes to zeros).
5. Quantize: `x / (d_f32 * scale2)`, nearest-neighbor lookup into the E2M1 table
   (`np.argmin` over abs difference — first-index tie-breaking matches ggml's
   `best_index_mxfp4`), sign bit from the pre-normalized value.
6. Pack nibbles (low = first half, high = second half), assemble
   `[d[4] | qs[32]]` per super-block.
7. **Return `(raw, shape, scale2)`** — the internal `scale2` MUST be written as the
   per-tensor `.scale` companion; the packed data is meaningless without it.

### 2. `_repack_fp8_to_nvfp4` in `base.py` (new)

```python
def _repack_fp8_to_nvfp4(self, name, weight, scale, scale2, input_scale):
    new_name = self.map_tensor_name(name)
    f32 = (weight.to(torch.float32) * scale.item()).contiguous()   # FP8 dequant
    f32 = self._transform_f32_weight(name, f32)                    # arch layout hook
    raw, shape, internal_scale2 = self._fp8_to_nvfp4_pack(f32)
    self.gguf_writer.add_tensor(new_name, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
    combined = float(scale2.float().item()) * internal_scale2 if scale2.numel() else internal_scale2
    self._write_scale_tensor(new_name.replace(".weight", ".scale"),
                             torch.tensor(combined, dtype=torch.float32))
    # Intentionally no .input_scale: NVIDIA's value is an FP8 activation calibration
    # scale, not meaningful for NVFP4; llama.cpp currently loads but never applies
    # input_scale anyway (verified: identical PPL with and without). Consistent with
    # upstream PR #22356, which removes input_scale for dequantized FP8 ModelOpt tensors.
```

`checkpoint scale2` defaults to 1.0 when absent (the case for NVIDIA's FP8 tensors).

### 3. Guard change in `_generate_nvfp4_tensors` (`base.py`)

The existing guard `if scale.ndim < 2: continue` skips FP8 tensors (scalar `weight_scale`).
Replace with:

```python
use_fp8_to_nvfp4 = False
if scale.ndim == 0 and weight.dtype == torch.float8_e4m3fn \
        and scale.dtype == torch.float32 and scale.numel() == 1:
    use_fp8_to_nvfp4 = True
elif scale.ndim < 2:
    continue
```

and dispatch to `_repack_fp8_to_nvfp4` when set. The consumed `weight_scale` /
`input_scale` entries are removed from `model_tensors` as with the existing path.

### 4. `_transform_f32_weight` hook (`base.py` + `qwen.py`)

The FP8→NVFP4 path bypasses `modify_tensors`, so any arch-specific layout transforms must
be re-applied. Base class provides a no-op hook:

```python
def _transform_f32_weight(self, name: str, f32: torch.Tensor) -> torch.Tensor:
    return f32
```

`_LinearAttentionVReorderBase` in `qwen.py` overrides it to apply the same linear-attention
V-head reordering (HF grouped order → llama.cpp tiled order) that `modify_tensors` applies
on the BF16 path and `_transform_nvfp4_weight` applies on the packed path:

- `.in_proj_qkv.` — split q/k/v along dim 0, reorder V rows (`_reorder_v_heads`), re-concat.
- `.in_proj_z.` — reorder rows.
- `.out_proj.` — reorder **columns** (dim 1).
- Full-attention `self_attn.q/k/v/o` need no transform for this arch (NEOX rope, no permute)
  and pass through.

The transform runs on dequantized f32 **before** quantization, so block scales are computed
on the final layout (required for the column permutation, which crosses block boundaries).

## input_scale findings

- NVIDIA's per-tensor `input_scale` on FP8 tensors is a non-trivial FP8 activation
  calibration scalar, not a weight/output multiplier.
- Current llama.cpp loads `.input_scale` companion tensors but never applies them in the
  graph: two otherwise-identical GGUFs, with and without all 208 `input_scale` tensors,
  produce **bit-identical** perplexity.
- Decision: omit `.input_scale` on the FP8→NVFP4 path (matches upstream PR #22356's
  treatment for the FP8-dequant path). Native-NVFP4 tensors keep their checkpoint
  `input_scale` passthrough unchanged (dormant but correctly formatted).

## Results (Qwen3.6-27B, RTX 5090, llama.cpp b9775/b9859)

| File                                 | Contents                                  | Size          | PPL (wiki)         | pp512        | tg128        |
|--------------------------------------|-------------------------------------------|---------------|--------------------|--------------|--------------|
| Attn-BF16 (stock convert)            | NVFP4 FFN + BF16 attention                | 26.28 GiB     | 7.4814 ± 0.052     | 4239 t/s     | 55.6 t/s     |
| **Full NVFP4 (this patch)**          | everything NVFP4                          | **16.62 GiB** | **7.7540 ± 0.054** | **5157 t/s** | **82.4 t/s** |
| Unsloth NVFP4 (native quant, older)  | NVFP4 + BF16 in_proj_qkv/z + BF16 lm_head | 23.72 GiB     | 7.9083 ± 0.056     | 4532 t/s     | 60.4 t/s     |
| Unsloth UD-Q4_K_XL (closest size)    | Q4_K dynamic                              | 17.9 GiB      | —                  | 1299 t/s*    | 127.7 t/s*   |
| Full NVFP4 (same real-workload test) |                                           |               |                    | 1964 t/s*    | 129.6 t/s*   |

\* Real-workload numbers (long Ansible prompt, MTP speculative decoding draft-max 3),
not `llama-bench`; not comparable to the bench rows.

Key takeaways:
- The patched conversion beats the older native-NVFP4 Unsloth quant on **size, speed, and
  perplexity simultaneously**, despite double-quantizing (BF16→FP8→FP4) the tensors Unsloth
  kept at BF16. FP8 E4M3 error is negligible relative to FP4, so NVIDIA's newer ModelOpt
  calibration dominates the outcome.
- +0.27 PPL vs the BF16-attention file for a 37% size reduction — normal 4-bit quant cost.
- Prefill is ~50% faster than the size-equivalent Q4_K on Blackwell (native FP4 MMQ path);
  generation with MTP drafting is at parity.

## Publishing conventions settled

- HF repo `CodeFault/Nvidia-Qwen3.6-27B-NVFP4-GGUF`, files:
  - `Nvidia-Qwen3.6-27B-NVFP4.gguf` (full NVFP4, flagship)
  - `Nvidia-Qwen3.6-27B-Attn-BF16.gguf` (stock conversion; NVFP4 FFN + BF16 attention)
  - Quant descriptor last, "NVFP4" appearing only in the flagship filename, so
    `llama-cli -hf repo:NVFP4` and `:Attn-BF16` resolve unambiguously (llama.cpp tag
    resolution is substring matching on filenames).
- Do **not** tag the NVFP4 file as Q4_K anywhere; GGUF `general.file_type` and the
  filename carry the truth. "Q4-class size" belongs in card prose only.
- Model card notes: `.input_scale` omitted (unused by llama.cpp; FP8-calibrated);
  MTP layer intentionally BF16; requires an NVFP4-capable llama.cpp build; fastest on
  Blackwell, runs elsewhere via dequant paths.

## Upstreaming notes

- Reference upstream PR #22356 (removes `input_scale` for dequantized FP8 ModelOpt
  tensors; introduced `_write_scale_tensor`) and issue #22346 (mixed FP8/NVFP4 ModelOpt
  checkpoint support) — this patch extends the same policy line from
  "dequantize FP8 → BF16" to "re-quantize FP8 → NVFP4".
- The `_transform_f32_weight` hook fixes a general blind spot: any repack path that
  bypasses `modify_tensors` silently drops arch-specific layout transforms. Any arch with
  weight transforms needs an override.
- Applies to every NVIDIA mixed FP8/NVFP4 ModelOpt checkpoint, not just this model.
