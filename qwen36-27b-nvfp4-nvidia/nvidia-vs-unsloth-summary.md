# Qwen3.6-27B-NVFP4: Nvidia vs Unsloth Checkpoint Layer Differences

Source: `qwen36-27b-nvfp4-safetensors-diff-unnorm.txt` (2,116 differing tensors of 3,106 total).
Everything not listed in the diff is identical between the two checkpoints — norms, embeddings,
the linear-attention conv/dt/A/norm tensors, and the entire blk.64 MTP draft layer (which does
not appear in the diff at all).

## 1. Different NVFP4 serialization conventions — FFN, all 64 layers

Both checkpoints quantize the MLPs (`gate_proj`, `up_proj`, `down_proj`) to NVFP4, but with
different tensor layouts:

- **Nvidia (ModelOpt-style):** `weight` as U8 (packed FP4, half-width last dim, e.g.
  `[17408, 2560]`), `weight_scale_2` F32 scalar, plus `input_scale` F32 scalar.
- **Unsloth (compressed-tensors-style):** `weight_packed` U8 (same packed shape),
  `weight_global_scale` F32 `[1]`, `input_global_scale` F32 `[1]`.

Same data model — packed FP4 + block scales + a global scale — just different tensor names,
and Unsloth's global scales are shape-`[1]` tensors instead of scalars.

## 2. FP8 vs NVFP4 for out-projections — a real precision difference

For `linear_attn.out_proj` (48 linear-attention layers) and all four `self_attn`
q/k/v/o projections (16 full-attention layers: 3, 7, 11, ..., 63):

- **Nvidia:** FP8 E4M3 `weight` with scalar F32 `weight_scale` + `input_scale`.
- **Unsloth:** NVFP4 — `weight_packed` U8 at half width, block-wise `weight_scale` in
  F8_E4M3 (e.g. `[5120, 384]`), plus `weight_global_scale` / `input_global_scale`.

The tensors targeted as FP8-origin by the `--tensor-type ...=nvfp4` patterns in the
llama-quantize pipeline (Nvidia checkpoint) are already NVFP4 in Unsloth's checkpoint.

## 3. FP8 vs BF16 for linear-attention in-projections — 48 layers

`linear_attn.in_proj_qkv` and `linear_attn.in_proj_z` are FP8 E4M3 (+ per-tensor F32
scales) in Nvidia's checkpoint but plain unquantized BF16 in Unsloth's. These are the
only weight tensors where shapes match (✓) but dtype differs.

## 4. lm_head

- **Nvidia:** NVFP4 — U8 `[248320, 2560]` packed, F8_E4M3 block scales `[248320, 320]`,
  `weight_scale_2` F32, `input_scale` F32.
- **Unsloth:** full BF16 `[248320, 5120]`.

## 5. Input scales

Nvidia carries `input_scale` on every quantized projection; Unsloth drops them entirely
in favor of `input_global_scale` on its NVFP4 tensors — consistent with the earlier
finding that llama.cpp never applies `input_scale` anyway (bit-identical PPL).

## Net comparison

| Component                        | Nvidia            | Unsloth                     |
|----------------------------------|-------------------|-----------------------------|
| MLP (all 64 layers)              | NVFP4 (ModelOpt)  | NVFP4 (compressed-tensors)  |
| linear_attn.in_proj_qkv / z (48) | FP8 E4M3          | BF16                        |
| linear_attn.out_proj (48)        | FP8 E4M3          | NVFP4                       |
| self_attn q/k/v/o (16 layers)    | FP8 E4M3          | NVFP4                       |
| lm_head                          | NVFP4             | BF16                        |
| MTP layer (blk.64), norms, etc.  | identical         | identical                   |

Unsloth's attention is *more* aggressively quantized in places (out_proj and self_attn
at NVFP4 vs Nvidia's FP8) while being *less* quantized at in_proj_qkv/z and lm_head.
