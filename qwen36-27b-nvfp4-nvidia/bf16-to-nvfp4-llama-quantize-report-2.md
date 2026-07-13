# BF16 → NVFP4 Re-quantization via `llama-quantize`

## Summary

Follow-up to the earlier FP8→NVFP4 converter patch (`convert_hf_to_gguf.py`, "revision A").
That approach worked but lived in the wrong place architecturally: it unconditionally
re-quantized FP8 tensors during conversion, which upstream would not want as default
behavior for all models.

This session moved the capability to `llama-quantize`, where per-tensor type decisions
belong. Result: the stock BF16 conversion (`convert_hf_to_gguf.py`, unmodified) followed by
a patched `llama-quantize` with `--tensor-type ...=nvfp4` overrides and a `COPY` ftype
produces a fully-NVFP4 GGUF ("revision E") that matches or beats the converter-patch
approach on every metric.

Test model throughout: `nvidia/Qwen3.6-27B-NVFP4` (hybrid full-attention + linear-attention,
MTP layer at blk.64), RTX 5090, llama.cpp master ~b9775–b9859.

## Key insight that made this possible

The stock FP8→BF16 dequant conversion is **lossless and complete** for re-quantization
purposes:

- BF16 exactly represents every FP8 E4M3 value (wider mantissa, containing exponent range).
- The `weight_scale` dequant multiply is already baked into the BF16 values.
- Arch-specific layout transforms (linear-attention V-head reordering via `modify_tensors`)
  are already applied in the BF16 GGUF.
- `input_scale` is dropped, but llama.cpp never applies it anyway (verified previously:
  bit-identical PPL).
- The NVFP4 quantizer needs no knowledge of the FP8 origin — it operates on F32 input.

So `llama-quantize` can re-quantize BF16→NVFP4 fully agnostic to source encoding. The
user supplies `--tensor-type` patterns targeting the FP8-origin tensors (derivable from
the checkpoint's `hf_quant_config.json`).

## llama.cpp changes (3 patches, all in `src/llama-quant.cpp` except noted)

### Patch 1: `--tensor-type` overrides were dead under COPY ftype

Two guards blocked the path:

1. In `llama_tensor_get_type`, the tensor-type override check was nested inside
   `if (!params->pure && ggml_is_quantized(default_type))`. With `COPY`
   (default_type = F32) or `BF16` ftype, overrides were never even checked.
   Fixed by restructuring: check overrides unconditionally (setting `manual = true`
   on match), fall through to standard mixture logic only if `!manual` and the old
   condition holds. `tensor_type_fallback` still runs on the result.

2. `tensor_allows_quantization` returned false immediately when `params->only_copy`
   was set (COPY sets it in `quantize.cpp`), so no tensor ever reached type selection.
   Fixed by checking the tensor-type override patterns before the only_copy early
   return: if a pattern matches the tensor name, return true.

Everything downstream already worked: `parse_ggml_type("nvfp4")` resolves via the
type-traits name, and `ggml_quantize_chunk` already dispatches
`GGML_TYPE_NVFP4 → quantize_nvfp4 → quantize_row_nvfp4_ref` (`ggml/src/ggml-quants.c`).

### Patch 2: per-tensor `.scale` companion emission for NVFP4 (the important one)

**Why.** `quantize_row_nvfp4_ref` maps each 16-element sub-block scale (`amax/6`)
directly into UE4M3 with no per-tensor normalization. Block-amax histogram of the
attention tensors showed **99.9% of blocks** have `amax/6` below UE4M3's minimum
normal (2⁻⁶) — nearly all block scales get stored as subnormals (fixed 2⁻⁹ steps,
degraded relative precision), and ~49k blocks (~0.01%) underflow to zero entirely
(nonzero weights destroyed). The Python converter patch (revision A) avoided this by
normalizing all block scales so the max lands at 448 (E4M3 max normal) and carrying
the residual factor in a per-tensor F32 companion tensor `<name>.scale`, which
llama.cpp already loads and applies generically (`llama-model.cpp` optional-tensor
pass).

**What.** In `llama_model_quantize_impl`:

- Added `bool write_nvfp4_scale = false` to `tensor_metadata`.
- Preliminary loop: when a tensor will be quantized to NVFP4 (target NVFP4, current
  type != NVFP4), register a 1-element F32 tensor named `<name>.weight → <name>.scale`
  in the same split's gguf context, immediately after the parent
  (`gguf_add_tensor`; tensor structs allocated from a small `no_alloc` ggml context).
  Guarded against name collision with existing tensors in `ml.weights_map`.
  Registration order = data write order, so the companion is adjacent to its parent.
- Main loop, before quantization: compute `nvfp4_tensor_scale = global_amax / 6.0f / 448.0f`
  (guard amax==0 → 1.0f), divide the F32 buffer by it (copying out of mmap'd memory
  first if `f32_data` aliases `tensor->data`), then quantize normally with the
  unmodified `quantize_row_nvfp4_ref`.
- After writing parent tensor data: `gguf_set_tensor_data` + write the 4-byte scale +
  alignment padding for the companion.

This reproduces revision A's encoding (all block scales in E4M3 normal range,
residual in companion) through stock ggml quantization code. Companion values for
these tensors land around 2e-4 (measured: A's blk.0.attn_qkv.scale = 0.00016785).

**Deliberately NOT done:** an underflow guard inside `quantize_row_nvfp4_ref`
(clamping zero-rounded scales to UE4M3 min subnormal) was drafted but rejected to
keep the E-vs-A comparison clean; the pre-scale makes it moot for these tensors anyway.

## The command (revision E)

```bash
llama-quantize \
  --tensor-type 'blk\.64\.attn_q\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_k\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_v\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_output\.weight=bf16' \
  --tensor-type 'attn_qkv\.weight=nvfp4' \
  --tensor-type 'attn_gate\.weight=nvfp4' \
  --tensor-type 'ssm_out\.weight=nvfp4' \
  --tensor-type 'attn_q\.weight=nvfp4' \
  --tensor-type 'attn_k\.weight=nvfp4' \
  --tensor-type 'attn_v\.weight=nvfp4' \
  --tensor-type 'attn_output\.weight=nvfp4' \
  Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf  output.gguf  COPY
```

Patterns are regex (`std::regex_search`), first match wins — blk.64 BF16 exclusions
must precede the wildcards. The 7 wildcard patterns cover all 208 FP8-origin tensors
(48 linear-attn layers × qkv/gate/out + 16 full-attn layers × q/k/v/o). blk.64 (MTP
draft layer) is kept BF16: quantizing it cost ~5% speculative-decoding acceptance at
draft position 1 (worse deeper) for no size benefit worth having.

## Revision history & results (wiki PPL; HumanEval means over multiple runs)

| Rev       | What                                                  | Size     | PPL    | HumanEval      | Notes                            |
|-----------|-------------------------------------------------------|----------|--------|----------------|----------------------------------|
| BF16-Attn | stock conversion (NVFP4 FFN + BF16 attn)              | 26.3 GiB | 7.4814 | ~0.835         | ground truth                     |
| A         | converter patch (Python FP8→NVFP4, .scale companions) | 17.9 GB* | 7.7540 | ~0.837         | published                        |
| B         | llama-quantize, incl. blk.64, no companions           | 17.7 GB* | 7.5949 | —              | blk.64 quant hurt MTP acceptance |
| C         | B + blk.64 kept BF16                                  | 17.9 GB* | 7.5949 | ~0.800         | best PPL; HumanEval gap vs A     |
| E         | C + Patch 2 (pre-scale + .scale companions)           | ~17.9 GB | 7.6619 | 0.8415 (1 run) | HumanEval+ 0.7805                |

\* `ls --block-size=MB` figures.

**Findings along the way:**

- A and C are two *different, individually-valid* NVFP4 encodings of the same weights.
  A's `.scale` companions are load-bearing (llama.cpp multiplies them in);
  transplanting A's scales onto C's self-consistent weights (revision D experiment)
  multiplied attention outputs by ~1.7e-4 and produced garbage — expected physics,
  not a script bug.
- Encoding tradeoff, empirically: subnormal-range block scales (C) measured slightly
  better on wiki PPL; normal-range scales + companion (A/E) measured ~0.04 better on
  HumanEval. E's single run landed on A's cluster (0.8415 vs A ~0.837, C ~0.800),
  strongly suggesting the scale encoding was the mechanism. **E needs 2–3 more
  HumanEval runs to confirm** (these evals bounce; σ≈0.03).
- HumanEval variance across runs is large; PPL is the more stable discriminator.
  ARC-Challenge showed no difference between any revisions.

## Publishing decisions

- E replaces the published `-A` file (same filename). Card changelog line:
  "regenerated via llama-quantize path; PPL 7.75→7.66". Future revisions will use
  r1/r2/r3 suffixes.
- File descriptions (final):
  - `Nvidia-Qwen3.6-27B-NVFP4-A.gguf`: The FFN and attention layers are NVFP4
    quantized. The MTP draft layer is preserved at BF16. This was generated from
    BF16-Attn using a modified `llama-quantize` to re-quantize the BF16-upcast
    attention layers to NVFP4.
  - `Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf`: The NVFP4 FFN layers are preserved,
    while the FP8 attention layers are upcast to BF16. This is the default
    conversion to BF16 because GGUF files do not support FP8. This was generated
    using `convert_hf_to_gguf.py`.
- Verified: ggml has **no FP8 tensor type** (checked the type-traits table). Adding
  one would be a new ggml type (enum, traits, CPU+CUDA kernels), not a converter
  feature — noted as a possible future session, of questionable value since
  FP8→NVFP4 measured better than keeping BF16-class precision (older Unsloth
  comparison).

## Tooling written this session

- `block_amax_histogram.py` — classifies per-16-element-block amax of BF16 tensors
  against UE4M3 thresholds (normal / subnormal / underflow / zero). Produced the
  99.9%-subnormal finding.
- `copy_scale_tensors.py` — copies `.scale` companions between GGUFs (revision D
  experiment). Final version uses `field.contents()` + `writer.add_key_value()`
  (the `gguf_new_metadata.py` pattern) for KV replay; earlier attempts that
  reconstructed KV from `field.parts` were buggy (per-element parts layout).
  The D experiment's "corruption" turned out to be semantic (wrong scales), and the
  gguf_new_metadata-pattern version was likely already mechanically correct.
- `inspect_kv.py` — dumps GGUFReader `field.parts` layout; used to debug the above.

## Open items for next session

1. Confirm E's HumanEval with 2–3 more runs (expect ~0.84 cluster if real).
2. Upstream PR for Patches 1+2: `--tensor-type` under COPY/non-quantized ftypes, and
   NVFP4 companion-scale emission. Narrative: comes with measurements (subnormal
   histogram, A/C/E eval deltas). Reference upstream PR #22356 and issue #22346 for
   the policy lineage. Consider whether companion emission should be flag-gated
   (`--nvfp4-scale-companion`?) or default-on for NVFP4 targets.
3. Possibly: propose the `_transform_f32_weight` hook + FP8 findings from the
   original converter-patch report upstream as documentation, even though the
   converter patch itself is superseded.
