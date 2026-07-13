Convert model to BF16:

```bash
podman run --rm -it \
	--network=none \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	ghcr.io/ggml-org/llama.cpp:full -c \
	--outtype bf16 \
	/data/huggingface/hub/models--unsloth--Qwen3.6-27B-NVFP4/snapshots/890bdef7a42feba6d83b6e17a03315c694112f2a \
	--outfile /data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-20260531-NVFP4.gguf
# Size: 25476MB
```

```bash
podman run --rm -it \
	--network=none \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	-v ~/Personal/Projects/llm/llm-testing/qwen36-27b-nvfp4-unsloth/base.py:/app/conversion/base.py \
	ghcr.io/ggml-org/llama.cpp:full -c \
	--outtype bf16 \
	/data/huggingface/hub/models--unsloth--Qwen3.6-27B-NVFP4/snapshots/c262d1457b78b404591e4440b752c5e31fec2661 \
	--outfile /data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-BF16.gguf
# NVFP4-BF16
# Size: 33134MB
# PPL = 7.3702 +/- 0.05052
```

```bash
podman run --rm -it \
	--network=none \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	-v ~/Personal/Projects/llm/llm-testing/qwen36-27b-nvfp4-unsloth/base.py:/app/conversion/base.py \
	ghcr.io/ggml-org/llama.cpp:full -c \
	--fp8-as-q8 \
	--outtype bf16 \
	/data/huggingface/hub/models--unsloth--Qwen3.6-27B-NVFP4/snapshots/c262d1457b78b404591e4440b752c5e31fec2661 \
	--outfile /data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-Q8.gguf
# NVFP4-Q8 (r4)
# Size: 23173MB
# PPL = 7.3792 +/- 0.05057
#|humaneval|      1|create_test|     0|pass@1|   |0.8049|±  | 0.031|
#|humaneval|      1|create_test|     0|pass@1|   |0.8293|±  |0.0295|
#|humaneval|      1|create_test|     0|pass@1|   |0.8232|±  |0.0299|
```

Debug layers:

```bash
podman run --rm -it \
	--network=none \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	--entrypoint= \
	ghcr.io/ggml-org/llama.cpp:full \
	python3 gguf-py/gguf/scripts/gguf_dump.py \
	/data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-20260710-NVFP4.gguf \
	| grep -iE "attn_q|linear_attn|ssm|output|mtp|nextn|attn_k|attn_v|ffn_gate|ffn_up|ffn_down|token_embd"
```

Quantize model to NVFP4:

```bash
~/Downloads/llama.cpp-dev/build-cuda/bin/llama-quantize \
	--tensor-type 'blk\.64\.attn_q\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_k\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_v\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_output\.weight=bf16' \
	--tensor-type "\.attn_q\.weight=nvfp4" \
	--tensor-type "\.attn_k\.weight=nvfp4" \
	--tensor-type "\.attn_v\.weight=nvfp4" \
	--tensor-type "\.attn_output\.weight=nvfp4" \
	--tensor-type "\.attn_qkv\.weight=nvfp4" \
	--tensor-type "\.ssm_out\.weight=nvfp4" \
	--tensor-type "blk\.5[6-9]\.ffn_(gate|up|down)\.weight=nvfp4" \
	--tensor-type "blk\.6[0-3]\.ffn_(gate|up|down)\.weight=nvfp4" \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-BF16.gguf \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r1.gguf \
	COPY
# NVFP4-r1
# Size: 21859MB
# PPL = 7.6055 +/- 0.05269
#|humaneval|      1|create_test|     0|pass@1|   |0.8171|±  |0.0303|
#|humaneval|      1|create_test|     0|pass@1|   |0.8171|±  |0.0303|
#|humaneval|      1|create_test|     0|pass@1|   |0.8232|±  |0.0299|
```

```bash
~/Downloads/llama.cpp-dev/build-cuda/bin/llama-quantize \
  --tensor-type 'blk\.64\.attn_q\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_k\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_v\.weight=bf16' \
  --tensor-type 'blk\.64\.attn_output\.weight=bf16' \
  --tensor-type 'output\.weight=nvfp4' \
	--tensor-type "\.attn_q\.weight=nvfp4" \
	--tensor-type "\.attn_k\.weight=nvfp4" \
	--tensor-type "\.attn_v\.weight=nvfp4" \
	--tensor-type "\.attn_output\.weight=nvfp4" \
	--tensor-type "\.attn_qkv\.weight=nvfp4" \
	--tensor-type "\.ssm_out\.weight=nvfp4" \
	--tensor-type "blk\.5[6-9]\.ffn_(gate|up|down)\.weight=nvfp4" \
	--tensor-type "blk\.6[0-3]\.ffn_(gate|up|down)\.weight=nvfp4" \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-BF16.gguf \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r5.gguf \
	COPY
# NVFP4-r5
# Size: 20031MB
# PPL = 7.7123 +/- 0.05332
#|humaneval|      1|create_test|     0|pass@1|   |0.8049|±  | 0.031|
#|humaneval|      1|create_test|     0|pass@1|   |0.8232|±  |0.0299|
#|humaneval|      1|create_test|     0|pass@1|   |0.8354|±  | 0.029|
```

```bash
~/Downloads/llama.cpp-dev/build-cuda/bin/llama-quantize \
	--allow-requantize \
	--tensor-type 'blk\.64\.attn_q\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_k\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_v\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_output\.weight=bf16' \
	--tensor-type "\.attn_qkv\.weight=nvfp4" \
	--tensor-type "\.ssm_out\.weight=nvfp4" \
	--tensor-type "blk\.5[6-9]\.ffn_(gate|up|down)\.weight=nvfp4" \
	--tensor-type "blk\.6[0-3]\.ffn_(gate|up|down)\.weight=nvfp4" \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-Q8.gguf \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-A.gguf \
	COPY
# NVFP4-A (r6)
# Size: 20090MB
# PPL = 7.5789 +/- 0.05260
#|humaneval|      1|create_test|     0|pass@1|   |0.8171|±  |0.0303|
#|humaneval|      1|create_test|     0|pass@1|   |0.8293|±  |0.0295|
#|humaneval|      1|create_test|     0|pass@1|   |0.8354|±  | 0.029|
```

```bash
~/Downloads/llama.cpp-dev/build-cuda/bin/llama-quantize \
	--allow-requantize \
	--tensor-type 'blk\.64\.attn_q\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_k\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_v\.weight=bf16' \
	--tensor-type 'blk\.64\.attn_output\.weight=bf16' \
	--tensor-type "\.attn_q\.weight=nvfp4" \
	--tensor-type "\.attn_k\.weight=nvfp4" \
	--tensor-type "\.attn_v\.weight=nvfp4" \
	--tensor-type "\.attn_output\.weight=nvfp4" \
	--tensor-type "blk\.5[6-9]\.ffn_(gate|up|down)\.weight=nvfp4" \
	--tensor-type "blk\.6[0-3]\.ffn_(gate|up|down)\.weight=nvfp4" \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-Q8.gguf \
	/mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r7.gguf \
	COPY
# NVFP4-r7
# Size: 21265MB
# PPL = 7.5284 +/- 0.05213
#|humaneval|      1|create_test|     0|pass@1|   |0.8293|±  |0.0295|
#|humaneval|      1|create_test|     0|pass@1|   |0.8049|±  | 0.031|
#|humaneval|      1|create_test|     0|pass@1|   |0.8171|±  |0.0303|
```

Sanity test:

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-20260531-NVFP4.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-20260710-NVFP4.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

Test PPL on quantizations:

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-20260531-NVFP4.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.9083 +/- 0.05648
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-BF16.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.3702 +/- 0.05052
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-Q8.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.3792 +/- 0.05057
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r1.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.6055 +/- 0.05269
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r5.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.7123 +/- 0.05332
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r6.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.5789 +/- 0.05260
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4-r7.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.5284 +/- 0.05213
```

Upload quantizations:

```bash
./bin/hf upload \
	CodeFault/Unsloth-Qwen3.6-27B-NVFP4-GGUF \
	/data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/ \
	--include "Unsloth-Qwen3.6-27B-NVFP4-Q8.gguf" \
	--include "Unsloth-Qwen3.6-27B-NVFP4-A.gguf"
```
