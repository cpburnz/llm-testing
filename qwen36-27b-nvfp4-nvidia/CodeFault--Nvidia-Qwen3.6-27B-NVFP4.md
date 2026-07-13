Convert model to BF16:

```bash
podman run --rm -it \
	--network=host \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	ghcr.io/ggml-org/llama.cpp:full -c \
	/data/huggingface/hub/models--nvidia--Qwen3.6-27B-NVFP4/snapshots/0893e1606ff3d5f97a441f405d5fc541a6bdf404 \
	--outfile /data/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf \
	--outtype bf16
```

```bash
podman run --rm -it \
	--network=host \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	-v ~/Downloads/llama.cpp-dev/conversion/base.py:/app/conversion/base.py \
	-v ~/Downloads/llama.cpp-dev/conversion/qwen.py:/app/conversion/qwen.py \
	ghcr.io/ggml-org/llama.cpp:full -c \
	/data/huggingface/hub/models--nvidia--Qwen3.6-27B-NVFP4/snapshots/0893e1606ff3d5f97a441f405d5fc541a6bdf404 \
	--outfile /data/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-R1.gguf \
	--outtype bf16
```

Quantize model to NVFP4:

```bash
~/Downloads/llama.cpp-dev/build-cuda/bin/llama-quantize \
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
  /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf \
  /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-A.gguf \
  COPY
```

Sanity test:

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-R1.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-A.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

Test PPL on quantizations:

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.4814 +/- 0.05157
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-R1.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.7540 +/- 0.05396
```

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/Nvidia-Qwen3.6-27B-NVFP4-A.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.6619 ± 0.05299
```

Upload quantizations:

```bash
./bin/hf upload \
	CodeFault/Nvidia-Qwen3.6-27B-NVFP4-GGUF \
	/data/models/CodeFault--Nvidia-Qwen3.6-27B-NVFP4-GGUF/ \
	--include "Nvidia-Qwen3.6-27B-NVFP4-BF16-Attn.gguf" \
	--include "Nvidia-Qwen3.6-27B-NVFP4-A.gguf"
```
