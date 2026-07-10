Convert model to BF16:

```bash
podman run --rm -it \
	--network=host \
	--userns=keep-id \
	-v /mnt/data1/llm:/data \
	ghcr.io/ggml-org/llama.cpp:full -c \
	/data/huggingface/hub/models--unsloth--Qwen3.6-27B-NVFP4/snapshots/890bdef7a42feba6d83b6e17a03315c694112f2a \
	--outfile /data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4.gguf \
	--outtype bf16
```

Sanity test:

```bash
/opt/llama.cpp-cuda/bin/llama-cli \
	-dev CUDA0 \
	-lv 3 -st --perf \
	-f /mnt/data1/llm/data/test-prompt.txt \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4.gguf \
	--temp 0.1 --repeat-penalty 1.1 --spec-type draft-mtp --spec-draft-n-max 3
```

Test PPL on quantizations:

```bash
/opt/llama.cpp-cuda/bin/llama-perplexity \
	-dev CUDA0 \
	-m /mnt/data1/llm/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/Unsloth-Qwen3.6-27B-NVFP4.gguf \
	-f /mnt/data1/llm/data/Salesforce--wikitext/wikitext-2-raw-v1-test.txt
# PPL = 7.9083 +/- 0.05648
```

Upload quantizations:

```bash
#./bin/hf upload \
#	CodeFault/Unsloth-Qwen3.6-27B-NVFP4-GGUF \
#	/data/models/CodeFault--Unsloth-Qwen3.6-27B-NVFP4-GGUF/ \
#	--include "Unsloth-Qwen3.6-27B-NVFP4.gguf"
```
