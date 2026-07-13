# Models

## Dense

1-2 B:

- https://huggingface.co/unsloth/LFM2.5-1.2B-Instruct-GGUF
- https://huggingface.co/unsloth/LFM2.5-1.2B-Thinking-GGUF

3-4 B:

- https://huggingface.co/Jackrong/Negentropy-claude-opus-4.7-4B-GGUF
- https://huggingface.co/Jackrong/Qwen3.5-4B-Neo-GGUF
- https://huggingface.co/ManniX-ITA/Qwen3.5-4B-MicroCoder-GGUF
- https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF
- https://huggingface.co/unsloth/Qwen3.5-4B-GGUF
- https://huggingface.co/unsloth/granite-4.1-3b-GGUF

8-9 B:

- https://huggingface.co/GestaltLabs/Ornstein-3.5-9B-V2-GGUF
- https://huggingface.co/Jackrong/Negentropy-claude-opus-4.7-9B-GGUF
- https://huggingface.co/Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF
- https://huggingface.co/Jackrong/Qwen3.5-9B-Neo-GGUF
- https://huggingface.co/Jackrong/Qwopus3.5-9B-Coder-GGUF
- https://huggingface.co/Tesslate/OmniCoder-9B-GGUF
- https://huggingface.co/Zyphra/ZAYA1-8B
- https://huggingface.co/unsloth/Ministral-3-8B-Instruct-2512-GGUF
- https://huggingface.co/unsloth/Ministral-3-8B-Reasoning-2512-GGUF
- https://huggingface.co/unsloth/Qwen3.5-9B-GGUF
- https://huggingface.co/unsloth/granite-4.1-8b-GGUF

14 B:

- https://huggingface.co/unsloth/Ministral-3-14B-Instruct-2512-GGUF
- https://huggingface.co/unsloth/Ministral-3-14B-Reasoning-2512-GGUF

27-31 B:

- https://huggingface.co/Jackrong/Qwopus3.6-27B-v1-preview-GGUF
- https://huggingface.co/unsloth/Qwen3.5-27B-GGUF
- https://huggingface.co/unsloth/Qwen3.6-27B-GGUF
- https://huggingface.co/unsloth/gemma-4-31B-it-GGUF
- https://huggingface.co/unsloth/granite-4.1-30b-GGUF
- https://huggingface.co/zlaabsi/Qwen3.6-27B-OTQ-GGUF

## MoE

5-8 B & 1-2 AB:

- https://huggingface.co/arcee-ai/Trinity-Nano-Preview-GGUF
- https://huggingface.co/unsloth/LFM2.5-8B-A1B-GGUF
- https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF

8 B & 4 AB:

- https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF

19-35 B & 3-4 AB:

- https://huggingface.co/Arki05/North-Mini-Code-1.0-GGUF
- https://huggingface.co/Ayodele01/gemma-4-19b-a4b-it-REAP-GGUF
- https://huggingface.co/Ayodele01/gemma-4-21b-a4b-it-REAP-GGUF
- https://huggingface.co/Jackrong/Qwopus3.6-35B-A3B-v1-GGUF
- https://huggingface.co/arcee-ai/Trinity-Mini-GGUF
- https://huggingface.co/mradermacher/Qwen3.6-28B-REAP-i1-GGUF
- https://huggingface.co/mudler/GLM-4.7-Flash-APEX-GGUF
- https://huggingface.co/mudler/Nemotron-3-Nano-30B-A3B-APEX-GGUF
- https://huggingface.co/mudler/Qwen3.6-35B-A3B-APEX-GGUF
- https://huggingface.co/mudler/gemma-4-26B-A4B-it-APEX-GGUF
- https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF
- https://huggingface.co/unsloth/GLM-4.7-Flash-REAP-23B-A3B-GGUF
- https://huggingface.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF
- https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF
- https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF
- https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF


# lm_eval

Instruction Following

- ifeval — the canonical instruction-following benchmark you're already running

Coding

- humaneval — the classic Python function completion benchmark (164 problems)
- humaneval_plus — extended version with more test cases for stricter scoring
- mbpp — mostly basic Python programming problems (374 tasks)
- mbpp_plus — stricter variant of MBPP

Reasoning (general)

- bbh / bbh_cot_fewshot — BIG-Bench Hard, 23 challenging reasoning subtasks with chain-of-thought; this is the most comprehensive single reasoning suite available
- bbh_cot_zeroshot — same tasks but zero-shot CoT, more reflective of how you'd actually use the model
- gpqa_diamond_cot_zeroshot — graduate-level science reasoning, very hard, used on Open LLM Leaderboard v2

Math / Quantitative Reasoning

- gsm8k_cot — grade school math with chain-of-thought, the standard math benchmark
- gsm8k_cot_zeroshot — zero-shot variant
- hendrycks_math — harder competition math, broken into algebra/geometry/number theory/etc subtasks

Knowledge + Broad Coverage

- mmlu_pro — harder than vanilla MMLU, uses generate_until instead of multiple-choice, includes computer_science and engineering subtasks directly relevant to you
- arc_challenge — science reasoning, still widely cited


Roughly, from fastest to slowest:

- gpqa_diamond_cot_zeroshot — 198 questions
- arc_challenge — ~1,172 questions, multiple-choice log-likelihood (fast scoring)
- ifeval — 541 questions but generates long responses
- gsm8k_cot_zeroshot — 1,319 questions with CoT generation
- gsm8k_cot — same as above but 8-shot adds prompt overhead
- humaneval / humaneval_plus — 164 questions but code execution
- mbpp / mbpp_plus — ~500 questions but code execution adds time
- bbh_cot_fewshot / bbh_cot_zeroshot — 23 subtasks × ~250 questions each = ~5,750 total
- hendrycks_math — ~12,500 questions with long CoT responses
- mmlu_pro — ~12,000 questions with generation


# TODO

Token generation at fill amount (10k increments).

- 5-50k: inc=5k, n=10
- 60-100k: inc=10k, n=5
- 120-200k: inc=20k, n=5
- 260k: n=1

Properties:

- Mean KLD
- Median KLD
- PPL
- P90 KLD
- P99.9 KLD

More Tests:

Knowledge:

- MMLU-Redux
- C-Eval
- SuperGPQA

Instruction Following:

- IFBench
- MultiChallenge

Long Context:

- AA-LCR
- LongBench v2
- NL2Repo

STEM & Reasoning:

- AIME25
- AIME26
- HLE w/ CoT

Coding:

- SWE-bench Verified
- SWE-bench Pro
- Terminal Bench 2
- Terminal Bench 2.1
- LiveCodeBench v6
- CodeForces
- OJBench
- FullStackBench en

General Agent:

- BFCL-V4
- TAU2-Bench
- VITA-Bench
- DeepPlanning

Search Agent:

- HLE w/ tool
- BrowseComp
- WideSearch
- Seal-0
- DeepSearchQA
