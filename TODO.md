# lm_eval

Instruction Following

- ifeval — the canonical instruction-following benchmark you're already running

Coding

- humaneval — the classic Python function completion benchmark (164 problems)
- humaneval_plus — extended version with more test cases for stricter scoring
- mbpp — mostly basic Python programming problems (374 tasks)
- mbpp_plus — stricter variant of MBPP
- humaneval_infilling — tests fill-in-the-middle code completion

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
- mbpp / mbpp_plus — ~500 questions but code execution adds time
- humaneval / humaneval_plus — 164 questions but code execution
- bbh_cot_fewshot / bbh_cot_zeroshot — 23 subtasks × ~250 questions each = ~5,750 total
- mmlu_pro — ~12,000 questions with generation
- hendrycks_math — ~12,500 questions with long CoT responses
- humaneval_infilling — depends on variant but infilling tasks tend to be slow


# TODO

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

- HLE w/ CoT

Coding:

- SWE-bench Verified
- SWE-bench Pro
- Terminal Bench 2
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
