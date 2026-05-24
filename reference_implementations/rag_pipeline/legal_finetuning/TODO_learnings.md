# TODO — Learnings from LLM-Finetuning Project

Things to study, try, and integrate from `/Users/siva/Desktop/GIT_PROJECTS/LLM-Finetuning`.

---

## To Study (Concepts)

- [ ] **7 LoRA targets vs 2** — Project targets q_proj, k_proj, v_proj, o_proj + gate_proj, up_proj, down_proj (all attention + FFN layers). We only used q_proj + v_proj. More targets = more capacity but slower. Read `finetuning/config/training.yaml` for config.

- [ ] **LLM-as-Judge evaluation** — Uses Nemotron 9B to score summaries on 4 dimensions: coverage (30%), specificity (20%), consistency (40%), conciseness (10%). Much more meaningful than ROUGE alone. See `eval/eval_and_analysis.py`.

- [ ] **GRPO (Group Relative Policy Optimization)** — RL-based training. Instead of imitating reference summaries (SFT), generates K=4 candidates, scores each with LLM judge, updates policy to favor high-reward candidates. See `finetuning/train_grpo.py`.

- [ ] **GGUF export for llama.cpp** — Convert fine-tuned model to quantized GGUF format for fast inference on CPU/Metal. See `finetuning/export_gguf.py`.

- [ ] **Embedding similarity metric** — Uses BAAI/bge-m3 (1024-dim) cosine similarity between reference and generated. Robust to paraphrasing, complements ROUGE. See `eval/eval_and_analysis.py`.

- [ ] **Data quality filtering with LLM judge** — Before training, score all training data with Nemotron. Keep only coverage ≥4 AND specificity ≥4. Reduces 18,490 → ~2,000 high-quality samples. See `finetuning/prepare_data.py`.

- [ ] **Synthetic data generation** — Use a larger LLM to generate additional training summaries. Tier 1: enrich existing. Tier 2: generate from scratch. See `finetuning/SYNTHETIC_DATA_EXPERIMENT.md`.

---

## To Try (Hands-on)

- [ ] **Add more LoRA targets to our script** — Change `target_modules=["q_proj", "v_proj"]` to `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` and compare results.

- [ ] **Implement LLM-as-Judge in our eval** — Add a judge function that calls an LLM API to score coverage, specificity, consistency, conciseness. Store scores in run_history.json.

- [ ] **Export our fine-tuned model to GGUF** — Use `export_gguf.py` pattern to convert our Qwen3 4B adapter to GGUF for fast local inference.

- [ ] **Build agentic pipeline for long documents** — LangGraph state machine: route by length → direct summarize OR chunk → summarize each → merge. See `serving/api_service/agents/`.

- [ ] **Try rank=32 instead of rank=16** — Project uses rank=32, alpha=64. May give better results at cost of larger adapter and slower training.

- [ ] **Sort training data by token length** — Project does this for stable GPU memory usage. Simple change, may avoid OOM issues.

- [ ] **Remove Qwen3 think tags** — Project customizes chat template to remove `<think>` blocks. Saves tokens for summarization.

---

## To Integrate (Into our project)

- [ ] **Centralized prompts.yaml** — Single file for all prompts (train + eval + serve). We currently have prompts scattered. See `finetuning/config/prompts.yaml`.

- [ ] **Stratified test set** — Project uses 50 short + 30 medium + 20 long (100 total). Our eval uses random 40 cases. Stratify by document length.

- [ ] **Error analysis notebook** — Project has `error_analysis.ipynb` that filters low-score samples and classifies error patterns. Add to our project.

- [ ] **WandB integration** — Project logs to WandB for experiment tracking. We use JSON. Consider adding WandB for better visualization.

- [ ] **Docker deployment** — Project has docker-compose with Phoenix observability. Study the stack: FastAPI + LangGraph + llama.cpp + Gradio.

---

## To Read (Documentation)

- [ ] `docs/LEARNING_GUIDE.md` — 1,237 lines educational guide
- [ ] `docs/SETUP_GUIDE.md` — 389 lines setup instructions
- [ ] `finetuning/SYNTHETIC_DATA_EXPERIMENT.md` — Synthetic data approach
- [ ] `finetuning/config/prompts.yaml` — All prompts in one place
- [ ] `finetuning/train_grpo.py` — GRPO implementation (~400 lines)
- [ ] `serving/api_service/agents/graph.py` — LangGraph routing logic
- [ ] `eval/eval_and_analysis.py` — Full evaluation pipeline (~400 lines)

---

## Key Insights to Remember

1. **7 LoRA targets > 2** — More targets = model learns more, but diminishing returns after attention layers
2. **LLM-as-Judge > ROUGE** — ROUGE measures words, judge measures quality. Use both.
3. **GRPO > SFT** — SFT imitates reference. GRPO optimizes for actual quality via reward. Next frontier.
4. **Data quality > data quantity** — Filtering 18K → 2K high-quality samples can beat training on all 18K
5. **Prompt alignment is universal** — Every serious project centralizes prompts. We learned this the hard way (bug #1).
6. **Agentic serving** — Don't try to shove 300K token docs into one pass. Route by length, chunk, merge.
7. **GGUF for deployment** — Nobody deploys raw PyTorch models. GGUF + llama.cpp = fast, portable, CPU-friendly.
