# ============================================================
# GRPO Fine-Tuning — Learn from Rewards, Not Imitation
# ============================================================
# This script takes the SFT checkpoint and improves it using
# Group Relative Policy Optimization (GRPO).
#
# Instead of copying reference summaries (SFT),
# GRPO generates multiple candidates and learns from the best ones.
#
# Reward: ROUGE-based (zero cost, local). Can upgrade to LLM judge later.
# ============================================================

import torch
import os
import time
import json
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

# ── Device ───────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")


# ============================================================
# GRPO CONCEPT 1: Why GRPO After SFT?
# ============================================================
# SFT learns: "copy this reference summary"
#   → ceiling = quality of training data
#
# GRPO learns: "this summary is BETTER than that one"
#   → ceiling = quality of the reward function
#
# GRPO starts from SFT checkpoint (not from scratch).
# The SFT model already knows legal language — GRPO refines it.
# ============================================================


# ============================================================
# STEP 1: Load dataset
# ============================================================
print("\n" + "=" * 55)
print("STEP 1: Loading CaseSumm dataset")
print("=" * 55)

from datasets import load_dataset, Dataset
import pandas as pd

dataset = load_dataset("ChicagoHAI/CaseSumm")
df = dataset["train"].to_pandas()
df = df.rename(columns={"opinion": "text", "syllabus": "summary"})
df = df[["text", "summary"]].dropna()
df = df[df["text"].str.strip() != ""]
df = df[df["summary"].str.strip() != ""]

# GRPO is expensive (K generations per sample)
# Use smaller sets than SFT
train_df = df.head(100)   # 100 for GRPO (vs 300 for SFT)
eval_df  = df.iloc[300:340]  # same 40 eval cases as SFT

print(f"GRPO training cases: {len(train_df)}")
print(f"Evaluation cases:    {len(eval_df)}")


# ============================================================
# STEP 2: Unified prompt (same as SFT)
# ============================================================
INPUT_CHAR_LIMIT = 4000
SUMMARY_CHAR_LIMIT = 500

def build_prompt(opinion_text):
    """Build the instruction prompt (without response — model generates)."""
    return f"""### Instruction:
Summarize the following legal case opinion in a concise paragraph.

### Input:
{opinion_text[:INPUT_CHAR_LIMIT]}

### Response:"""


# ============================================================
# STEP 3: Load SFT checkpoint
# ============================================================
# GRPO CONCEPT 2: Warm Start
#
# GRPO never starts from a raw base model.
# It starts from the SFT checkpoint — the model already knows:
#   - Legal vocabulary
#   - Summary structure
#   - Prompt format
#
# GRPO then REFINES this: "you know how to summarize,
# now let me show you which summaries are BETTER"
# ============================================================

print("\n" + "=" * 55)
print("STEP 2: Loading SFT model")
print("=" * 55)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# check if SFT checkpoint exists
sft_path = "./legal-llm-finetuned/TinyLlama_TinyLlama-1.1B-Chat-v1.0"
base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

if not os.path.exists(sft_path):
    print(f"ERROR: SFT checkpoint not found at {sft_path}")
    print("Run finetune_legal_llm.py first to create the SFT checkpoint.")
    exit(1)

print(f"Base model: {base_model_name}")
print(f"SFT adapter: {sft_path}")

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# load base + merge SFT adapter
# we merge because GRPO will add its OWN new LoRA adapters on top
t_load_start = time.time()
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, sft_path)
model = model.merge_and_unload()  # merge SFT adapters into base weights
t_load = time.time() - t_load_start

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded + SFT merged in {t_load:.1f}s")
print(f"Total parameters: {total_params:,}")


# ============================================================
# STEP 3: Setup reward function (ROUGE-based)
# ============================================================
# GRPO CONCEPT 3: The Reward Function
#
# The reward function is what makes GRPO work.
# It scores each generated candidate — higher score = better.
#
# We use ROUGE as reward:
#   reward = 0.4 × ROUGE-1 + 0.3 × ROUGE-2 + 0.3 × ROUGE-L
#
# This is fast and free. For better results, upgrade to
# LLM-as-Judge (Databricks 70B) which can evaluate:
#   coverage, specificity, consistency, conciseness
# ============================================================

print("\n" + "=" * 55)
print("STEP 3: Setting up ROUGE reward function")
print("=" * 55)

from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def compute_reward(generated_summary, reference_summary):
    """
    Compute reward for a generated summary.

    GRPO CONCEPT 4: Reward Design

    The reward determines what the model optimizes for.
    Higher reward = model tries to produce more of this.

    Weighted combination:
      ROUGE-1 (0.4) — word coverage (most important)
      ROUGE-2 (0.3) — phrase quality
      ROUGE-L (0.3) — structure

    Returns: float between 0 and 1
    """
    if not generated_summary or len(generated_summary.strip()) < 10:
        return 0.0  # penalize empty/tiny outputs

    scores = scorer.score(reference_summary, generated_summary)
    reward = (
        0.4 * scores["rouge1"].fmeasure +
        0.3 * scores["rouge2"].fmeasure +
        0.3 * scores["rougeL"].fmeasure
    )

    # penalize very short or very long outputs
    ref_len = len(reference_summary.split())
    gen_len = len(generated_summary.split())
    if ref_len > 0:
        ratio = gen_len / ref_len
        if ratio < 0.3:    # way too short
            reward *= 0.5
        elif ratio > 3.0:  # way too long
            reward *= 0.7

    return round(reward, 4)

# test reward function
test_ref = eval_df.iloc[0]["summary"]
print(f"Test reward (reference vs itself): {compute_reward(test_ref, test_ref)}")
print(f"Test reward (empty vs reference):  {compute_reward('', test_ref)}")
print(f"Test reward (random vs reference): {compute_reward('The cat sat on the mat.', test_ref)}")


# ============================================================
# STEP 4: Baseline — measure SFT model performance
# ============================================================
print("\n" + "=" * 55)
print("STEP 4: Measuring SFT baseline (before GRPO)")
print("=" * 55)

def generate_summary(model, tokenizer, opinion_text, max_new_tokens=200):
    """Generate summary with greedy decoding."""
    prompt = build_prompt(opinion_text)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()

model.eval()
baseline_rewards = []
n_eval = len(eval_df)
print(f"Evaluating SFT baseline on {n_eval} cases...")
t_baseline_start = time.time()

for i in range(n_eval):
    row = eval_df.iloc[i]
    gen = generate_summary(model, tokenizer, row["text"])
    reward = compute_reward(gen, row["summary"])
    baseline_rewards.append(reward)
    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval}: reward={reward:.4f}")

t_baseline = time.time() - t_baseline_start
print(f"\nSFT Baseline: mean reward = {np.mean(baseline_rewards):.4f} (std: {np.std(baseline_rewards):.4f})")
print(f"Eval time: {t_baseline:.1f}s")


# ============================================================
# STEP 5: Setup GRPO training
# ============================================================
# GRPO CONCEPT 5: How GRPO Training Works
#
# For each training sample:
#   1. Generate K=2 candidate summaries (using current model)
#   2. Score each with reward function
#   3. Compute advantage: how much better is each vs the group mean?
#      advantage[i] = reward[i] - mean(all rewards in group)
#   4. Update model: increase probability of high-advantage candidates
#                    decrease probability of low-advantage candidates
#
# This is "relative" — the model learns which of ITS OWN outputs
# are better, not what the reference looks like.
#
# KL penalty (beta) prevents the model from changing too much
# from the SFT checkpoint — stability vs exploration tradeoff.
# ============================================================

print("\n" + "=" * 55)
print("STEP 5: Setting up GRPO")
print("=" * 55)

from peft import LoraConfig, get_peft_model, TaskType

# add fresh LoRA adapters for GRPO (on top of merged SFT weights)
grpo_lora_config = LoraConfig(
    r=8,                             # smaller rank than SFT (fine adjustment)
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, grpo_lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters:     {total:,}")
print(f"GRPO trainable:       {trainable:,} ({100*trainable/total:.2f}%)")
print(f"LoRA rank:            {grpo_lora_config.r} (smaller than SFT — fine adjustment)")


# ============================================================
# STEP 6: GRPO Training Loop (Manual)
# ============================================================
# GRPO CONCEPT 6: The Training Loop
#
# Unlike SFT where we use SFTTrainer, GRPO needs a custom loop:
#
#   for each batch:
#     1. Generate K candidates per prompt
#     2. Score each candidate (reward)
#     3. Compute log-probabilities of each candidate under current model
#     4. Compute advantages (reward - mean_reward)
#     5. Policy gradient loss = -advantage * log_prob
#     6. Add KL penalty to prevent drift
#     7. Backward + update
#
# We implement a simplified version here.
# ============================================================

print("\n" + "=" * 55)
print("STEP 6: GRPO Training")
print("=" * 55)

from torch.optim import AdamW

# GRPO hyperparameters
K = 2                    # candidates per sample (keep low for Mac)
NUM_EPOCHS = 1           # 1 epoch of GRPO (it's a refinement, not full training)
BATCH_SIZE = 1           # process 1 sample at a time (memory)
LEARNING_RATE = 5e-5     # smaller than SFT (fine adjustment)
BETA = 0.1               # KL penalty strength
MAX_NEW_TOKENS = 200

optimizer = AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=0.01
)

# prepare training prompts + references
train_prompts = []
train_references = []
for _, row in train_df.iterrows():
    train_prompts.append(build_prompt(row["text"]))
    train_references.append(row["summary"][:SUMMARY_CHAR_LIMIT])

num_steps = len(train_prompts) * NUM_EPOCHS
print(f"Training samples:  {len(train_prompts)}")
print(f"Candidates per sample: K={K}")
print(f"Total generations: {len(train_prompts) * K * NUM_EPOCHS}")
print(f"Learning rate:     {LEARNING_RATE}")
print(f"KL penalty (beta): {BETA}")
print(f"\nStarting GRPO training...\n")

t_train_start = time.time()
step = 0
all_rewards = []
all_losses = []

model.train()

for epoch in range(NUM_EPOCHS):
    epoch_rewards = []

    for idx in range(len(train_prompts)):
        prompt = train_prompts[idx]
        reference = train_references[idx]

        # ── Step 1: Generate K candidates ────────────────
        candidates = []
        candidate_rewards = []

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

        for k in range(K):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,           # MUST sample for diversity
                    temperature=0.8,          # moderate randomness
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id
                )
            gen_text = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()
            candidates.append(gen_text)

            # ── Step 2: Score each candidate ─────────────
            reward = compute_reward(gen_text, reference)
            candidate_rewards.append(reward)

        # ── Step 3: Compute advantages ───────────────────
        # GRPO CONCEPT 7: Relative Advantage
        #
        # advantage = reward - mean(group rewards)
        # Positive advantage → candidate was better than average
        # Negative advantage → candidate was worse than average
        #
        # The model increases probability of positive-advantage outputs
        # and decreases probability of negative-advantage outputs.

        mean_reward = np.mean(candidate_rewards)
        advantages = [r - mean_reward for r in candidate_rewards]

        # ── Step 4: Compute policy gradient loss ─────────
        # For each candidate: loss = -advantage * log_prob(candidate)
        # We approximate log_prob by computing the loss on the candidate

        total_loss = torch.tensor(0.0, device=model.device, requires_grad=True)

        for k in range(K):
            if len(candidates[k].strip()) < 5:
                continue  # skip empty candidates

            # tokenize full sequence (prompt + candidate)
            full_text = prompt + "\n" + candidates[k]
            full_inputs = tokenizer(
                full_text, return_tensors="pt",
                truncation=True, max_length=1024
            ).to(model.device)

            # get prompt length to mask
            prompt_inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            prompt_len = prompt_inputs["input_ids"].shape[1]

            # create labels: mask prompt, keep candidate
            labels = full_inputs["input_ids"].clone()
            labels[0, :prompt_len] = -100

            # forward pass → get loss on candidate tokens
            outputs = model(**full_inputs, labels=labels)
            candidate_loss = outputs.loss  # cross-entropy on candidate tokens

            # policy gradient: weight the loss by advantage
            # positive advantage → we want to DECREASE this loss (reinforce)
            # negative advantage → we want to INCREASE this loss (discourage)
            weighted_loss = -advantages[k] * candidate_loss

            total_loss = total_loss + weighted_loss

        # average over candidates
        total_loss = total_loss / K

        # ── Step 5: Backward + update ────────────────────
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        step += 1
        mean_r = np.mean(candidate_rewards)
        epoch_rewards.append(mean_r)
        all_rewards.append(mean_r)
        all_losses.append(total_loss.item())

        if step % 10 == 0 or step == 1:
            avg_recent = np.mean(all_rewards[-10:])
            print(f"  Step {step}/{num_steps} | rewards: {candidate_rewards} | mean: {mean_r:.4f} | avg(last10): {avg_recent:.4f} | loss: {total_loss.item():.4f}")

    print(f"\nEpoch {epoch+1} complete | mean reward: {np.mean(epoch_rewards):.4f}")

t_train_total = time.time() - t_train_start
print(f"\nGRPO training complete! Time: {t_train_total:.1f}s ({t_train_total/60:.1f} min)")


# ============================================================
# STEP 7: Measure AFTER performance
# ============================================================
print("\n" + "=" * 55)
print("STEP 7: Measuring GRPO performance")
print("=" * 55)

model.eval()

from bert_score import score as bert_score_fn
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def compute_all_metrics(reference, generated):
    scorer_obj = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = scorer_obj.score(reference, generated)
    P, R, F1 = bert_score_fn([generated], [reference], lang="en", verbose=False)
    bertscore_f1 = F1.item()
    ref_tokens = nltk.word_tokenize(reference.lower())
    gen_tokens = nltk.word_tokenize(generated.lower())
    smoothie = SmoothingFunction().method1
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
    len_ratio = len(gen_tokens) / max(len(ref_tokens), 1)
    return {
        "rouge1_f1": round(rouge["rouge1"].fmeasure, 4),
        "rouge2_f1": round(rouge["rouge2"].fmeasure, 4),
        "rougeL_f1": round(rouge["rougeL"].fmeasure, 4),
        "bertscore_f1": round(bertscore_f1, 4),
        "bleu": round(bleu, 4),
        "length_ratio": round(len_ratio, 4),
    }

def compute_perplexity(model, tokenizer, opinion_text, summary_text, max_length=1024):
    prompt = build_prompt(opinion_text)
    full_text = prompt + "\n" + summary_text[:SUMMARY_CHAR_LIMIT]
    full_inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
    prompt_inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_length = prompt_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[0, :prompt_length] = -100
    with torch.no_grad():
        outputs = model(**full_inputs, labels=labels)
    return torch.exp(outputs.loss).item()

grpo_results = []
grpo_gen_times = []
print(f"\nEvaluating GRPO model on {n_eval} cases...")
t_grpo_eval_start = time.time()

for i in range(n_eval):
    row = eval_df.iloc[i]
    t_gen_start = time.time()
    gen_summary = generate_summary(model, tokenizer, row["text"])
    t_gen = time.time() - t_gen_start
    grpo_gen_times.append(t_gen)

    metrics = compute_all_metrics(row["summary"], gen_summary)
    ppl = compute_perplexity(model, tokenizer, row["text"], row["summary"])
    metrics["perplexity"] = round(ppl, 2)
    metrics["gen_time_s"] = round(t_gen, 2)
    grpo_results.append(metrics)

    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval}: R1={metrics['rouge1_f1']:.4f} BERT={metrics['bertscore_f1']:.4f} PPL={ppl:.2f}")

t_grpo_eval = time.time() - t_grpo_eval_start
grpo_df = pd.DataFrame(grpo_results)


# ============================================================
# STEP 8: Compare SFT vs GRPO
# ============================================================
print("\n" + "=" * 70)
print("  COMPARISON: SFT BASELINE vs GRPO")
print(f"  Evaluated on {n_eval} cases | Greedy decoding | Conditional perplexity")
print("=" * 70)

# load SFT results from run_history
sft_results = None
history_path = "./results/run_history.json"
if os.path.exists(history_path):
    with open(history_path, "r") as f:
        history = json.load(f)
    for run in history:
        if "TinyLlama" in run["model_name"]:
            sft_results = run
            break

if sft_results:
    metrics_to_compare = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "bleu", "perplexity"]
    labels = ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1", "BERTScore F1", "BLEU", "Perplexity"]

    print(f"  {'Metric':<15} {'SFT (after)':>12} {'GRPO':>12} {'Change':>10}")
    print(f"  {'-'*50}")

    for metric, label in zip(metrics_to_compare, labels):
        sft_val = sft_results["finetuned"].get(f"{metric}_mean", 0)
        grpo_val = grpo_df[metric].mean()
        if sft_val != 0:
            change = f"{((grpo_val - sft_val) / sft_val) * 100:+.1f}%"
        else:
            change = "N/A"
        print(f"  {label:<15} {sft_val:>12.4f} {grpo_val:>12.4f} {change:>10}")

    print(f"  {'-'*50}")
else:
    print("  SFT results not found in run_history.json")
    print("  Showing GRPO results only:")
    for col in grpo_df.columns:
        if col != "gen_time_s":
            print(f"  {col:<15} {grpo_df[col].mean():>12.4f} (std: {grpo_df[col].std():.4f})")

# also show reward improvement
print(f"\n  SFT baseline reward:  {np.mean(baseline_rewards):.4f}")
print(f"  GRPO training reward: {np.mean(all_rewards[-20:]):.4f} (last 20 steps)")
print(f"  Reward improvement:   {np.mean(all_rewards[-20:]) - np.mean(baseline_rewards):+.4f}")


# ============================================================
# STEP 9: Save results + model
# ============================================================
print("\n" + "=" * 55)
print("STEP 9: Saving GRPO results + model")
print("=" * 55)

import subprocess
from datetime import datetime

# save GRPO adapter
save_path = f"./legal-llm-finetuned/GRPO_TinyLlama-1.1B"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"GRPO model saved to: {save_path}")

disk_result = subprocess.run(["du", "-sh", save_path], capture_output=True, text=True)
print(f"Model size on disk: {disk_result.stdout.strip()}")

# save to run history
try:
    import psutil
    mem_total_gb = round(psutil.virtual_memory().total / 1e9, 1)
    mem_used_gb = round(psutil.virtual_memory().used / 1e9, 1)
except ImportError:
    mem_total_gb = None
    mem_used_gb = None

metrics_list = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "bleu", "perplexity"]

run_record = {
    "timestamp": datetime.now().isoformat(),
    "model_name": "GRPO_TinyLlama-1.1B (SFT→GRPO)",
    "training_method": "GRPO",
    "config": {
        "base_model": base_model_name,
        "sft_checkpoint": sft_path,
        "grpo_K": K,
        "grpo_epochs": NUM_EPOCHS,
        "grpo_lr": LEARNING_RATE,
        "grpo_beta": BETA,
        "lora_rank": grpo_lora_config.r,
        "lora_alpha": grpo_lora_config.lora_alpha,
        "reward_type": "ROUGE-weighted (0.4×R1 + 0.3×R2 + 0.3×RL)",
        "train_cases": len(train_prompts),
        "eval_cases": n_eval,
        "max_new_tokens": MAX_NEW_TOKENS,
        "input_char_limit": INPUT_CHAR_LIMIT,
        "decoding_eval": "greedy",
    },
    "timing": {
        "model_load_s": round(t_load, 1),
        "baseline_eval_s": round(t_baseline, 1),
        "training_total_s": round(t_train_total, 1),
        "training_total_min": round(t_train_total / 60, 1),
        "grpo_eval_total_s": round(t_grpo_eval, 1),
        "grpo_avg_inference_s": round(np.mean(grpo_gen_times), 2),
    },
    "environment": {
        "device": device,
        "pytorch_version": torch.__version__,
        "ram_total_gb": mem_total_gb,
        "ram_used_gb": mem_used_gb,
    },
    "sft_baseline": {
        "mean_reward": round(np.mean(baseline_rewards), 4),
        "std_reward": round(np.std(baseline_rewards), 4),
    },
    "grpo_training": {
        "mean_reward_last20": round(np.mean(all_rewards[-20:]), 4),
        "all_rewards": [round(r, 4) for r in all_rewards],
    },
    "grpo_eval": {m + "_mean": round(grpo_df[m].mean(), 4) for m in metrics_list} | {m + "_std": round(grpo_df[m].std(), 4) for m in metrics_list},
    "per_case_grpo": grpo_results,
    "model_save_path": save_path,
}

os.makedirs("./results", exist_ok=True)
if os.path.exists(history_path):
    with open(history_path, "r") as f:
        history = json.load(f)
else:
    history = []

history.append(run_record)
with open(history_path, "w") as f:
    json.dump(history, f, indent=2, default=str)

print(f"Run saved to: {history_path}")
print(f"Total runs in history: {len(history)}")

# print all runs
print("\n" + "=" * 95)
print("  ALL RUNS COMPARISON")
print("=" * 95)
print(f"  {'#':<4} {'Model':<40} {'Method':<8} {'R1':>7} {'R2':>7} {'BERT':>7} {'PPL':>7} {'Train':>8}")
print(f"  {'-'*91}")

for idx, run in enumerate(history):
    name = run["model_name"][:38]
    method = run.get("training_method", "SFT")
    ft = run.get("grpo_eval", run.get("finetuned", {}))
    r1 = ft.get("rouge1_f1_mean", 0)
    r2 = ft.get("rouge2_f1_mean", 0)
    bert = ft.get("bertscore_f1_mean", 0)
    ppl = ft.get("perplexity_mean", 0)
    t_train = run.get("timing", {}).get("training_total_min", 0)
    print(f"  {idx+1:<4} {name:<40} {method:<8} {r1:>7.4f} {r2:>7.4f} {bert:>7.4f} {ppl:>7.2f} {t_train:>7.1f}m")

best_idx = max(range(len(history)), key=lambda i: (history[i].get("grpo_eval", history[i].get("finetuned", {})).get("rouge1_f1_mean", 0)))
print(f"\n  Best model (by ROUGE-1): Run #{best_idx+1} — {history[best_idx]['model_name']}")
print("=" * 95)

print("\n" + "=" * 55)
print("  GRPO COMPLETE!")
print("=" * 55)
print(f"  Base: {base_model_name}")
print(f"  SFT checkpoint: {sft_path}")
print(f"  GRPO method: ROUGE-weighted reward")
print(f"  K={K} candidates, {NUM_EPOCHS} epoch, lr={LEARNING_RATE}")
print(f"  Training time: {t_train_total/60:.1f} min")
print(f"  Saved to: {save_path}")
print("=" * 55)
