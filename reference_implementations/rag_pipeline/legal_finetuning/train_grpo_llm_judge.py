# ============================================================
# GRPO with LLM-as-Judge (Databricks 70B)
# ============================================================
# Upgrades GRPO from ROUGE reward to LLM judge reward.
# The 70B model evaluates each candidate on 4 dimensions:
#   coverage, specificity, consistency, conciseness
#
# Model: Qwen3 4B (SFT checkpoint → GRPO refinement)
# Judge: databricks-meta-llama-3-3-70b-instruct
# ============================================================

import torch
import os
import time
import json
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_DIR, ".env"))

DATABRICKS_HOST = os.getenv("DATABRICKS_HOST")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN")

if not DATABRICKS_TOKEN or DATABRICKS_TOKEN == "your-token-here":
    print("ERROR: Set DATABRICKS_TOKEN in .env file")
    exit(1)

# ── Device ───────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Device: {device}")


# ============================================================
# STEP 1: Load dataset
# ============================================================
print("\n" + "=" * 55)
print("STEP 1: Loading CaseSumm dataset")
print("=" * 55)

from datasets import load_dataset
import pandas as pd

dataset = load_dataset("ChicagoHAI/CaseSumm")
df = dataset["train"].to_pandas()
df = df.rename(columns={"opinion": "text", "syllabus": "summary"})
df = df[["text", "summary"]].dropna()
df = df[df["text"].str.strip() != ""]

# smaller set for GRPO (expensive: K generations + judge calls per sample)
train_df = df.head(50)    # 50 cases (200 judge calls with K=4)
eval_df  = df.iloc[300:340]  # same 40 eval cases

print(f"GRPO training cases: {len(train_df)}")
print(f"Evaluation cases:    {len(eval_df)}")

INPUT_CHAR_LIMIT = 4000
SUMMARY_CHAR_LIMIT = 500

def build_prompt(opinion_text):
    return f"""### Instruction:
Summarize the following legal case opinion in a concise paragraph.

### Input:
{opinion_text[:INPUT_CHAR_LIMIT]}

### Response:"""


# ============================================================
# STEP 2: Load Qwen3 4B SFT checkpoint
# ============================================================
print("\n" + "=" * 55)
print("STEP 2: Loading Qwen3 4B + SFT adapter")
print("=" * 55)

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model, TaskType

# Use TinyLlama for GRPO — faster merge, faster inference
# The 70B JUDGE is the upgrade here, not the model size
sft_path = "./legal-llm-finetuned/TinyLlama_TinyLlama-1.1B-Chat-v1.0"
base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

if not os.path.exists(sft_path):
    print(f"ERROR: SFT checkpoint not found at {sft_path}")
    print("Run finetune_legal_llm.py with Qwen3 4B first.")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

t_load_start = time.time()
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, sft_path)
model = model.merge_and_unload()  # fast for 1.1B (~2 GB)

t_load = time.time() - t_load_start

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded in {t_load:.1f}s")
print(f"Total parameters: {total_params:,}")


# ============================================================
# STEP 3: LLM Judge — Databricks 70B
# ============================================================
# Instead of ROUGE (word overlap), we use a 70B LLM to evaluate
# each candidate summary on 4 dimensions:
#
#   Coverage (30%)    — are key points from the document included?
#   Specificity (20%) — does it include specific numbers, dates, names?
#   Consistency (40%) — is it factually accurate? any hallucination?
#   Conciseness (10%) — is it well-structured and not repetitive?
#
# The judge returns JSON with 4 scores (1-5 each).
# Weighted average becomes the reward signal for GRPO.
# ============================================================

print("\n" + "=" * 55)
print("STEP 3: Setting up LLM Judge (Databricks 70B)")
print("=" * 55)

import httpx

JUDGE_MODEL = "databricks-meta-llama-3-3-70b-instruct"
JUDGE_URL = f"{DATABRICKS_HOST}/serving-endpoints/{JUDGE_MODEL}/invocations"

JUDGE_PROMPT = """You are evaluating a generated summary of a legal case opinion.

**Reference Summary (ground truth):**
{reference}

**Generated Summary (to evaluate):**
{generated}

Score the generated summary on these 4 dimensions (1-5 each):

1. **Coverage** (1-5): Does the summary capture the key legal points from the reference?
2. **Specificity** (1-5): Does it include specific details — case names, legal provisions, numbers?
3. **Consistency** (1-5): Is it factually consistent with the reference? Any hallucinated facts?
4. **Conciseness** (1-5): Is it well-organized and not repetitive?

Respond ONLY with JSON, no other text:
{{"coverage": X, "specificity": X, "consistency": X, "conciseness": X}}"""

# reward weights — consistency matters most
REWARD_WEIGHTS = {
    "coverage": 0.30,
    "specificity": 0.20,
    "consistency": 0.40,
    "conciseness": 0.10,
}

judge_call_count = 0
judge_total_cost = 0.0

def call_judge(reference_summary, generated_summary):
    """
    Call Databricks 70B to score a generated summary.
    Returns: float reward (0-1) and dict of individual scores.
    """
    global judge_call_count, judge_total_cost

    if not generated_summary or len(generated_summary.strip()) < 10:
        return 0.0, {"coverage": 1, "specificity": 1, "consistency": 1, "conciseness": 1}

    prompt = JUDGE_PROMPT.format(
        reference=reference_summary[:SUMMARY_CHAR_LIMIT],
        generated=generated_summary[:SUMMARY_CHAR_LIMIT]
    )

    try:
        response = httpx.post(
            JUDGE_URL,
            headers={"Authorization": f"Bearer {DATABRICKS_TOKEN}"},
            json={
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 100,
                "temperature": 0.1,  # low temp for consistent judging
            },
            timeout=60
        )

        judge_call_count += 1

        if response.status_code != 200:
            print(f"    Judge API error: {response.status_code}")
            return 0.0, {"coverage": 1, "specificity": 1, "consistency": 1, "conciseness": 1}

        result = response.json()
        content = result["choices"][0]["message"]["content"].strip()

        # track cost (approximate)
        usage = result.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        judge_total_cost += (input_tokens / 1_000_000) * 0.90 + (output_tokens / 1_000_000) * 0.90

        # parse JSON scores
        # handle cases where judge wraps in markdown
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()

        scores = json.loads(content)

        # compute weighted reward (normalize to 0-1)
        reward = sum(
            REWARD_WEIGHTS[dim] * (scores.get(dim, 1) / 5.0)
            for dim in REWARD_WEIGHTS
        )

        return round(reward, 4), scores

    except (json.JSONDecodeError, KeyError, Exception) as e:
        print(f"    Judge parse error: {e}")
        return 0.0, {"coverage": 1, "specificity": 1, "consistency": 1, "conciseness": 1}


# test judge
print("Testing judge connection...")
test_ref = eval_df.iloc[0]["summary"][:500]
test_gen = "The court ruled on the motion to dismiss."
reward, scores = call_judge(test_ref, test_gen)
print(f"Test judge call: reward={reward}, scores={scores}")
print(f"Judge model: {JUDGE_MODEL}")
print("Judge ready!")


# ============================================================
# STEP 4: Baseline eval (SFT model, before GRPO)
# ============================================================
print("\n" + "=" * 55)
print("STEP 4: Measuring SFT baseline")
print("=" * 55)

from rouge_score import rouge_scorer

rouge_scorer_obj = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def generate_summary(model, tokenizer, opinion_text, max_new_tokens=200):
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
n_eval = min(10, len(eval_df))  # 10 cases for quick baseline (judge calls are slow)
print(f"Quick baseline on {n_eval} cases (judged by 70B)...")

t_baseline_start = time.time()
for i in range(n_eval):
    row = eval_df.iloc[i]
    gen = generate_summary(model, tokenizer, row["text"])
    reward, scores = call_judge(row["summary"], gen)
    baseline_rewards.append(reward)
    if (i + 1) % 5 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval}: reward={reward:.4f} scores={scores}")

t_baseline = time.time() - t_baseline_start
print(f"\nSFT Baseline: mean reward = {np.mean(baseline_rewards):.4f} (std: {np.std(baseline_rewards):.4f})")
print(f"Judge calls so far: {judge_call_count} | Cost: ${judge_total_cost:.4f}")


# ============================================================
# STEP 5: Add GRPO LoRA adapters
# ============================================================
print("\n" + "=" * 55)
print("STEP 5: Setting up GRPO LoRA adapters")
print("=" * 55)

grpo_lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, grpo_lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"GRPO trainable: {trainable:,} ({100*trainable/total:.3f}%)")


# ============================================================
# STEP 6: GRPO Training with LLM Judge
# ============================================================
print("\n" + "=" * 55)
print("STEP 6: GRPO Training (70B judge reward)")
print("=" * 55)

from torch.optim import AdamW

K = 2                    # candidates per sample
NUM_EPOCHS = 1
LEARNING_RATE = 5e-5
MAX_NEW_TOKENS = 200

optimizer = AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=0.01
)

train_prompts = []
train_references = []
for _, row in train_df.iterrows():
    train_prompts.append(build_prompt(row["text"]))
    train_references.append(row["summary"][:SUMMARY_CHAR_LIMIT])

num_steps = len(train_prompts)
print(f"Training samples:     {num_steps}")
print(f"Candidates/sample:    K={K}")
print(f"Total judge calls:    ~{num_steps * K}")
print(f"Estimated judge cost: ~${num_steps * K * 0.004:.2f}")
print(f"\nStarting GRPO training...\n")

t_train_start = time.time()
all_rewards = []
all_losses = []
all_judge_scores = []

model.train()

for idx in range(num_steps):
    prompt = train_prompts[idx]
    reference = train_references[idx]

    # ── Generate K candidates ────────────────────
    candidates = []
    candidate_rewards = []
    candidate_scores = []

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

    for k in range(K):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        gen_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()
        candidates.append(gen_text)

        # ── Score with 70B judge ─────────────────
        reward, scores = call_judge(reference, gen_text)
        candidate_rewards.append(reward)
        candidate_scores.append(scores)

    # ── Compute advantages ───────────────────────
    mean_reward = np.mean(candidate_rewards)
    advantages = [r - mean_reward for r in candidate_rewards]

    # ── Policy gradient loss ─────────────────────
    total_loss = torch.tensor(0.0, device=model.device, requires_grad=True)

    for k in range(K):
        if len(candidates[k].strip()) < 5:
            continue

        full_text = prompt + "\n" + candidates[k]
        full_inputs = tokenizer(
            full_text, return_tensors="pt",
            truncation=True, max_length=1024
        ).to(model.device)

        prompt_inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        prompt_len = prompt_inputs["input_ids"].shape[1]

        labels = full_inputs["input_ids"].clone()
        labels[0, :prompt_len] = -100

        outputs = model(**full_inputs, labels=labels)
        weighted_loss = -advantages[k] * outputs.loss
        total_loss = total_loss + weighted_loss

    total_loss = total_loss / K

    # ── Update ───────────────────────────────────
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    all_rewards.append(mean_reward)
    all_losses.append(total_loss.item())
    all_judge_scores.append({
        "rewards": candidate_rewards,
        "scores": candidate_scores,
    })

    if (idx + 1) % 5 == 0 or idx == 0:
        avg_recent = np.mean(all_rewards[-10:])
        print(f"  Step {idx+1}/{num_steps} | rewards: {candidate_rewards} | mean: {mean_reward:.4f} | avg(last10): {avg_recent:.4f} | judge calls: {judge_call_count} | cost: ${judge_total_cost:.4f}")

t_train_total = time.time() - t_train_start
print(f"\nGRPO training complete! Time: {t_train_total/60:.1f} min")
print(f"Total judge calls: {judge_call_count} | Total cost: ${judge_total_cost:.4f}")


# ============================================================
# STEP 7: Evaluate GRPO model
# ============================================================
print("\n" + "=" * 55)
print("STEP 7: Evaluating GRPO model")
print("=" * 55)

model.eval()

from bert_score import score as bert_score_fn
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def compute_all_metrics(reference, generated):
    rouge = rouge_scorer_obj.score(reference, generated)
    P, R, F1 = bert_score_fn([generated], [reference], lang="en", verbose=False)
    ref_tokens = nltk.word_tokenize(reference.lower())
    gen_tokens = nltk.word_tokenize(generated.lower())
    smoothie = SmoothingFunction().method1
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
    len_ratio = len(gen_tokens) / max(len(ref_tokens), 1)
    return {
        "rouge1_f1": round(rouge["rouge1"].fmeasure, 4),
        "rouge2_f1": round(rouge["rouge2"].fmeasure, 4),
        "rougeL_f1": round(rouge["rougeL"].fmeasure, 4),
        "bertscore_f1": round(F1.item(), 4),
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
grpo_judge_rewards = []
n_eval_full = len(eval_df)
print(f"Full evaluation on {n_eval_full} cases...")
t_eval_start = time.time()

for i in range(n_eval_full):
    row = eval_df.iloc[i]
    gen = generate_summary(model, tokenizer, row["text"])
    metrics = compute_all_metrics(row["summary"], gen)
    ppl = compute_perplexity(model, tokenizer, row["text"], row["summary"])
    reward, jscores = call_judge(row["summary"], gen)

    metrics["perplexity"] = round(ppl, 2)
    metrics["judge_reward"] = round(reward, 4)
    metrics["judge_scores"] = jscores
    grpo_results.append(metrics)
    grpo_judge_rewards.append(reward)

    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval_full}: R1={metrics['rouge1_f1']:.4f} BERT={metrics['bertscore_f1']:.4f} PPL={ppl:.2f} judge={reward:.4f}")

t_eval_total = time.time() - t_eval_start
grpo_df = pd.DataFrame(grpo_results)


# ============================================================
# STEP 8: Compare all runs
# ============================================================
print("\n" + "=" * 70)
print("  GRPO WITH LLM JUDGE — RESULTS")
print(f"  Judge: {JUDGE_MODEL} | {judge_call_count} calls | ${judge_total_cost:.4f} total")
print("=" * 70)

metrics_list = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "bleu", "perplexity"]
labels = ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1", "BERTScore F1", "BLEU", "Perplexity"]

print(f"\n  {'Metric':<15} {'GRPO (70B judge)':>18} {'Std':>10}")
print(f"  {'-'*45}")
for metric, label in zip(metrics_list, labels):
    val = grpo_df[metric].mean()
    std = grpo_df[metric].std()
    print(f"  {label:<15} {val:>18.4f} {std:>10.4f}")

print(f"\n  Judge reward:  {np.mean(grpo_judge_rewards):.4f} (std: {np.std(grpo_judge_rewards):.4f})")
print(f"  SFT baseline:  {np.mean(baseline_rewards):.4f}")
print(f"  Improvement:   {np.mean(grpo_judge_rewards) - np.mean(baseline_rewards):+.4f}")


# ============================================================
# STEP 9: Save everything
# ============================================================
print("\n" + "=" * 55)
print("STEP 9: Saving results + model")
print("=" * 55)

import subprocess
from datetime import datetime

save_path = "./legal-llm-finetuned/GRPO_TinyLlama-1.1B_70Bjudge"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Model saved to: {save_path}")

disk_result = subprocess.run(["du", "-sh", save_path], capture_output=True, text=True)
print(f"Size: {disk_result.stdout.strip()}")

try:
    import psutil
    mem_total_gb = round(psutil.virtual_memory().total / 1e9, 1)
    mem_used_gb = round(psutil.virtual_memory().used / 1e9, 1)
except ImportError:
    mem_total_gb = mem_used_gb = None

run_record = {
    "timestamp": datetime.now().isoformat(),
    "model_name": "GRPO_TinyLlama-1.1B (SFT→GRPO, 70B judge)",
    "training_method": "GRPO",
    "config": {
        "base_model": base_model_name,
        "sft_checkpoint": sft_path,
        "judge_model": JUDGE_MODEL,
        "reward_type": "LLM-as-Judge (coverage 0.3, specificity 0.2, consistency 0.4, conciseness 0.1)",
        "grpo_K": K,
        "grpo_epochs": NUM_EPOCHS,
        "grpo_lr": LEARNING_RATE,
        "lora_rank": grpo_lora_config.r,
        "train_cases": len(train_prompts),
        "eval_cases": n_eval_full,
    },
    "timing": {
        "model_load_s": round(t_load, 1),
        "baseline_eval_s": round(t_baseline, 1),
        "training_total_s": round(t_train_total, 1),
        "training_total_min": round(t_train_total / 60, 1),
        "eval_total_s": round(t_eval_total, 1),
    },
    "cost": {
        "judge_calls": judge_call_count,
        "judge_cost_usd": round(judge_total_cost, 4),
    },
    "environment": {
        "device": device,
        "pytorch_version": torch.__version__,
        "ram_total_gb": mem_total_gb,
        "ram_used_gb": mem_used_gb,
    },
    "sft_baseline": {
        "mean_reward": round(np.mean(baseline_rewards), 4),
        "eval_cases": n_eval,
    },
    "grpo_training": {
        "mean_reward_last10": round(np.mean(all_rewards[-10:]), 4),
        "all_rewards": [round(r, 4) for r in all_rewards],
    },
    "grpo_eval": {m + "_mean": round(grpo_df[m].mean(), 4) for m in metrics_list} | {m + "_std": round(grpo_df[m].std(), 4) for m in metrics_list} | {
        "judge_reward_mean": round(np.mean(grpo_judge_rewards), 4),
        "judge_reward_std": round(np.std(grpo_judge_rewards), 4),
    },
    "per_case_grpo": grpo_results,
    "model_save_path": save_path,
}

history_path = "./results/run_history.json"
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
print(f"Total runs: {len(history)}")

# print all runs
print("\n" + "=" * 100)
print("  ALL RUNS COMPARISON")
print("=" * 100)
print(f"  {'#':<4} {'Model':<45} {'Method':<8} {'R1':>7} {'R2':>7} {'BERT':>7} {'PPL':>7} {'Judge':>7} {'Train':>8}")
print(f"  {'-'*96}")

for idx, run in enumerate(history):
    name = run["model_name"][:43]
    method = run.get("training_method", "SFT")
    ft = run.get("grpo_eval", run.get("finetuned", {}))
    r1 = ft.get("rouge1_f1_mean", 0)
    r2 = ft.get("rouge2_f1_mean", 0)
    bert = ft.get("bertscore_f1_mean", 0)
    ppl = ft.get("perplexity_mean", 0)
    judge = ft.get("judge_reward_mean", 0)
    t_train = run.get("timing", {}).get("training_total_min", 0)
    print(f"  {idx+1:<4} {name:<45} {method:<8} {r1:>7.4f} {r2:>7.4f} {bert:>7.4f} {ppl:>7.2f} {judge:>7.4f} {t_train:>7.1f}m")

print("=" * 100)

print("\n" + "=" * 55)
print("  GRPO WITH 70B JUDGE — COMPLETE!")
print("=" * 55)
print(f"  Model:        Qwen3 4B (SFT → GRPO)")
print(f"  Judge:        {JUDGE_MODEL}")
print(f"  Judge calls:  {judge_call_count}")
print(f"  Judge cost:   ${judge_total_cost:.4f}")
print(f"  Train time:   {t_train_total/60:.1f} min")
print(f"  Saved to:     {save_path}")
print("=" * 55)
