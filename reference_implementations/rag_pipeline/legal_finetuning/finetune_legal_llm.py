# ============================================================
# Fine-Tuning LLaMA for Legal Case Summarization
# ============================================================
# This script fine-tunes a small LLM on legal case data
# and compares ROUGE + perplexity before vs after.
#
# PyTorch concepts are explained at each step.
# ============================================================

# ── STEP 0: Install dependencies ────────────────────────────
# Run this once in terminal:
#   pip install torch torchvision torchaudio
#   pip install transformers datasets peft trl
#   pip install accelerate bitsandbytes rouge-score
#   pip install sentencepiece protobuf

# ============================================================
# PYTORCH CONCEPT 1: What is PyTorch?
# ============================================================
# PyTorch is a framework for building and training neural networks.
#
# Think of it like NumPy but with two superpowers:
#   1. Runs on GPU (fast matrix math)
#   2. Automatic differentiation (computes gradients for you)
#
# Key building blocks:
#   torch.Tensor   → like numpy array, but GPU-capable
#   torch.nn       → neural network layers (Linear, Attention, etc.)
#   torch.optim    → optimizers (Adam, SGD) that update weights
#   autograd       → automatically computes gradients (backprop)
# ============================================================

import torch
import os
import time
import numpy as np

# ensure all outputs go inside the project folder
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

# ── Check what device we have ────────────────────────────────
# PYTORCH CONCEPT 2: Devices
#
# PyTorch can run on:
#   "cpu"  → your CPU (slow for training)
#   "cuda" → NVIDIA GPU (fast, not available on Mac)
#   "mps"  → Apple GPU (Metal Performance Shaders — your M5 Pro)
#
# Moving data to GPU = faster math
#   tensor.to("mps")  → moves tensor to Apple GPU
#   model.to("mps")   → moves entire model to Apple GPU

if torch.backends.mps.is_available():
    device = "mps"
    print(f"Using Apple M5 Pro GPU (MPS)")
elif torch.cuda.is_available():
    device = "cuda"
    print(f"Using NVIDIA GPU (CUDA)")
else:
    device = "cpu"
    print(f"Using CPU (slower)")

print(f"PyTorch version: {torch.__version__}")
print(f"Device: {device}")

# ============================================================
# PYTORCH CONCEPT 3: Tensors
# ============================================================
# A tensor is a multi-dimensional array (like numpy array).
# Everything in PyTorch is a tensor — inputs, weights, outputs.
#
# Examples:
#   scalar:  torch.tensor(3.14)              → 0-dim
#   vector:  torch.tensor([1, 2, 3])         → 1-dim
#   matrix:  torch.tensor([[1,2],[3,4]])      → 2-dim
#   batch:   torch.rand(32, 512, 768)         → 3-dim (batch of embeddings)
#
# In an LLM:
#   Input tokens  → tensor of shape [batch_size, sequence_length]
#   Weights       → tensors inside the model layers
#   Output logits → tensor of shape [batch_size, sequence_length, vocab_size]

print("\n── Tensor examples ──")
x = torch.tensor([1.0, 2.0, 3.0])
print(f"Vector: {x}, shape: {x.shape}, dtype: {x.dtype}")

matrix = torch.rand(3, 4)  # random 3x4 matrix
print(f"Matrix shape: {matrix.shape}")

# move to GPU
x_gpu = x.to(device)
print(f"Tensor on {x_gpu.device}")


# ============================================================
# STEP 1: Load the dataset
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
df = df[df["summary"].str.strip() != ""]

# FIX #2: Larger eval set — 40 cases for statistically meaningful results
# 5 cases is too few; variance across legal documents is high
# 40 cases gives a much tighter confidence interval
train_df = df.head(300)
eval_df  = df.iloc[300:340]  # 40 cases for evaluation

print(f"Training cases:   {len(train_df)}")
print(f"Evaluation cases: {len(eval_df)}")
print(f"Sample text length: {len(train_df.iloc[0]['text'])} chars")
print(f"Sample summary length: {len(train_df.iloc[0]['summary'])} chars")


# ============================================================
# FIX #1: UNIFIED PROMPT FUNCTION
# ============================================================
# The SAME prompt format must be used for training AND evaluation.
# If training uses ### Instruction / ### Input / ### Response
# then evaluation must use the exact same markers.
#
# Without this, the model is trained to continue after "### Response:"
# but evaluated with a prompt that says "Summary:" — measuring
# format confusion rather than summarization quality.
# ============================================================

# FIX #5: Raised truncation from 1500 to 4000 chars
# Legal opinions are tens of thousands of chars. 1500 only covers
# the opening paragraphs. 4000 gives the model much more to work with
# while still fitting in the 1024 token context window.
INPUT_CHAR_LIMIT = 4000
SUMMARY_CHAR_LIMIT = 500

def build_prompt(opinion_text, include_response=False, summary_text=None):
    """
    Single prompt builder used by BOTH training and evaluation.

    For training:   include_response=True, summary_text="the ground truth"
    For evaluation: include_response=False (model generates after ### Response:)
    """
    prompt = f"""### Instruction:
Summarize the following legal case opinion in a concise paragraph.

### Input:
{opinion_text[:INPUT_CHAR_LIMIT]}

### Response:"""

    if include_response and summary_text:
        prompt += f"\n{summary_text[:SUMMARY_CHAR_LIMIT]}"

    return prompt


# ============================================================
# STEP 2: Load the base model + tokenizer
# ============================================================
# PYTORCH CONCEPT 4: What is a Model?
#
# A model is a collection of layers (weight matrices) stacked together.
#
#   model = nn.Sequential(
#       nn.Linear(768, 2048),    → weight matrix: 768 inputs → 2048 outputs
#       nn.ReLU(),               → activation function (adds non-linearity)
#       nn.Linear(2048, 50257),  → weight matrix: 2048 → vocab_size
#   )
#
# An LLM like LLaMA has:
#   - Embedding layer (token → vector)
#   - 16-32 Transformer blocks (attention + feed-forward)
#   - Output head (vector → next token probability)
#
# Total parameters:
#   1B model  = ~1,000,000,000 numbers (weights)
#   8B model  = ~8,000,000,000 numbers
#   70B model = ~70,000,000,000 numbers
#
# Each parameter is a float16 = 2 bytes
# So 1B model = 2 GB in memory, 8B = 16 GB
# With 4-bit quantization: 1B = 0.5 GB, 8B = 4 GB

print("\n" + "=" * 55)
print("STEP 2: Loading model")
print("=" * 55)

from transformers import AutoModelForCausalLM, AutoTokenizer

# Qwen3 4B — strong quality-to-size ratio, open access (Apache 2.0)
# Better reasoning than TinyLlama, fits easily in 48GB RAM
model_name = "Qwen/Qwen3-4B"

print(f"Loading tokenizer: {model_name}")
tokenizer = AutoTokenizer.from_pretrained(model_name)

# PYTORCH CONCEPT 5: Tokenizer
#
# LLMs don't read text — they read numbers.
# Tokenizer converts text → token IDs → the model processes these.
#
#   "The court ruled" → [464, 2543, 8879]
#
# Each token ID maps to a position in the vocabulary.
# The model's embedding layer converts each ID to a vector.

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# show tokenization example
sample = "The court ruled on the motion to dismiss"
tokens = tokenizer(sample)
print(f"\nTokenizer example:")
print(f"  Text:      '{sample}'")
print(f"  Token IDs: {tokens['input_ids']}")
print(f"  Decoded:   {[tokenizer.decode([t]) for t in tokens['input_ids']]}")
print(f"  Vocab size: {tokenizer.vocab_size}")

# load model
print(f"\nLoading model: {model_name}")
print("This may take a minute...")

t_model_load_start = time.time()
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # half precision = saves memory
    device_map="auto"           # auto-place on best available device
)
t_model_load = time.time() - t_model_load_start
print(f"Model loaded in {t_model_load:.1f}s")

# PYTORCH CONCEPT 6: Parameters
#
# model.parameters() gives you every weight in the model.
# Each parameter is a tensor that gets updated during training.
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size:           ~{total_params * 2 / 1e9:.1f} GB (float16)")


# ============================================================
# STEP 3: Measure BASELINE performance (before fine-tuning)
# ============================================================
# PYTORCH CONCEPT 7: Inference (model.eval + torch.no_grad)
#
# model.eval()       → puts model in evaluation mode
#                      (disables dropout, batch norm behaves differently)
# torch.no_grad()    → tells PyTorch NOT to track gradients
#                      (saves memory, faster — we're not training here)
#
# During training:   gradients tracked → backprop → update weights
# During inference:  no gradients needed → just predict

print("\n" + "=" * 55)
print("STEP 3: Measuring BASELINE performance (before fine-tuning)")
print("=" * 55)

from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def compute_all_metrics(reference, generated):
    """
    Compute ALL evaluation metrics for one (reference, generated) pair.

    Industry standard for summarization benchmarking:
      ROUGE     → word overlap (recall-focused)
      BERTScore → semantic similarity using embeddings (handles paraphrasing)
      BLEU      → n-gram precision (complementary to ROUGE)
      Length    → ratio of generated length to reference length
    """
    # ROUGE
    scorer_obj = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = scorer_obj.score(reference, generated)

    # BERTScore — uses a pre-trained language model to compare meaning
    # Unlike ROUGE, "treaty stipulation" and "legal agreement" score high
    P, R, F1 = bert_score_fn([generated], [reference], lang="en", verbose=False)
    bertscore_f1 = F1.item()

    # BLEU — measures n-gram precision
    # Originally for translation, also used for summarization
    ref_tokens = nltk.word_tokenize(reference.lower())
    gen_tokens = nltk.word_tokenize(generated.lower())
    smoothie = SmoothingFunction().method1  # avoid zero scores on short texts
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)

    # Length ratio — is the summary appropriate length?
    # < 0.5 = too short, > 2.0 = too long, ~1.0 = just right
    len_ratio = len(gen_tokens) / max(len(ref_tokens), 1)

    return {
        "rouge1_f1":    round(rouge["rouge1"].fmeasure, 4),
        "rouge2_f1":    round(rouge["rouge2"].fmeasure, 4),
        "rougeL_f1":    round(rouge["rougeL"].fmeasure, 4),
        "bertscore_f1": round(bertscore_f1, 4),
        "bleu":         round(bleu, 4),
        "length_ratio": round(len_ratio, 4),
    }


def generate_summary(model, tokenizer, opinion_text, max_new_tokens=200):
    """
    Generate a summary using the SAME prompt format as training.

    FIX #1: Uses build_prompt() — identical format for train and eval.
    FIX #3: Uses greedy decoding (do_sample=False) for reproducible results.
    """
    # build prompt with the unified function — no ### Response: content
    prompt = build_prompt(opinion_text, include_response=False)

    # PYTORCH CONCEPT 8: Tokenization for model input
    #
    # return_tensors="pt" → return PyTorch tensors (not lists)
    # truncation=True     → cut text if too long for model
    # max_length=1024     → max input tokens
    inputs = tokenizer(
        prompt,
        return_tensors="pt",    # "pt" = PyTorch tensor
        truncation=True,
        max_length=1024
    ).to(model.device)          # move input tensors to same device as model

    # PYTORCH CONCEPT 9: model.generate()
    #
    # This runs the model in a loop:
    #   1. Feed input tokens → get probability for next token
    #   2. Pick the most likely next token (greedy — argmax)
    #   3. Append it to input → repeat
    #   4. Stop when EOS token or max_new_tokens reached
    #
    # FIX #3: Greedy decoding for evaluation
    # do_sample=False → always pick the highest probability token
    # This makes evaluation deterministic — same input = same output every time
    # Random sampling (do_sample=True) would give different results each run,
    # making it impossible to know if improvement came from fine-tuning or luck
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                # greedy — deterministic
            pad_token_id=tokenizer.eos_token_id
        )

    # decode token IDs back to text
    # skip the input tokens — only return the generated part
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return generated.strip()


def compute_perplexity(model, tokenizer, opinion_text, summary_text, max_length=1024):
    """
    Compute CONDITIONAL perplexity of the summary given the prompt.

    FIX #4: Perplexity is now conditional — not just summary in isolation.

    PYTORCH CONCEPT 10: Conditional Perplexity

    Old (broken): perplexity of summary alone
      → measures generic language fluency, barely changes with task fine-tuning

    New (correct): perplexity of summary GIVEN the instruction + opinion
      → measures: "given this case, how well does the model predict
                   the correct summary tokens?"
      → this is what actually improves with fine-tuning

    How it works:
      1. Concatenate: prompt + summary into one sequence
      2. Create labels: -100 for prompt tokens (masked, ignored in loss)
                        real token IDs for summary tokens (loss computed here)
      3. Model computes loss only on summary tokens
      4. Perplexity = exp(loss)

    labels=-100 tells PyTorch: "ignore this token in the loss calculation"
    This is how we mask the prompt — we only care about predicting the summary.
    """
    # build the full sequence: prompt + summary
    prompt = build_prompt(opinion_text, include_response=False)
    full_text = prompt + "\n" + summary_text[:SUMMARY_CHAR_LIMIT]

    # tokenize full sequence
    full_inputs = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    ).to(model.device)

    # tokenize just the prompt to find where summary starts
    prompt_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    )
    prompt_length = prompt_inputs["input_ids"].shape[1]

    # create labels: -100 for prompt tokens, real IDs for summary tokens
    labels = full_inputs["input_ids"].clone()
    labels[0, :prompt_length] = -100  # mask prompt — don't compute loss here

    with torch.no_grad():
        outputs = model(**full_inputs, labels=labels)

    # outputs.loss = average cross-entropy over summary tokens only
    # perplexity = e^(loss) — lower means model predicts summary better
    perplexity = torch.exp(outputs.loss).item()
    return perplexity


# evaluate baseline on ALL eval cases
model.eval()

baseline_results = []
baseline_gen_times = []
n_eval = len(eval_df)
print(f"\nGenerating baseline summaries ({n_eval} cases)...")
t_baseline_start = time.time()
for i in range(n_eval):
    row = eval_df.iloc[i]
    t_gen_start = time.time()
    gen_summary = generate_summary(model, tokenizer, row["text"])
    t_gen = time.time() - t_gen_start
    baseline_gen_times.append(t_gen)

    metrics = compute_all_metrics(row["summary"], gen_summary)
    ppl = compute_perplexity(model, tokenizer, row["text"], row["summary"])

    metrics["perplexity"] = round(ppl, 2)
    metrics["gen_time_s"] = round(t_gen, 2)
    baseline_results.append(metrics)

    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval}: R1={metrics['rouge1_f1']:.4f} BERT={metrics['bertscore_f1']:.4f} BLEU={metrics['bleu']:.4f} PPL={ppl:.2f} gen={t_gen:.1f}s")

t_baseline_total = time.time() - t_baseline_start
baseline_df = pd.DataFrame(baseline_results)
print(f"\n── BASELINE AVERAGES ({n_eval} cases) ──")
print(f"  Total eval time: {t_baseline_total:.1f}s | Avg inference: {np.mean(baseline_gen_times):.2f}s/case")
print(f"  ROUGE-1 F1:   {baseline_df['rouge1_f1'].mean():.4f} (std: {baseline_df['rouge1_f1'].std():.4f})")
print(f"  ROUGE-2 F1:   {baseline_df['rouge2_f1'].mean():.4f} (std: {baseline_df['rouge2_f1'].std():.4f})")
print(f"  ROUGE-L F1:   {baseline_df['rougeL_f1'].mean():.4f} (std: {baseline_df['rougeL_f1'].std():.4f})")
print(f"  BERTScore F1: {baseline_df['bertscore_f1'].mean():.4f} (std: {baseline_df['bertscore_f1'].std():.4f})")
print(f"  BLEU:         {baseline_df['bleu'].mean():.4f} (std: {baseline_df['bleu'].std():.4f})")
print(f"  Length ratio: {baseline_df['length_ratio'].mean():.4f} (std: {baseline_df['length_ratio'].std():.4f})")
print(f"  Perplexity:   {baseline_df['perplexity'].mean():.2f} (std: {baseline_df['perplexity'].std():.2f})")


# ============================================================
# STEP 4: Prepare training data
# ============================================================
# PYTORCH CONCEPT 11: Training Data Format
#
# For fine-tuning a causal LLM, each training example is a
# single string that the model learns to predict token by token.
#
# Format:  instruction + input + expected output
#
# The model learns: "when I see this instruction and input,
#                    I should generate this output"
#
# FIX #1: Uses build_prompt() — the SAME function used in evaluation.
# This ensures the model sees identical formatting during training and testing.

print("\n" + "=" * 55)
print("STEP 4: Preparing training data")
print("=" * 55)

from datasets import Dataset

def format_training_example(row):
    """Format a single training example using the UNIFIED prompt builder."""
    return {
        "text": build_prompt(
            row["text"],
            include_response=True,
            summary_text=row["summary"]
        )
    }

# apply formatting to all training examples
train_data = []
for _, row in train_df.iterrows():
    train_data.append(format_training_example(row))

train_dataset = Dataset.from_list(train_data)
print(f"Training examples: {len(train_dataset)}")
print(f"Sample (first 300 chars):\n{train_data[0]['text'][:300]}...")


# ============================================================
# STEP 5: Setup LoRA (Low-Rank Adaptation)
# ============================================================
# PYTORCH CONCEPT 12: What is LoRA / QLoRA?
#
# Full fine-tuning: update ALL parameters (1B+ weights)
#   - Slow, needs lots of memory
#   - Changes the entire model
#
# LoRA: freeze the model, add tiny "adapter" layers
#   - Only train ~1-2% of parameters
#   - Much faster, much less memory
#   - Almost as good as full fine-tuning
#
# How it works:
#   Original weight matrix W: [4096 x 4096] = 16M parameters
#   LoRA adds two small matrices:
#     A: [4096 x 16]  = 65K parameters
#     B: [16 x 4096]  = 65K parameters
#     Total: 130K vs 16M = 99% fewer parameters to train!
#
#   Output = W·x + (A·B)·x
#            ↑        ↑
#         frozen    trainable
#
# r=16       → rank of adapter matrices (higher = more capacity, more memory)
# lora_alpha → scaling factor (usually 2x r)
# target_modules → which layers to add LoRA to

print("\n" + "=" * 55)
print("STEP 5: Setting up LoRA adapters")
print("=" * 55)

from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    r=16,                           # rank — smaller = faster, larger = better quality
    lora_alpha=32,                  # scaling factor
    target_modules=["q_proj", "v_proj"],  # add LoRA to attention layers
    lora_dropout=0.05,              # dropout for regularization
    bias="none",                    # don't train biases
    task_type=TaskType.CAUSAL_LM    # we're fine-tuning a causal language model
)

model = get_peft_model(model, lora_config)

# PYTORCH CONCEPT 13: requires_grad
#
# Every parameter has a requires_grad flag:
#   True  → PyTorch tracks this parameter, computes gradients, updates it
#   False → frozen, not updated during training
#
# LoRA freezes the base model (requires_grad=False)
# and only trains the adapter layers (requires_grad=True)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters:     {total:,}")
print(f"Trainable parameters: {trainable:,} ({100*trainable/total:.2f}%)")
print(f"Frozen parameters:    {total - trainable:,} ({100*(total-trainable)/total:.2f}%)")


# ============================================================
# STEP 6: Train (fine-tune)
# ============================================================
# PYTORCH CONCEPT 14: Training Loop
#
# Under the hood, training repeats this loop:
#
#   for each batch of data:
#       1. FORWARD PASS:  predictions = model(input)
#       2. COMPUTE LOSS:  loss = how wrong were the predictions?
#       3. BACKWARD PASS: loss.backward()  → compute gradients
#       4. UPDATE WEIGHTS: optimizer.step() → nudge weights to reduce loss
#       5. ZERO GRADIENTS: optimizer.zero_grad() → reset for next batch
#
# The SFTTrainer (Supervised Fine-Tuning Trainer) from HuggingFace
# handles all of this for us. But underneath, it's doing exactly
# the above loop.
#
# Key training parameters:
#   num_train_epochs     → how many times to loop through all data
#   per_device_batch_size → how many examples per step
#   learning_rate        → how big each weight update is
#                          too high = unstable, too low = slow
#   gradient_accumulation → simulate larger batches with limited memory
#   warmup_steps         → start with small learning rate, ramp up

print("\n" + "=" * 55)
print("STEP 6: Fine-tuning with LoRA")
print("=" * 55)
print("This will take ~20-40 minutes on M5 Pro...")
print("You can watch the loss decrease over time.\n")

from trl import SFTTrainer, SFTConfig

# PYTORCH CONCEPT 15: SFTConfig (Training Configuration)
#
# This configures everything about the training loop:
training_args = SFTConfig(
    output_dir="./legal-llm-finetuned",       # where to save checkpoints
    num_train_epochs=2,                        # go through data 2 times
    per_device_train_batch_size=2,             # 2 examples per step
    gradient_accumulation_steps=4,             # effective batch = 2 * 4 = 8
    learning_rate=2e-4,                        # how fast to learn (0.0002)
    weight_decay=0.01,                         # regularization (prevent overfitting)
    warmup_steps=20,                           # ramp up learning rate slowly
    logging_steps=10,                          # print loss every 10 steps
    save_steps=100,                            # save checkpoint every 100 steps
    save_total_limit=2,                        # keep only last 2 checkpoints
    fp16=False,                                # not needed on MPS
    bf16=False,                                # not supported on all devices
    optim="adamw_torch",                       # optimizer (Adam with weight decay)
    report_to="none",                          # don't send logs to wandb etc
    max_grad_norm=0.3,                         # clip gradients to prevent explosion
    max_length=1024,                           # max tokens per training example
)

# PYTORCH CONCEPT 16: SFTTrainer
#
# SFT = Supervised Fine-Tuning
# It wraps the training loop and handles:
#   - Batching data
#   - Moving tensors to GPU
#   - Forward pass, loss computation, backward pass
#   - Gradient clipping
#   - Learning rate scheduling
#   - Checkpointing
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    args=training_args,
)

# PYTORCH CONCEPT 17: What happens during trainer.train()
#
# Epoch 1:
#   Step 1:  batch of 2 examples → loss=3.2  (model is bad)
#   Step 2:  batch of 2 examples → loss=3.1
#   ...
#   Step 50: batch of 2 examples → loss=2.1  (model is improving!)
#
# Epoch 2:
#   Step 51: batch of 2 examples → loss=1.9  (learning from same data again)
#   ...
#   Step 100: batch of 2 examples → loss=1.5 (much better!)
#
# The loss should DECREASE over time.
# If it goes up → learning rate too high or overfitting.

t_train_start = time.time()
trainer.train()
t_train_total = time.time() - t_train_start
print(f"\nFine-tuning complete! Training time: {t_train_total:.1f}s ({t_train_total/60:.1f} min)")


# ============================================================
# STEP 7: Measure AFTER performance
# ============================================================
# PYTORCH CONCEPT 18: Evaluation After Training
#
# Now we run the SAME evaluation as before (Step 3)
# but with the fine-tuned model.
# The LoRA weights are now part of the model — they modify
# the output of the attention layers.
#
# Because we use:
#   - Same prompt format (build_prompt)
#   - Same greedy decoding (do_sample=False)
#   - Same eval cases (eval_df)
# the ONLY difference is the LoRA weights. Any improvement
# in ROUGE or perplexity is directly from fine-tuning.

print("\n" + "=" * 55)
print("STEP 7: Measuring AFTER performance")
print("=" * 55)

model.eval()

finetuned_results = []
finetuned_gen_times = []
print(f"\nGenerating fine-tuned summaries ({n_eval} cases)...")
t_finetuned_start = time.time()
for i in range(n_eval):
    row = eval_df.iloc[i]
    t_gen_start = time.time()
    gen_summary = generate_summary(model, tokenizer, row["text"])
    t_gen = time.time() - t_gen_start
    finetuned_gen_times.append(t_gen)

    metrics = compute_all_metrics(row["summary"], gen_summary)
    ppl = compute_perplexity(model, tokenizer, row["text"], row["summary"])

    metrics["perplexity"] = round(ppl, 2)
    metrics["gen_time_s"] = round(t_gen, 2)
    finetuned_results.append(metrics)

    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Case {i+1}/{n_eval}: R1={metrics['rouge1_f1']:.4f} BERT={metrics['bertscore_f1']:.4f} BLEU={metrics['bleu']:.4f} PPL={ppl:.2f} gen={t_gen:.1f}s")

t_finetuned_total = time.time() - t_finetuned_start
finetuned_df = pd.DataFrame(finetuned_results)
print(f"\n  After-eval time: {t_finetuned_total:.1f}s | Avg inference: {np.mean(finetuned_gen_times):.2f}s/case")


# ============================================================
# STEP 8: Compare results
# ============================================================
# FIX #6: Report standard deviation alongside mean
# This shows whether the improvement is within noise or statistically real.
# A +10% change with std of 20% is noise.
# A +10% change with std of 3% is real.

print("\n" + "=" * 70)
print("  COMPARISON: BEFORE vs AFTER FINE-TUNING")
print(f"  Evaluated on {n_eval} cases | Greedy decoding | Conditional perplexity")
print("=" * 70)

metrics = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "bleu", "length_ratio", "perplexity"]
labels  = ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1", "BERTScore F1", "BLEU", "Length Ratio", "Perplexity"]

print(f"  {'Metric':<15} {'Before':>12} {'After':>12} {'Change':>10} {'Std(B)':>8} {'Std(A)':>8}")
print(f"  {'-'*65}")

for metric, label in zip(metrics, labels):
    before_mean = baseline_df[metric].mean()
    after_mean  = finetuned_df[metric].mean()
    before_std  = baseline_df[metric].std()
    after_std   = finetuned_df[metric].std()

    if before_mean != 0:
        change = f"{((after_mean - before_mean) / before_mean) * 100:+.1f}%"
    else:
        change = "N/A"

    print(f"  {label:<15} {before_mean:>12.4f} {after_mean:>12.4f} {change:>10} {before_std:>8.4f} {after_std:>8.4f}")

print(f"  {'-'*65}")
print(f"  ROUGE: higher = better  |  Perplexity: lower = better")
print(f"  Std = standard deviation across {n_eval} eval cases")
print("=" * 70)

# also show per-case improvement distribution
rouge1_diffs = [ft["rouge1_f1"] - bl["rouge1_f1"] for ft, bl in zip(finetuned_results, baseline_results)]
improved = sum(1 for d in rouge1_diffs if d > 0)
print(f"\n  ROUGE-1 improved in {improved}/{n_eval} cases ({100*improved/n_eval:.0f}%)")
print(f"  Mean per-case ROUGE-1 change: {np.mean(rouge1_diffs):+.4f}")
print(f"  Median per-case ROUGE-1 change: {np.median(rouge1_diffs):+.4f}")


# ============================================================
# STEP 9: Save results to JSON + Save model
# ============================================================
# Every run is persisted to results/run_history.json
# so you can compare across different models/configs later.
#
# PYTORCH CONCEPT 19: Saving Models
#
# model.save_pretrained() saves:
#   - LoRA adapter weights (small, ~50-100 MB)
#   - NOT the base model (that stays on HuggingFace)
#
# To use later:
#   base_model = AutoModelForCausalLM.from_pretrained("meta-llama/...")
#   model = PeftModel.from_pretrained(base_model, "./legal-llm-finetuned")

print("\n" + "=" * 55)
print("STEP 9: Saving results + model")
print("=" * 55)

import json
import subprocess
from datetime import datetime

# save fine-tuned model
save_path = f"./legal-llm-finetuned/{model_name.replace('/', '_')}"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Model saved to: {save_path}")

disk_result = subprocess.run(["du", "-sh", save_path], capture_output=True, text=True)
print(f"Model size on disk: {disk_result.stdout.strip()}")

# get memory usage
import psutil
mem = psutil.virtual_memory() if "psutil" in dir() else None
try:
    import psutil
    mem_total_gb = round(psutil.virtual_memory().total / 1e9, 1)
    mem_used_gb  = round(psutil.virtual_memory().used / 1e9, 1)
except ImportError:
    mem_total_gb = None
    mem_used_gb  = None

# build run record with ALL params + timings
run_record = {
    "timestamp":         datetime.now().isoformat(),
    "model_name":        model_name,

    # all hyperparams as a single config blob — easy to compare runs
    "config": {
        "model_name":             model_name,
        "total_params":           total,
        "trainable_params":       trainable,
        "trainable_pct":          round(100 * trainable / total, 2),
        "lora_rank":              lora_config.r,
        "lora_alpha":             lora_config.lora_alpha,
        "lora_dropout":           lora_config.lora_dropout,
        "lora_target_modules":    list(lora_config.target_modules),
        "train_cases":            len(train_df),
        "eval_cases":             n_eval,
        "epochs":                 int(training_args.num_train_epochs),
        "batch_size":             int(training_args.per_device_train_batch_size),
        "gradient_accumulation":  int(training_args.gradient_accumulation_steps),
        "effective_batch_size":   int(training_args.per_device_train_batch_size) * int(training_args.gradient_accumulation_steps),
        "learning_rate":          training_args.learning_rate,
        "weight_decay":           training_args.weight_decay,
        "warmup_steps":           training_args.warmup_steps,
        "max_grad_norm":          training_args.max_grad_norm,
        "max_length":             int(training_args.max_length),
        "input_char_limit":       INPUT_CHAR_LIMIT,
        "summary_char_limit":     SUMMARY_CHAR_LIMIT,
        "max_new_tokens":         200,
        "decoding":               "greedy",
        "perplexity_type":        "conditional (prompt-masked)",
        "torch_dtype":            "float16",
        "optimizer":              training_args.optim,
    },

    # timing
    "timing": {
        "model_load_s":              round(t_model_load, 1),
        "baseline_eval_total_s":     round(t_baseline_total, 1),
        "baseline_avg_inference_s":  round(np.mean(baseline_gen_times), 2),
        "training_total_s":          round(t_train_total, 1),
        "training_total_min":        round(t_train_total / 60, 1),
        "finetuned_eval_total_s":    round(t_finetuned_total, 1),
        "finetuned_avg_inference_s": round(np.mean(finetuned_gen_times), 2),
    },

    # environment
    "environment": {
        "device":         device,
        "pytorch_version": torch.__version__,
        "ram_total_gb":   mem_total_gb,
        "ram_used_gb":    mem_used_gb,
    },

    "baseline": {m + "_mean": round(baseline_df[m].mean(), 4) for m in metrics} | {m + "_std": round(baseline_df[m].std(), 4) for m in metrics},
    "finetuned": {m + "_mean": round(finetuned_df[m].mean(), 4) for m in metrics} | {m + "_std": round(finetuned_df[m].std(), 4) for m in metrics},
    "improvement": {
        "rouge1_f1_pct": round(((finetuned_df["rouge1_f1"].mean() - baseline_df["rouge1_f1"].mean()) / baseline_df["rouge1_f1"].mean()) * 100, 1) if baseline_df["rouge1_f1"].mean() != 0 else 0,
        "rouge2_f1_pct": round(((finetuned_df["rouge2_f1"].mean() - baseline_df["rouge2_f1"].mean()) / baseline_df["rouge2_f1"].mean()) * 100, 1) if baseline_df["rouge2_f1"].mean() != 0 else 0,
        "rougeL_f1_pct": round(((finetuned_df["rougeL_f1"].mean() - baseline_df["rougeL_f1"].mean()) / baseline_df["rougeL_f1"].mean()) * 100, 1) if baseline_df["rougeL_f1"].mean() != 0 else 0,
        "bertscore_f1_pct": round(((finetuned_df["bertscore_f1"].mean() - baseline_df["bertscore_f1"].mean()) / baseline_df["bertscore_f1"].mean()) * 100, 1) if baseline_df["bertscore_f1"].mean() != 0 else 0,
        "bleu_pct": round(((finetuned_df["bleu"].mean() - baseline_df["bleu"].mean()) / baseline_df["bleu"].mean()) * 100, 1) if baseline_df["bleu"].mean() != 0 else 0,
        "perplexity_pct": round(((finetuned_df["perplexity"].mean() - baseline_df["perplexity"].mean()) / baseline_df["perplexity"].mean()) * 100, 1) if baseline_df["perplexity"].mean() != 0 else 0,
        "cases_improved": improved,
        "cases_improved_pct": round(100 * improved / n_eval, 0),
    },
    "per_case_baseline":  baseline_results,
    "per_case_finetuned": finetuned_results,
    "model_save_path":    save_path,
}

# append to run history file
history_path = "./results/run_history.json"
os.makedirs("./results", exist_ok=True)

if os.path.exists(history_path):
    with open(history_path, "r") as f:
        history = json.load(f)
else:
    history = []

history.append(run_record)

with open(history_path, "w") as f:
    json.dump(history, f, indent=2)

print(f"Run saved to: {history_path}")
print(f"Total runs in history: {len(history)}")

# ── Print comparison of ALL runs so far ──────────────────────
print("\n" + "=" * 85)
print("  ALL RUNS COMPARISON")
print("=" * 85)
print(f"  {'#':<4} {'Model':<35} {'R1':>7} {'R2':>7} {'BERT':>7} {'BLEU':>7} {'PPL':>7} {'Train':>8} {'Inf/s':>7}")
print(f"  {'-'*91}")

for idx, run in enumerate(history):
    name = run["model_name"]
    r1   = run["finetuned"].get("rouge1_f1_mean", 0)
    r2   = run["finetuned"].get("rouge2_f1_mean", 0)
    bert = run["finetuned"].get("bertscore_f1_mean", 0)
    bleu = run["finetuned"].get("bleu_mean", 0)
    ppl  = run["finetuned"].get("perplexity_mean", 0)
    t_train = run.get("timing", {}).get("training_total_min", 0)
    t_inf   = run.get("timing", {}).get("finetuned_avg_inference_s", 0)
    print(f"  {idx+1:<4} {name:<35} {r1:>7.4f} {r2:>7.4f} {bert:>7.4f} {bleu:>7.4f} {ppl:>7.2f} {t_train:>7.1f}m {t_inf:>6.2f}s")

# find best run
best_idx = max(range(len(history)), key=lambda i: history[i]["finetuned"]["rouge1_f1_mean"])
print(f"\n  Best model (by ROUGE-1): Run #{best_idx+1} — {history[best_idx]['model_name']}")
print("=" * 85)

print("\n" + "=" * 55)
print("  ALL DONE!")
print("=" * 55)
print(f"  Base model:       {model_name}")
print(f"  Training cases:   {len(train_df)}")
print(f"  Eval cases:       {n_eval}")
print(f"  LoRA rank:        {lora_config.r}")
print(f"  Epochs:           {int(training_args.num_train_epochs)}")
print(f"  Input char limit: {INPUT_CHAR_LIMIT}")
print(f"  Decoding:         greedy (deterministic)")
print(f"  Perplexity:       conditional (prompt-masked)")
print(f"  Model saved to:   {save_path}")
print(f"  History saved to: {history_path}")
print("=" * 55)
