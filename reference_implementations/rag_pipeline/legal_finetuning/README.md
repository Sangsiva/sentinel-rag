# Legal LLM Fine-Tuning

Fine-tunes LLaMA 3.2 1B on CaseSumm legal cases using QLoRA.
Compares ROUGE + perplexity before vs after fine-tuning.

## Setup

```bash
cd legal_finetuning
source .venv/bin/activate
python finetune_legal_llm.py
```

## What it does

1. Loads CaseSumm dataset (300 training cases, 20 eval cases)
2. Measures baseline ROUGE + perplexity (before fine-tuning)
3. Fine-tunes with LoRA adapters (only 1-2% of parameters)
4. Measures after ROUGE + perplexity
5. Prints comparison table
6. Saves fine-tuned model to `./legal-llm-finetuned/final/`

## Requirements

- Apple M5 Pro (MPS) or NVIDIA GPU (CUDA)
- ~6 GB RAM for 1B model
- ~30 min training time

## PyTorch Concepts Covered

19 concepts explained inline: tensors, devices, models, tokenizers,
inference, perplexity, LoRA, training loop, gradients, saving models.
