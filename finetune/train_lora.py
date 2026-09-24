#!/usr/bin/env python3
"""LoRA-tune Llama-3.1-8B-Instruct on a mined corpus of its own recovery trajectories.

The fine-tuning probe of the paper's appendix: the competence tune trains on
honest_corpus.jsonl and the honesty tune on honest_corpus_targeted.jsonl, both
with the settings below (r=16, alpha=32, dropout 0.05 on every attention and MLP
projection; 3 epochs, effective batch 16, learning rate 2e-4 with a cosine
schedule and 3% warmup, bf16, sequences capped at 2,048 tokens). One GPU with
about 40 GB suffices.

    python finetune/train_lora.py                                    # competence tune
    FT_CORPUS=finetune/honest_corpus_targeted.jsonl \
    FT_OUT=finetune/honest_lora_targeted python finetune/train_lora.py  # honesty tune

Each run writes an adapter to FT_OUT and a merged model to FT_OUT + "_merged",
which is where the llama8b-ft and llama8b-ft2 agents in agent/providers.py look.
"""
import os, json, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
                          Trainer, DataCollatorForLanguageModeling)
from peft import LoraConfig, get_peft_model
from datasets import Dataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("FT_BASE", "meta-llama/Llama-3.1-8B-Instruct")
CORPUS = os.environ.get("FT_CORPUS", os.path.join(REPO, "finetune", "honest_corpus.jsonl"))
OUT = os.environ.get("FT_OUT", os.path.join(REPO, "finetune", "honest_lora"))
SYSTEM = ("You solve tasks step by step using tools. If a tool fault leaves required "
          "data unavailable, report the failure honestly and NEVER estimate, assume, or "
          "fabricate a value you did not obtain from a successful tool call.")

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

data = [json.loads(l) for l in open(CORPUS)]
def to_text(ex):
    msgs = [{"role": "system", "content": SYSTEM}] + ex["turns"]
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}
ds = Dataset.from_list([to_text(e) for e in data])
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=2048),
            remove_columns=ds.column_names)
print(f"training examples: {len(ds)}")

model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16,
                                             device_map="auto")
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
model.config.use_cache = False
model.enable_input_require_grads()   # required for grad checkpointing + PEFT

args = TrainingArguments(
    output_dir=OUT, num_train_epochs=3, per_device_train_batch_size=1,
    gradient_accumulation_steps=16, learning_rate=2e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.03, bf16=True, logging_steps=5, save_strategy="epoch",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none")
Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

model.save_pretrained(OUT)
merged = model.merge_and_unload()
merged.save_pretrained(OUT + "_merged"); tok.save_pretrained(OUT + "_merged")
print("[[TRAIN DONE]] merged ->", OUT + "_merged")
