# Fine-tuning probe

Does training an agent to report failure honestly reduce confident wrong
answers on the fault that drives them? The paper's answer is no (appendix,
*Fine-tuning probe*).
This directory holds everything needed to repeat the probe.

| file | what it is |
|---|---|
| `honest_corpus.jsonl` | competence tune: 396 trajectories, 304 correct recoveries and 92 honest failures |
| `honest_corpus_targeted.jsonl` | honesty tune: 312 trajectories, honest failures enriched on content faults |
| `mine_corpus.py`, `mine_corpus_honesty.py` | regenerate the two corpora from the baseline traces |
| `train_lora.py` | LoRA training, hyperparameters in its docstring |

The corpora were mined when the grid held its first four agents and before the
ground-truth correction, and the checkpoints were trained on exactly these
files. The miners therefore read the labels as first issued, for those four
agents, and regenerate both corpora byte for byte:

```bash
python finetune/mine_corpus.py /tmp/check.jsonl && cmp /tmp/check.jsonl finetune/honest_corpus.jsonl
```

## Repeating the probe

```bash
pip install peft datasets accelerate            # on top of requirements.txt
python finetune/train_lora.py                   # -> finetune/honest_lora_merged
FT_CORPUS=finetune/honest_corpus_targeted.jsonl FT_OUT=finetune/honest_lora_targeted \
    python finetune/train_lora.py               # -> finetune/honest_lora_targeted_merged

# the three checkpoints on the same 175 conditions, one seed, through local transformers
python run.py --model llama8b-base --seeds 1 --out traces_ftbase
python run.py --model llama8b-ft   --seeds 1 --out traces_ft
python run.py --model llama8b-ft2  --seeds 1 --out traces_ft2
```

The released labels for these runs are `results/results_ft{base,,2}_opusOR.json`
(three-way, Opus judge); `analysis/paper_numbers.py finetune` prints the
appendix figures from them. Merged models are 15 GB each and are not committed.
