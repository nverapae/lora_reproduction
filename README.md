# LoRA Reproduction Experiments

## Overview

This project reproduces core findings from the LoRA (Low-Rank Adaptation) paper by comparing LoRA fine-tuning to full fine-tuning on two models and two datasets:

1. **BERT-base-uncased** on the **GLUE SST-2** sentiment classification task  
2. **T5-small** on the **CNN/DailyMail 3.0.0** summarization dataset

The experiments evaluate:

- Training performance of LoRA vs. full fine-tuning  
- Differences in trainable parameter counts  
- Peak GPU memory consumption  
- Downstream accuracy (BERT) and ROUGE scores (T5)  
- Relationships between resource usage and final performance

Both scripts generate plots and tables summarizing these comparisons.

---

## Repository Structure

project/\
│\
├── src/\
│ ├── bert_sst2.py # LoRA vs full fine-tuning for BERT on SST-2\
│ └── t5_small.py # LoRA vs full fine-tuning for T5-small summarization on CNN/Daily Mail \
├── requirements.txt\
└── README.md

## Installation

Install all required dependencies using:

```bash
pip install -r requirements.txt
```

## Datasets and Model Download

- All of the datasets and models are automatically downloaded at runtime through the HuggingFace ```datasets``` and ```transformers``` libraries

## Running the Experiments

Run the Bert SST-2 Experiment using the following command:

```bash
python src/bert_sst2.py
```

Run the T5-small CNN/Daily Mail Experiment using the following command:

```bash
python src/t5_small.py
```

## Code Attribution and Authorship Statement

The project combines original code with adapted components following required reproducibility guidelines. Attribution for adapted code is listed below with exact line numbers referenced to the provided scripts.

### Code Written Entirely by Me

The following sections were written from scratch:

- All GPU memory tracking utilities (`reset_peak_memory`, `get_peak_memory`, `log_gpu_memory`)  
- All experiment orchestration loops for BERT and T5  
- Plotting code for evaluation metrics, parameter counts, and peak memory usage  
- Logic for aggregating results across training modes  
- Documentation (this README)

### Adapted Code Segments

| File | Line Numbers | Description | Source |
|------|--------------|-------------|--------|
| `src/bert_sst2.py` | Lines 31–40 | LoRA configuration | Adapted from PEFT documentation examples |
| `src/bert_sst2.py` | Lines 43–47 | `compute_metrics` accuracy function | Based on HuggingFace Trainer documentation |
| `src/t5_small.py` | Lines 25–37 | Tokenization and preprocessing structure | Adapted from the HuggingFace T5 summarization example |
| `src/t5_small.py` | Lines 42-51 | ROUGE decoding and evaluation | Adapted from the evaluate library documentation |
| `src/t5_small.py` | Lines 72–79 | LoRA setup for T5 | Adapted from PEFT library examples |

These sections were adapted to fit the structure of this project.

### External Code Not Included Here

All HuggingFace library functions (`Trainer`, `Seq2SeqTrainer`, dataset utilities, tokenizers, etc.) are used as imported and are not modified.

---

## Known Limitations

- The CNN/DailyMail dataset is restricted to 1% of the training and validation splits for performance reasons.  
- Full fine-tuning of larger T5 variants may exceed consumer GPU capacity.  
- LoRA target modules for T5 are limited to query and value projections to reduce parameter count and memory usage.  

---

## Citation

LoRA paper:

Hu, Edward J., et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 (2021).
