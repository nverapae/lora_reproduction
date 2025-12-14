import random, numpy as np, torch
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    TrainingArguments,
    Trainer
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Seed and helper functions
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable / total
    return total, trainable, pct

def build_model(mode):
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased")

    if mode.startswith("lora"):
        r = int(mode.split("-")[1])
        config = LoraConfig(
            r=r,
            lora_alpha=r*4,
            lora_dropout=0.1,
            target_modules=["query", "key", "value"],
            bias="none"
        )
        model = get_peft_model(model, config)
    return model

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

# GPU Memory Logging
def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_peak_memory():
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**2
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**2
        return peak_alloc, peak_reserved
    return 0, 0

# Dataset Preparation
set_seed(42)
ds = load_dataset("glue", "sst2")
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

def tokenize(b):
    return tokenizer(b["sentence"], truncation=True, padding="max_length", max_length=128)

ds = ds.map(tokenize, batched=True)
ds = ds.rename_column("label", "labels")
ds.set_format("torch", ["input_ids","attention_mask","labels"])

# Training Modes
bert_modes = ["lora-4", "lora-8", "full"]

# Store results
results = {
    "eval_loss": [],
    "trainable_params": [],
    "gpu_allocated": [],
    "gpu_reserved": [],
    "eval_accuracy": []
}

for mode in bert_modes:
    print(f"\nTraining {mode}")
    set_seed(42)

    model = build_model(mode)
    total_params, trainable_params, pct = count_params(model)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,} ({pct:.2f}%)")

    # Move model to GPU before logging
    if torch.cuda.is_available():
        model = model.to("cuda")

    # Reset peak before training
    reset_peak_memory()

    training_args = TrainingArguments(
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=2,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        compute_metrics=compute_metrics
    )

    # Train
    trainer.train()

    # Evaluation
    eval_results = trainer.evaluate()
    print("Evaluation:", eval_results)

    # Peak memory
    peak_alloc, peak_reserved = get_peak_memory()
    print(f"[{mode}] Peak Allocated: {peak_alloc:.1f} MB | Peak Reserved: {peak_reserved:.1f} MB")

    # Store results
    results["eval_loss"].append(eval_results["eval_loss"])
    results["eval_accuracy"].append(eval_results["eval_accuracy"])
    results["trainable_params"].append(trainable_params)
    results["gpu_allocated"].append(peak_alloc)
    results["gpu_reserved"].append(peak_reserved)

# Plot Evaluation Loss
plt.figure(figsize=(7,5))
plt.bar(bert_modes, results["eval_loss"], color="skyblue")
plt.ylabel("Evaluation Loss")
plt.title("BERT SST-2: Eval Loss Comparison")
plt.show()

# Plot Trainable Params vs Eval Loss
fig, ax1 = plt.subplots(figsize=(8,5))
ax2 = ax1.twinx()

ax1.bar(bert_modes, results["trainable_params"], color="orange", alpha=0.6, label="Trainable Params")
ax2.plot(bert_modes, results["eval_loss"], color="blue", marker="o", label="Eval Loss")

ax1.set_ylabel("Trainable Params")
ax2.set_ylabel("Evaluation Loss")
ax1.set_xlabel("Training Mode")
ax1.set_title("Trainable Params vs Eval Loss")
ax1.legend(loc="upper left")
ax2.legend(loc="upper right")
plt.show()

# Plot GPU Memory Usage
plt.figure(figsize=(7,5))
width=0.35
plt.bar([m for m in bert_modes], results["gpu_allocated"], width, label="Allocated MB", color="green")
plt.bar([m for m in bert_modes], results["gpu_reserved"], width, label="Reserved MB", color="red", alpha=0.6)
plt.ylabel("GPU Memory (MB)")
plt.title("GPU Memory Usage After Model Init")
plt.legend()
plt.show()

plt.figure(figsize=(7,5))
plt.bar(bert_modes, results["eval_accuracy"], color="green")
plt.ylabel("Evaluation Accuracy")
plt.title("BERT SST-2: Eval Accuracy Comparison")
plt.show()
