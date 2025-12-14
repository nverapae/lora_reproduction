import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast, Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import evaluate
import matplotlib.pyplot as plt
import numpy as np
import random

# Set seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Load dataset (tiny subset)
dataset = load_dataset("cnn_dailymail", "3.0.0", split="train[:1%]")
val_dataset = load_dataset("cnn_dailymail", "3.0.0", split="validation[:1%]")

# Tokenizer and preprocessing
tokenizer = T5TokenizerFast.from_pretrained("t5-small")
max_input_length = 512
max_target_length = 128

def preprocess(batch):
    inputs = tokenizer(batch["article"], max_length=max_input_length, truncation=True, padding="max_length")
    targets = tokenizer(batch["highlights"], max_length=max_target_length, truncation=True, padding="max_length")
    batch["input_ids"] = inputs["input_ids"]
    batch["attention_mask"] = inputs["attention_mask"]
    batch["labels"] = targets["input_ids"]
    return batch

dataset = dataset.map(preprocess, batched=True)
val_dataset = val_dataset.map(preprocess, batched=True)

dataset.set_format(type="torch", columns=["input_ids","attention_mask","labels"])
val_dataset.set_format(type="torch", columns=["input_ids","attention_mask","labels"])

# Metrics function
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return {k: round(v*100,2) for k,v in result.items()}

# Training Arguments (Seq2Seq)
training_args = Seq2SeqTrainingArguments(
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    learning_rate=3e-4,
    num_train_epochs=2,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
    fp16=torch.cuda.is_available(),
    predict_with_generate=True,
)

# Function to build model
def build_model(mode):
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    if mode.startswith("lora"):
        r = int(mode.replace("lora", ""))
        config = LoraConfig(
            r=r,
            lora_alpha=r*4,
            target_modules=["q","v"],
            lora_dropout=0.1,
            bias="none"
        )
        model = get_peft_model(model, config)
    return model

# Function to count parameters
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable / total
    return total, trainable, pct


# Train + evaluate models
modes = ["lora4", "lora8", "full"]
results = {}

# Helper function to log GPU memory
def log_gpu_memory(tag=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2  # MB
        reserved = torch.cuda.memory_reserved() / 1024**2   # MB
        print(f"[{tag}] Allocated: {allocated:.1f} MB | Reserved: {reserved:.1f} MB")
        return allocated, reserved
    return 0, 0

# Train + evaluate models with GPU memory logging
modes = ["lora4", "lora8", "full"]
results = {}

gpu_peak_allocated = []

for mode in modes:
    print(f"\nTraining {mode}")
    model = build_model(mode)

    # Move model to GPU
    if torch.cuda.is_available():
        model = model.to("cuda")

    # Count params
    total_params, trainable_params, pct = count_parameters(model)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,} ({pct:.4f}%)")

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    # Reset peak memory counter before training
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Train
    trainer.train()

    # Log peak memory after training
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
    gpu_peak_allocated.append(peak_mem)
    print(f"[{mode}] Peak GPU memory during training: {peak_mem:.1f} MB")

    # Evaluate
    eval_res = trainer.evaluate()
    print(f"{mode} evaluation: {eval_res}")

    # Save results
    results[mode] = {
        "rouge": eval_res,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "pct_trainable": pct,
        "peak_gpu_mem": peak_mem
    }

# Plot peak GPU memory comparison
x = np.arange(len(modes))
plt.figure(figsize=(8,5))
plt.bar(x, gpu_peak_allocated, color="skyblue")
plt.xticks(x, modes)
plt.ylabel("Peak GPU Memory (MB)")
plt.title("T5-small: Peak GPU Memory Usage During Training")
plt.show()

# Compare ROUGE metrics (plot)
rouge1 = [results[m]["rouge"]["eval_rouge1"] for m in modes]
rouge2 = [results[m]["rouge"]["eval_rouge2"] for m in modes]
rougeL = [results[m]["rouge"]["eval_rougeL"] for m in modes]

x = np.arange(len(modes))
width = 0.25

plt.figure(figsize=(8,5))
plt.bar(x - width, rouge1, width, label="ROUGE-1")
plt.bar(x, rouge2, width, label="ROUGE-2")
plt.bar(x + width, rougeL, width, label="ROUGE-L")
plt.xticks(x, modes)
plt.ylabel("ROUGE Score")
plt.title("T5-small: LoRA vs Full Fine-tuning")
plt.ylim(0, max(max(rouge1), max(rouge2), max(rougeL)) + 5)
plt.legend()
plt.show()

# Print final parameter table
print("\n=== Trainable Parameters Summary ===")
for mode in modes:
    print(f"\n{mode}:")
    print(f"  Total params:      {results[mode]['total_params']:,}")
    print(f"  Trainable params:  {results[mode]['trainable_params']:,}")
    print(f"  % Trainable:       {results[mode]['pct_trainable']:.4f}%")
