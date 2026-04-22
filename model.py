# model.py (FIXED VERSION)

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import evaluate

print("Model file loaded ✅")

# -----------------------------
# Load Dataset
# -----------------------------
dataset = load_dataset("billsum", split="train[:50]")

# -----------------------------
# Load ROUGE
# -----------------------------
rouge = evaluate.load("rouge")

# -----------------------------
# Model Loader
# -----------------------------
def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if "gpt2" in model_name:
        model = AutoModelForCausalLM.from_pretrained(model_name)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return tokenizer, model

# -----------------------------
# Generate Summary
# -----------------------------
def generate_summary(model_name, text):
    tokenizer, model = load_model(model_name)

    if "gpt2" in model_name:
        inputs = tokenizer.encode(
            "summarize: " + text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )
        outputs = model.generate(inputs, max_length=120)
    else:
        inputs = tokenizer(
            "summarize: " + text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )
        outputs = model.generate(
            inputs["input_ids"],
            max_length=120,
            num_beams=4
        )

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary

# -----------------------------
# Compute ROUGE
# -----------------------------
def compute_rouge(prediction, reference):
    scores = rouge.compute(
        predictions=[prediction],
        references=[reference]
    )
    return scores

# -----------------------------
# Get Dataset Sample
# -----------------------------
def get_sample(index):
    text = dataset[index]["text"]
    summary = dataset[index]["summary"]
    return text, summary