# compare_models.py

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate
import pandas as pd

print("Loading dataset...")

# -----------------------------
# Load Dataset
# -----------------------------
dataset = load_dataset("billsum", split="test[:20]")

# -----------------------------
# Load ROUGE
# -----------------------------
rouge = evaluate.load("rouge")

# -----------------------------
# Models
# -----------------------------
models = {
    "FLAN-T5": "google/flan-t5-small",
    "BART": "facebook/bart-base",
    "PEGASUS": "google/pegasus-xsum",
    "T5": "t5-small",
    "DistilBART": "sshleifer/distilbart-cnn-12-6"
}

# -----------------------------
# Generate Summary
# -----------------------------
def generate_summary(model_name, text):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    outputs = model.generate(
        inputs["input_ids"],
        max_length=120,
        num_beams=4
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# Run Comparison
# -----------------------------
results = []

for name, path in models.items():
    print(f"\nRunning {name}...")

    predictions = []
    references = []

    for i in range(5):  # small sample
        text = dataset[i]["text"]
        ref = dataset[i]["summary"]

        pred = generate_summary(path, text)

        predictions.append(pred)
        references.append(ref)

    score = rouge.compute(predictions=predictions, references=references)

    results.append({
        "Model": name,
        "ROUGE-1": score["rouge1"],
        "ROUGE-2": score["rouge2"],
        "ROUGE-L": score["rougeL"]
    })

# -----------------------------
# Convert to Table
# -----------------------------
df = pd.DataFrame(results)

print("\nFinal Results:\n")
print(df)

# -----------------------------
# Save CSV
# -----------------------------
df.to_csv("model_comparison.csv", index=False)

print("\nSaved as model_comparison.csv ✅")

import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv("model_comparison.csv")

# -----------------------------
# Plot Graph
# -----------------------------
df.set_index("Model")[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].plot(kind="bar")

plt.title("Model Comparison (ROUGE Scores)")
plt.xlabel("Models")
plt.ylabel("Score")

plt.xticks(rotation=0)
plt.tight_layout()

# -----------------------------
# Save Graph as Image
# -----------------------------
plt.savefig("model_comparison_graph.png")

# Show Graph
plt.show()

print("Graph saved as model_comparison_graph.png ✅")