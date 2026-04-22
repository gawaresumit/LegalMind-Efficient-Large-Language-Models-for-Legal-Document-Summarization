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