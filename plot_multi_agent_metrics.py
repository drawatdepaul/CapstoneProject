import matplotlib.pyplot as plt

# Multi-agent scores only
metrics = [
    "Grounding",
    "Completeness",
    "Reasoning",
    "Cross-Source",
    "Coverage",
    "F1"
]

scores = [
    9.40,
    8.93,
    6.00,
    5.33,
    0.77,
    0.78
]

plt.figure(figsize=(9, 5))

bars = plt.bar(metrics, scores)

plt.title("Multi-Agent Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 10)

for bar, score in zip(bars, scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        f"{score:.2f}",
        ha="center",
        fontsize=10
    )

plt.tight_layout()
plt.savefig("multi_agent_evaluation_metrics.png", dpi=300)
plt.show()