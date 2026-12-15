import matplotlib.pyplot as plt

noise_levels = [
    0.0001,
    0.001,
    0.002,
    0.005,
    0.008,
    0.01,
    0.1,
]

accuracies = [
    90.09,
    89.66,
    82.37,
    10.08,
    10.18,
    10.10,
    10.25,
]

baseline = 89.99

fig, ax = plt.subplots(figsize=(10, 6))

ax.semilogx(
    noise_levels,
    accuracies,
    marker="o",
    markersize=7,
    linewidth=2.5,
    label="AnalogVNN photonic-aware VGG11",
)

ax.axhline(
    baseline,
    color="grey",
    linestyle="--",
    linewidth=1.5,
    label="Reproduced baseline: 89.99%",
)

ax.axhline(
    10,
    color="red",
    linestyle=":",
    linewidth=1.5,
    label="Approximate chance level: 10%",
)

# Label only the informative points
important_points = {
    0.0001: 90.09,
    0.001: 89.66,
    0.002: 82.37,
    0.005: 10.08,
    0.1: 10.25,
}

label_offsets = {
    0.0001: (0, 10),
    0.001: (0, 10),
    0.002: (0, 10),
    0.005: (0, 12),
    0.1: (0, 12),
}

for noise, accuracy in important_points.items():
    ax.annotate(
        f"{accuracy:.2f}%",
        xy=(noise, accuracy),
        xytext=label_offsets[noise],
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

# Highlight the collapse region
ax.axvspan(
    0.002,
    0.005,
    color="orange",
    alpha=0.12,
    label="Sharp accuracy-loss region",
)

ax.set_xlabel("Gaussian noise standard deviation")
ax.set_ylabel("CIFAR-10 accuracy (%)")
ax.set_title("VGG11 Sensitivity to AnalogVNN Gaussian Noise")

ax.set_ylim(0, 100)

# Major grid only
ax.grid(
    True,
    which="major",
    alpha=0.3,
)

ax.legend(
    loc="lower left",
    frameon=True,
)

fig.tight_layout()

fig.savefig(
    "vgg11_analogvnn_accuracy_vs_noise.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()