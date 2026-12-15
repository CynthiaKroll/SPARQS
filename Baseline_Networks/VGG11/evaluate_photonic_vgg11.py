import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from analogvnn.nn.noise.GaussianNoise import GaussianNoise

from models.vgg import vgg11_bn
from models.mqf_simulator import (
    QATWrapper,
    PerChannelActivationQuantizer,
)


# --------------------------------------------------
# Reproducible evaluation
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Noise standard deviation selected through PowerShell:
# $env:PHOTONIC_NOISE="0.001"

noise_std = float(
    os.getenv("PHOTONIC_NOISE", "0.001")
)

# 255 quantisation levels correspond to:
# 2^8 - 1 = 255
#
# GaussianNoise requires exactly two parameters.
# leakage is calculated internally from std and precision.

analogvnn_noise = GaussianNoise(
    std=noise_std,
    precision=255,
).to(device)


def load_model():
    model = vgg11_bn(num_classes=10)

    checkpoint = torch.load(
        "VGG11BN_CIFAR10_uniform8.pth",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with open(
        "VGG11BN_CIFAR10_delta5_weight.json"
    ) as file:
        weight_config = json.load(file)

    with open(
        "VGG11BN_CIFAR10_delta5_activation.json"
    ) as file:
        activation_config = json.load(file)

    wrapped_model = QATWrapper(
        model,
        weight_config,
        activation_config,
    )

    return wrapped_model.to(device)


def add_analogvnn_noise(model):
    converted = {
        "conv": 0,
        "linear": 0,
    }

    def analogvnn_noise_hook(
        module,
        inputs,
        output,
    ):
        # Uses the actual AnalogVNN GaussianNoise class.
        #
        # AnalogVNN implementation:
        # torch.normal(mean=output, std=noise_std)

        return analogvnn_noise(output)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.register_forward_hook(
                analogvnn_noise_hook
            )

            converted["conv"] += 1

        elif isinstance(module, nn.Linear):
            module.register_forward_hook(
                analogvnn_noise_hook
            )

            converted["linear"] += 1

    return converted


def calibrate(model, loader):
    for module in model.modules():
        if isinstance(
            module,
            PerChannelActivationQuantizer,
        ):
            module.train()

    with torch.no_grad():
        for batch, (images, _) in enumerate(loader):
            if batch >= 10:
                break

            model(images.to(device))

    model.eval()


def evaluate(model, loader):
    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100.0 * correct / total


transform = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
    ),
])


dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=False,
    transform=transform,
)


loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=256,
    shuffle=False,
)


# --------------------------------------------------
# Load baseline and AnalogVNN model
# --------------------------------------------------

baseline = load_model()

photonic = load_model()

converted = add_analogvnn_noise(
    photonic
)


# --------------------------------------------------
# Calibrate both models
# --------------------------------------------------

calibrate(
    baseline,
    loader,
)

calibrate(
    photonic,
    loader,
)


# Reset the random seed before evaluation
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# Evaluate
# --------------------------------------------------

baseline_accuracy = evaluate(
    baseline,
    loader,
)

photonic_accuracy = evaluate(
    photonic,
    loader,
)


# --------------------------------------------------
# Results
# --------------------------------------------------

print("=" * 60)
print("VGG11 ANALOGVNN PHOTONIC-AWARE EVALUATION")
print("=" * 60)

print("Device:", device)
print("Dataset: CIFAR-10 test set")
print("Seed:", SEED)

print(
    "Noise implementation: "
    "AnalogVNN GaussianNoise"
)

print(
    f"Gaussian noise standard deviation: "
    f"{noise_std}"
)

print(
    "Quantisation precision levels:",
    int(analogvnn_noise.precision),
)

print(
    f"Calculated leakage: "
    f"{float(analogvnn_noise.leakage):.6f}"
)

print("-" * 60)

print(
    f"Original accuracy:       "
    f"{baseline_accuracy:.2f}%"
)

print(
    f"AnalogVNN accuracy:      "
    f"{photonic_accuracy:.2f}%"
)

print(
    f"Accuracy difference:     "
    f"{photonic_accuracy - baseline_accuracy:+.2f} "
    f"percentage points"
)

print("-" * 60)

print(
    f"Photonic-aware layers: "
    f"{converted['conv']} Conv2d + "
    f"{converted['linear']} Linear"
)

print(
    "CMOS layers: BatchNorm, ReLU, pooling, "
    "Dropout, memory and control"
)

print("-" * 60)

print(
    "Important: The Gaussian-noise implementation "
    "comes directly from AnalogVNN."
)

print(
    "The selected noise standard deviation is still "
    "an experimental sweep value."
)

print(
    "This is software emulation, not a physical "
    "VGG11 execution on photonic hardware."
)