import os
import copy
import json
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from models.vgg import vgg11_bn
from models.mqf_simulator import (
    QATWrapper,
    PerChannelActivationQuantizer
)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

noise = float(os.getenv("PHOTONIC_NOISE", "0.001"))


def load_model():
    model = vgg11_bn(num_classes=10)

    checkpoint = torch.load(
        "VGG11BN_CIFAR10_uniform8.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open("VGG11BN_CIFAR10_delta5_weight.json") as file:
        weight_config = json.load(file)

    with open("VGG11BN_CIFAR10_delta5_activation.json") as file:
        activation_config = json.load(file)

    return QATWrapper(
        model,
        weight_config,
        activation_config
    ).to(device)


def add_photonic_noise(model):
    converted = {"conv": 0, "linear": 0}

    def noise_hook(module, inputs, output):
        return output + torch.randn_like(output) * noise

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.register_forward_hook(noise_hook)
            converted["conv"] += 1

        elif isinstance(module, nn.Linear):
            module.register_forward_hook(noise_hook)
            converted["linear"] += 1

    return converted


def calibrate(model, loader):
    for module in model.modules():
        if isinstance(module, PerChannelActivationQuantizer):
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

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)

            labels = labels.to(device)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    )
])

dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=False,
    transform=transform
)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=256,
    shuffle=False
)

# 1. Run the original network
baseline = load_model()

# 2. Create and convert the photonic-aware network
photonic = load_model()
converted = add_photonic_noise(photonic)

# 3. Calibrate and evaluate both
calibrate(baseline, loader)
calibrate(photonic, loader)

baseline_accuracy = evaluate(baseline, loader)
photonic_accuracy = evaluate(photonic, loader)

# 4. Compare
print("Device:", device)
print("Noise:", noise)
print(f"Original:       {baseline_accuracy:.2f}%")
print(f"Photonic-aware: {photonic_accuracy:.2f}%")
print(
    f"Difference:     "
    f"{photonic_accuracy - baseline_accuracy:+.2f} pp"
)

print(
    f"\nPhotonics: {converted['conv']} Conv2d "
    f"+ {converted['linear']} Linear layers"
)

print(
    "CMOS: BatchNorm, ReLU, pooling, Dropout, "
    "memory and control"
)