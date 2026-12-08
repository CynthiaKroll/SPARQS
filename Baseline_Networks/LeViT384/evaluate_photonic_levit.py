import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from models.levit import levit_cifar


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

noise = float(os.getenv("PHOTONIC_NOISE", "0.001"))
max_samples = int(os.getenv("MAX_SAMPLES", "10000"))


def load_model():
    model = levit_cifar(num_classes=10)

    checkpoint = torch.load(
        "LeViT384_CIFAR10_uniform8.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


def add_photonic_noise(model):
    converted = {"linear": 0, "conv": 0}

    def noise_hook(module, inputs, output):
        return output + torch.randn_like(output) * noise

    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.register_forward_hook(noise_hook)
            converted["linear"] += 1

        elif isinstance(module, nn.Conv2d):
            module.register_forward_hook(noise_hook)
            converted["conv"] += 1

    return converted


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

            if total >= max_samples:
                break

    return 100 * correct / total, total


transform = transforms.Compose([
    transforms.Resize((224, 224)),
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
    batch_size=16,
    shuffle=False
)

# Original model
original = load_model()

# Photonic-aware model
photonic = load_model()
converted = add_photonic_noise(photonic)

# Run and compare
original_accuracy, samples = evaluate(original, loader)
photonic_accuracy, _ = evaluate(photonic, loader)

print("Device:", device)
print("Samples:", samples)
print("Noise:", noise)
print(f"Original:       {original_accuracy:.2f}%")
print(f"Photonic-aware: {photonic_accuracy:.2f}%")
print(
    f"Difference:     "
    f"{photonic_accuracy - original_accuracy:+.2f} pp"
)

print(
    f"\nPhotonics: {converted['linear']} Linear "
    f"+ {converted['conv']} Conv2d layers"
)

print(
    "CMOS: normalisation, Softmax, activations, "
    "residual addition, memory and control"
)