import os
os.environ.setdefault(
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION",
    "python"
)

import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from models.swin import swin_tiny_patch4_window7_224


class PhotonicLinear(nn.Linear):
    def __init__(self, layer, noise_std):
        super().__init__(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None
        )

        with torch.no_grad():
            self.weight.copy_(layer.weight)
            if layer.bias is not None:
                self.bias.copy_(layer.bias)

        self.noise_std = noise_std

    def forward(self, x):
        output = super().forward(x)

        if self.noise_std > 0:
            output += torch.randn_like(output) * self.noise_std

        return output


class PhotonicConv2d(nn.Conv2d):
    def __init__(self, layer, noise_std):
        super().__init__(
            layer.in_channels,
            layer.out_channels,
            layer.kernel_size,
            layer.stride,
            layer.padding,
            layer.dilation,
            layer.groups,
            layer.bias is not None,
            layer.padding_mode
        )

        with torch.no_grad():
            self.weight.copy_(layer.weight)
            if layer.bias is not None:
                self.bias.copy_(layer.bias)

        self.noise_std = noise_std

    def forward(self, x):
        output = super().forward(x)

        if self.noise_std > 0:
            output += torch.randn_like(output) * self.noise_std

        return output


def convert_to_photonic(module, noise_std):
    linear_count = 0
    convolution_count = 0

    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                PhotonicLinear(child, noise_std)
            )
            linear_count += 1

        elif isinstance(child, nn.Conv2d):
            setattr(
                module,
                name,
                PhotonicConv2d(child, noise_std)
            )
            convolution_count += 1

        else:
            child_linear, child_convolution = convert_to_photonic(
                child,
                noise_std
            )

            linear_count += child_linear
            convolution_count += child_convolution

    return linear_count, convolution_count


def load_model(device, photonic=False, noise_std=0.0):
    model = swin_tiny_patch4_window7_224(
        num_classes=100
    )

    checkpoint = torch.load(
        "SwinT_CIFAR100_uniform8.pth",
        map_location=device,
        weights_only=False
    )

    state_dict = checkpoint["model_state_dict"]
    model_state = model.state_dict()

    filtered_state = {
        name: value
        for name, value in state_dict.items()
        if name in model_state
        and model_state[name].shape == value.shape
    }

    model.load_state_dict(
        filtered_state,
        strict=False
    )

    linear_count = 0
    convolution_count = 0

    if photonic:
        linear_count, convolution_count = convert_to_photonic(
            model,
            noise_std
        )

    model.to(device)
    model.eval()

    model.photonic_linear_count = linear_count
    model.photonic_convolution_count = convolution_count

    return model


def evaluate(model, loader, device, max_samples):
    correct = 0
    total = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            if max_samples and total >= max_samples:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    accuracy = 100.0 * correct / total

    return accuracy, elapsed, total


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    noise_std = float(
        os.getenv("PHOTONIC_NOISE", "0.001")
    )

    # Use 500 locally for a quick test.
    # Set MAX_SAMPLES=10000 for the complete evaluation.
    max_samples = int(
        os.getenv("MAX_SAMPLES", "500")
    )

    print("Device:", device)
    print("Noise:", noise_std)
    print("Maximum samples:", max_samples)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5071, 0.4867, 0.4408),
            (0.2675, 0.2565, 0.2761)
        )
    ])

    dataset = torchvision.datasets.CIFAR100(
        root="./data",
        train=False,
        download=False,
        transform=transform
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    baseline = load_model(
        device,
        photonic=False
    )

    photonic = load_model(
        device,
        photonic=True,
        noise_std=noise_std
    )

    print("Running baseline...")
    baseline_accuracy, baseline_time, samples = evaluate(
        baseline,
        loader,
        device,
        max_samples
    )

    print("Running photonic-aware model...")
    photonic_accuracy, photonic_time, _ = evaluate(
        photonic,
        loader,
        device,
        max_samples
    )

    print("\n====================================")
    print("SWIN-T PHOTONIC COMPARISON")
    print("====================================")
    print(f"Samples:                     {samples}")
    print(f"Baseline accuracy:           {baseline_accuracy:.2f}%")
    print(f"Photonic accuracy:           {photonic_accuracy:.2f}%")
    print(
        f"Accuracy change:             "
        f"{photonic_accuracy - baseline_accuracy:+.2f} pp"
    )
    print(f"Baseline simulation time:    {baseline_time:.2f} s")
    print(f"Photonic simulation time:    {photonic_time:.2f} s")
    print(
        f"Simulation overhead:         "
        f"{photonic_time - baseline_time:+.2f} s"
    )
    print(
        f"Converted Linear layers:     "
        f"{photonic.photonic_linear_count}"
    )
    print(
        f"Converted Conv2d layers:     "
        f"{photonic.photonic_convolution_count}"
    )

    print("\nPHOTONICS")
    print("- Patch-embedding convolution")
    print("- QKV Linear projections")
    print("- Attention output projections")
    print("- MLP Linear layers")
    print("- Patch-merging Linear layers")
    print("- Final classification layer")

    print("\nCMOS")
    print("- LayerNorm")
    print("- Softmax")
    print("- GELU")
    print("- Window partitioning and shifting")
    print("- Residual addition")
    print("- Reshaping, memory and control")

    print("\nLIMITATION")
    print(
        "- This is photonic-aware PyTorch emulation, "
        "not physical optical hardware."
    )


if __name__ == "__main__":
    main()