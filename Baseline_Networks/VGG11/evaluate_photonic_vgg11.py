import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import os

from models.vgg import vgg11_bn
from models.mqf_simulator import (
    QATWrapper,
    PerChannelActivationQuantizer
)


class PhotonicConv2d(nn.Conv2d):
    """Photonic-aware Conv2d with configurable output noise."""

    def __init__(self, original_layer, noise_std=0.0):
        super().__init__(
            in_channels=original_layer.in_channels,
            out_channels=original_layer.out_channels,
            kernel_size=original_layer.kernel_size,
            stride=original_layer.stride,
            padding=original_layer.padding,
            dilation=original_layer.dilation,
            groups=original_layer.groups,
            bias=original_layer.bias is not None,
            padding_mode=original_layer.padding_mode
        )

        with torch.no_grad():
            self.weight.copy_(original_layer.weight)

            if original_layer.bias is not None:
                self.bias.copy_(original_layer.bias)

        self.noise_std = noise_std

    def forward(self, x):
        output = super().forward(x)

        if self.noise_std > 0:
            output = (
                output
                + torch.randn_like(output) * self.noise_std
            )

        return output


class PhotonicTiledLinear(nn.Module):
    """Photonic-aware tiled Linear layer."""

    def __init__(
        self,
        original_layer,
        tile_size=10,
        noise_std=0.0
    ):
        super().__init__()

        self.register_buffer(
            "weight",
            original_layer.weight.detach().clone()
        )

        self.register_buffer(
            "bias",
            original_layer.bias.detach().clone()
        )

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.tile_size = tile_size
        self.noise_std = noise_std

        self.input_tiles = (
            self.in_features + tile_size - 1
        ) // tile_size

        self.output_tiles = (
            self.out_features + tile_size - 1
        ) // tile_size

        self.num_tiles = (
            self.input_tiles * self.output_tiles
        )

    def forward(self, x):
        output = self.bias.unsqueeze(0).expand(
            x.size(0),
            self.out_features
        ).clone()

        # Split the input dimension into optical tiles.
        # All output channels are calculated together for speed.
        for start in range(
            0,
            self.in_features,
            self.tile_size
        ):
            end = min(
                start + self.tile_size,
                self.in_features
            )

            x_tile = x[:, start:end]
            weight_tile = self.weight[:, start:end]

            output += x_tile @ weight_tile.T

        if self.noise_std > 0:
            output = (
                output
                + torch.randn_like(output) * self.noise_std
            )

        return output


def set_quantizer_calibration_mode(model, flag):
    for module in model.modules():
        if isinstance(
            module,
            PerChannelActivationQuantizer
        ):
            module.train(flag)


def calibrate(model, testloader, device):
    set_quantizer_calibration_mode(model, True)

    with torch.no_grad():
        for index, (images, _) in enumerate(testloader):
            if index >= 10:
                break

            model(images.to(device))

    set_quantizer_calibration_mode(model, False)
    model.eval()


def evaluate(model, testloader, device):
    correct = 0
    total = 0

    model.eval()
    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (
                predictions == labels
            ).sum().item()

    elapsed_time = time.perf_counter() - start_time
    accuracy = 100.0 * correct / total

    return accuracy, elapsed_time


def load_model(
    device,
    photonic=False,
    noise_std=0.0,
    tile_size=10
):
    model = vgg11_bn(num_classes=10)

    checkpoint = torch.load(
        "VGG11BN_CIFAR10_uniform8.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    convolution_count = 0
    linear_count = 0
    linear_tiles = 0

    if photonic:
        # Convert all eight convolution layers.
        for index, layer in enumerate(model.features):
            if isinstance(layer, nn.Conv2d):
                model.features[index] = PhotonicConv2d(
                    layer,
                    noise_std=noise_std
                )

                convolution_count += 1

        # Convert all three Linear layers.
        for index in [0, 3, 6]:
            photonic_layer = PhotonicTiledLinear(
                model.classifier[index],
                tile_size=tile_size,
                noise_std=noise_std
            )

            linear_tiles += photonic_layer.num_tiles
            model.classifier[index] = photonic_layer
            linear_count += 1

    with open(
        "VGG11BN_CIFAR10_delta5_weight.json",
        "r"
    ) as file:
        weight_config = json.load(file)

    with open(
        "VGG11BN_CIFAR10_delta5_activation.json",
        "r"
    ) as file:
        activation_config = json.load(file)

    model.eval()

    model = QATWrapper(
        model,
        weight_config,
        activation_config
    )

    model.to(device)
    model.eval()

    model.photonic_convolution_count = (
        convolution_count
    )

    model.photonic_linear_count = linear_count
    model.photonic_linear_tiles = linear_tiles

    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tile_size = 10
    noise_std = float(os.getenv("PHOTONIC_NOISE", "0.001"))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        )
    ])

    testset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=False,
        transform=transform
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    baseline = load_model(
        device=device,
        photonic=False
    )

    photonic = load_model(
        device=device,
        photonic=True,
        noise_std=noise_std,
        tile_size=tile_size
    )

    print("Calibrating baseline...")
    calibrate(
        baseline,
        testloader,
        device
    )

    print("Calibrating photonic-aware model...")
    calibrate(
        photonic,
        testloader,
        device
    )

    print("Running baseline...")
    baseline_accuracy, baseline_time = evaluate(
        baseline,
        testloader,
        device
    )

    print("Running full photonic-aware model...")
    photonic_accuracy, photonic_time = evaluate(
        photonic,
        testloader,
        device
    )

    accuracy_change = (
        photonic_accuracy - baseline_accuracy
    )

    simulation_overhead = (
        photonic_time - baseline_time
    )

    print("\n======================================")
    print("VGG11 FULL PHOTONIC COMPARISON")
    print("======================================")

    print(
        f"Baseline accuracy:         "
        f"{baseline_accuracy:.2f}%"
    )

    print(
        f"Photonic accuracy:         "
        f"{photonic_accuracy:.2f}%"
    )

    print(
        f"Accuracy change:           "
        f"{accuracy_change:+.2f} percentage points"
    )

    print(
        f"Baseline simulation time:         "
        f"{baseline_time:.2f} s"
    )

    print(
        f"Photonic simulation time:  "
        f"{photonic_time:.2f} s"
    )

    print(
        f"Simulation overhead:   "
        f"{simulation_overhead:+.2f} s"
    )

    print(
        f"Noise standard deviation:  "
        f"{noise_std}"
    )

    print(
        f"Converted Conv2d layers:   "
        f"{photonic.photonic_convolution_count}"
    )

    print(
        f"Converted Linear layers:   "
        f"{photonic.photonic_linear_count}"
    )

    print(
        f"Linear {tile_size}x{tile_size} tiles:   "
        f"{photonic.photonic_linear_tiles}"
    )

    print("\nPHOTONICS")
    print("- 8 Conv2d layers")
    print("- 3 Linear layers")
    print("- Matrix multiplication")
    print("- Multiply-accumulate operations")

    print("\nCMOS")
    print("- 8 BatchNorm layers")
    print("- ReLU")
    print("- MaxPool")
    print("- AdaptiveAvgPool")
    print("- Dropout")
    print("- Memory and data movement")
    print("- Control and calibration")
    print("- E/O and O/E conversion")
    print("- Partial-sum accumulation")

    print("\nLIMITATIONS")
    print(
        "- This is photonic-aware emulation, "
        "not full physical Photontorch execution."
    )

    print(
        "- CPU time is simulation time, "
        "not physical optical delay."
    )

    print(
        "- Power and hardware efficiency are "
        "not measured without an energy model."
    )


if __name__ == "__main__":
    main()