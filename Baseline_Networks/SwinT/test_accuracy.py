import os
os.environ.setdefault(
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION",
    "python"
)

import time
import torch
import torchvision
import torchvision.transforms as transforms

from models.swin import swin_tiny_patch4_window7_224


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5071, 0.4867, 0.4408),
            (0.2675, 0.2565, 0.2761)
        )
    ])

    testset = torchvision.datasets.CIFAR100(
        root="./data",
        train=False,
        download=False,
        transform=transform
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model = swin_tiny_patch4_window7_224(
        num_classes=100
    )

    checkpoint = torch.load(
        "SwinT_CIFAR100_uniform8.pth",
        map_location=device,
        weights_only=False
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint
    )

    model_state = model.state_dict()

    filtered_state = {
        name: value
        for name, value in state_dict.items()
        if name in model_state
        and model_state[name].shape == value.shape
    }

    result = model.load_state_dict(
        filtered_state,
        strict=False
    )

    print(
        f"Loaded parameters: "
        f"{len(filtered_state)}/{len(model_state)}"
    )
    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    model.to(device)
    model.eval()

    correct = 0
    total = 0
    start = time.perf_counter()

    print("Evaluating CIFAR-100 baseline...")

    with torch.no_grad():
        for batch, (images, labels) in enumerate(testloader):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (
                predictions == labels
            ).sum().item()

            if (batch + 1) % 100 == 0:
                print(f"Processed {total}/{len(testset)}")

    elapsed = time.perf_counter() - start
    accuracy = 100.0 * correct / total

    print("\n====================================")
    print("SWIN-T BASELINE")
    print("====================================")
    print(f"Samples:             {total}")
    print(f"Baseline accuracy:   {accuracy:.2f}%")
    print(f"Simulation time:     {elapsed:.2f} seconds")
    print("Expected metadata:   89.13%")


if __name__ == "__main__":
    main()