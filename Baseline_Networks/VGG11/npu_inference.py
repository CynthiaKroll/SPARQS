import time
import argparse
import json
import os
import torch
import torchvision
import torchvision.transforms as transforms
from models.vgg import vgg11_bn
from models.mqf_simulator import QATWrapper, PerChannelActivationQuantizer

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

CALIBRATED_CKPT = "VGG11BN_CIFAR10_uniform8_calibrated.pth"


def load_calibrated_quantizer_states(model, device):
    """Loads the pre-calibrated running_min/running_max for each activation
    quantizer from calibrate_and_save.py's output (calibrated on 2560 real
    images), instead of recalibrating on a single image at runtime."""
    if not os.path.exists(CALIBRATED_CKPT):
        raise FileNotFoundError(
            f"{CALIBRATED_CKPT} not found. Run calibrate_and_save.py first "
            f"to generate it (single-image calibration is not statistically "
            f"valid for the Linear classifier layers)."
        )
    ckpt = torch.load(CALIBRATED_CKPT, map_location=device, weights_only=False)
    quantizer_states = ckpt["quantizer_states"]

    loaded, missing = [], []
    for name, module in model.named_modules():
        if isinstance(module, PerChannelActivationQuantizer):
            # module is registered as "_act_q_<name with dots replaced by underscores>"
            orig_name = name.replace('_act_q_', '', 1).replace('_', '.')
            if orig_name in quantizer_states:
                state = quantizer_states[orig_name]
                module.running_min.copy_(state["running_min"].to(device))
                module.running_max.copy_(state["running_max"].to(device))
                module.initialized = True
                loaded.append(orig_name)
            else:
                missing.append(orig_name)

    print(f"    -> Loaded calibrated ranges for {len(loaded)} quantizer(s): {loaded}")
    if missing:
        print(f"    -> [!] Warning: no calibrated state found for: {missing} "
              f"(these will use uncalibrated defaults!)")


def main():
    parser = argparse.ArgumentParser(description="DATE 2027: NPU Evaluation Script")
    parser.add_argument('--mode', type=str, default='8bit', choices=['8bit', 'mqf'],
                        help='Evaluation mode: 8bit (baseline) or mqf (multi-precision json config)')
    args = parser.parse_args()

    print("========================================")
    print("  DATE 2027: NPU Evaluation Script      ")
    print(f"  Mode: {args.mode.upper()}")
    print("========================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Target NPU/Device mapped to: {device}")

    # 1. Load the CIFAR-10 Test Image (Class 3: Cat)
    print("[*] Fetching CIFAR-10 Test Image via torchvision...")
    try:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        for img, lbl in testset:
            if lbl == 3:
                image = img
                label = lbl
                break
        test_image = image.unsqueeze(0).to(device)
        print(f"[*] Successfully loaded CIFAR-10 image. True Label: {label} ({CLASSES[label]})")
    except Exception as e:
        print(f"[!] Warning: Could not download CIFAR-10 test image: {e}")
        test_image = torch.randn(1, 3, 32, 32).to(device)

    # 2. Load the Model
    print("[*] Loading VGG-11 Baseline Architecture...")
    model = vgg11_bn(num_classes=10)

    checkpoint_path = "VGG11BN_CIFAR10_uniform8.pth"
    try:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"[*] Checkpoint {checkpoint_path} loaded successfully.")
    except Exception as e:
        print(f"[!] Warning: Could not load {checkpoint_path}: {e}")
        print("[!] Proceeding with randomly initialized weights for latency benchmarking.")

    model.to(device)
    model.eval()

    # 2.5 Apply MQF Simulation if requested
    if args.mode == 'mqf':
        print("[*] Applying MQF Fake-Quantization Simulator...")
        w_config, a_config = {}, {}

        if os.path.exists("VGG11BN_CIFAR10_delta5_weight.json"):
            with open("VGG11BN_CIFAR10_delta5_weight.json", "r") as f:
                w_config = json.load(f)
            print("    -> Loaded granular weight config.")

        if os.path.exists("VGG11BN_CIFAR10_delta5_activation.json"):
            with open("VGG11BN_CIFAR10_delta5_activation.json", "r") as f:
                a_config = json.load(f)
            print("    -> Loaded activation config.")

        model = QATWrapper(model, w_config, a_config)
        model.to(device)
        model.eval()
        print("[*] MQF Simulator injected into PyTorch Graph.")

        # Use pre-calibrated activation ranges (from calibrate_and_save.py,
        # computed on 2560 real images) instead of recalibrating on this
        # single image, which is not statistically valid for the Linear
        # classifier layers (batch=1 -> 1 sample per channel -> scale collapses to 0).
        print(f"[*] Loading pre-calibrated activation ranges from {CALIBRATED_CKPT}...")
        load_calibrated_quantizer_states(model, device)

    model.eval()

    print("\n[*] Running test passes...")
    with torch.no_grad():
        for i in range(2):
            output = model(test_image)

    predicted_class = torch.argmax(output, dim=1).item()
    logits = output.squeeze(0).detach().cpu().tolist()
    logits_str = ", ".join(f"{v:.4f}" for v in logits)

    print("\n========================================")
    print("  NPU Evaluation Results:")
    print("========================================")
    print(f"Logits: [{logits_str}]")
    print(f"Predicted Class Output: {predicted_class} ({CLASSES[predicted_class]})")
    print("========================================")


if __name__ == '__main__':
    main()
