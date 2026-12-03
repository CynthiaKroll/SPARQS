"""
npu_inference_integer.py
========================

DATE 2027 — True Integer Inference Script for VGG-11 on CIFAR-10.

Unlike ``npu_inference.py`` (which uses fake quantization / FP32 computation),
this script:
  - Keeps weights and activations as INTEGER values throughout the convolution.
  - Exposes per-layer scales for activations (i_scale), weights (w_scale),
    and outputs (o_scale) — matching the C/FPGA implementation.
  - De-quantises back to float32 only for BatchNorm / ReLU / next-layer input.

Usage
-----
  python npu_inference_integer.py --mode mqf
  python npu_inference_integer.py --mode mqf --show-scales
"""

import argparse
import json
import os
import sys

import torch
import torchvision
import torchvision.transforms as transforms

from models.vgg import vgg11_bn
from models.integer_inference import IntegerVGGWrapper

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

CALIBRATED_CKPT   = "VGG11BN_CIFAR10_uniform8_calibrated.pth"
WEIGHT_CONFIG_PATH = "VGG11BN_CIFAR10_delta5_weight.json"
ACT_CONFIG_PATH    = "VGG11BN_CIFAR10_delta5_activation.json"


def main():
    parser = argparse.ArgumentParser(
        description="DATE 2027: True Integer NPU Inference Script"
    )
    parser.add_argument("--mode", choices=["8bit", "mqf"], default="mqf",
                        help="8bit = uniform 8-bit baseline, mqf = mixed precision")
    parser.add_argument("--show-scales", action="store_true",
                        help="Print all quantization scales (i_scale, w_scale, o_scale) "
                             "for every layer after inference")
    args = parser.parse_args()

    print("=" * 60)
    print("  DATE 2027: True Integer NPU Inference")
    print(f"  Mode: {args.mode.upper()}")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    # 1. Load CIFAR-10 test image (class 3 = cat)
    print("[*] Loading CIFAR-10 test image (class=cat)...")
    try:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])
        testset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform)
        for img, lbl in testset:
            if lbl == 3:
                test_image = img.unsqueeze(0).to(device)
                true_label = lbl
                break
        print(f"[*] Image loaded. True label: {true_label} ({CLASSES[true_label]})")
    except Exception as e:
        print(f"[!] Could not load CIFAR-10: {e}. Using random image.")
        test_image = torch.randn(1, 3, 32, 32, device=device)
        true_label = -1

    # 2. Load base model
    print("[*] Loading VGG-11-BN architecture and checkpoint...")
    model = vgg11_bn(num_classes=10)
    ckpt  = torch.load("VGG11BN_CIFAR10_uniform8.pth", map_location=device,
                       weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print("[*] Base checkpoint loaded.")

    if args.mode == "8bit":
        with open(WEIGHT_CONFIG_PATH) as f:
            w_cfg = json.load(f)
        w_cfg_8 = {k: [8] * len(v) for k, v in w_cfg.items()}
        with open(ACT_CONFIG_PATH) as f:
            a_cfg = json.load(f)
        a_cfg_8 = {k: [8] * len(v) for k, v in a_cfg.items()}
        wrapper = IntegerVGGWrapper(model, w_cfg_8, a_cfg_8)
    else:
        with open(WEIGHT_CONFIG_PATH) as f:
            w_cfg = json.load(f)
        with open(ACT_CONFIG_PATH) as f:
            a_cfg = json.load(f)
        wrapper = IntegerVGGWrapper(model, w_cfg, a_cfg)

    wrapper.to(device)
    wrapper.eval()

    # 3. Load calibration (pre-computed activation scales)
    if os.path.exists(CALIBRATED_CKPT):
        print(f"[*] Loading calibrated activation ranges from {CALIBRATED_CKPT}...")
        wrapper.calibrate(CALIBRATED_CKPT, device)
    else:
        print(f"[!] {CALIBRATED_CKPT} not found — using per-batch statistics.")

    # 4. Run integer inference
    print("\n[*] Running integer forward pass...")
    with torch.no_grad():
        output = wrapper(test_image)

    predicted = torch.argmax(output, dim=1).item()
    logits = output.squeeze(0).cpu().tolist()
    logits_str = ", ".join(f"{v:.4f}" for v in logits)

    print("\n" + "=" * 60)
    print("  Integer Inference Results")
    print("=" * 60)
    print(f"  Logits    : [{logits_str}]")
    print(f"  Predicted : {predicted} ({CLASSES[predicted]})")
    print(f"  True Label: {true_label} ({CLASSES[true_label] if true_label >= 0 else 'N/A'})")
    print(f"  Correct   : {'YES' if predicted == true_label else 'NO'}")
    print("=" * 60)

    # 5. Optionally show all scales
    if args.show_scales:
        print("\n" + "=" * 60)
        print("  Per-Layer Quantization Scales")
        print("  (i_scale = act_scale, w_scale = scale_w, o_scale = out_scale)")
        print("=" * 60)
        for name in wrapper.int_layers:
            scales = wrapper.get_layer_scales(name)
            print(f"\n  Layer: {name}")
            print(f"    i_scale (act_scale)  : {scales['act_scale'].item():.8f}")
            print(f"    i_zp    (act_zp)     : {scales['act_zero_point'].item():.1f}")
            print(f"    w_scale (per-ch mean): {scales['scale_w'].mean().item():.8f}")
            print(f"    o_scale (per-ch mean): {scales['out_scale'].mean().item():.8f}")
            print(f"    o_zp    (per-ch mean): {scales['out_zero_point'].mean().item():.1f}")
            print(f"    weight_bits          : {set(scales['weight_bits'])}")
            print(f"    act_bits             : {set(scales['act_bits'])}")


if __name__ == "__main__":
    main()
