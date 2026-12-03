"""
test_accuracy_integer.py
========================

Full CIFAR-10 accuracy evaluation using TRUE INTEGER inference.

Compares:
  - Fake quantization (original FP32 simulation) accuracy
  - True integer inference accuracy

Usage
-----
  python test_accuracy_integer.py --mode mqf
"""

import argparse
import json
import os

import torch
import torchvision
import torchvision.transforms as transforms

from models.vgg import vgg11_bn
from models.integer_inference import IntegerVGGWrapper
from models.mqf_simulator import QATWrapper, PerChannelActivationQuantizer

CALIBRATED_CKPT    = "VGG11BN_CIFAR10_uniform8_calibrated.pth"
WEIGHT_CONFIG_PATH = "VGG11BN_CIFAR10_delta5_weight.json"
ACT_CONFIG_PATH    = "VGG11BN_CIFAR10_delta5_activation.json"


def load_calibrated_states(model, device):
    """Load pre-calibrated activation quantizer ranges (for fake-quant baseline)."""
    ckpt = torch.load(CALIBRATED_CKPT, map_location=device, weights_only=False)
    states = ckpt.get("quantizer_states", {})
    for name, module in model.named_modules():
        if isinstance(module, PerChannelActivationQuantizer):
            orig = name.replace("_act_q_", "", 1).replace("_", ".")
            if orig in states:
                st = states[orig]
                module.running_min.copy_(st["running_min"].to(device))
                module.running_max.copy_(st["running_max"].to(device))
                module.initialized = True


def evaluate(model, loader, device, desc=""):
    """Run inference and return top-1 accuracy (%)."""
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100.0 * correct / total
    print(f"  {desc:<45} Accuracy: {acc:.2f}%  ({correct}/{total})")
    return acc


def main():
    parser = argparse.ArgumentParser(
        description="DATE 2027: Integer vs FakeQuant Accuracy Comparison"
    )
    parser.add_argument("--mode", choices=["8bit", "mqf"], default="mqf")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print(f"  DATE 2027: Integer Inference Accuracy Evaluation")
    print(f"  Mode: {args.mode.upper()}  |  Device: {device}")
    print(f"{'='*70}\n")

    # --- Dataloader ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=256, shuffle=False, num_workers=0)

    # --- Base model ---
    def fresh_model():
        m = vgg11_bn(num_classes=10)
        ckpt = torch.load("VGG11BN_CIFAR10_uniform8.pth", map_location=device,
                          weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(device)
        m.eval()
        return m

    # --- Configs ---
    with open(WEIGHT_CONFIG_PATH) as f:
        w_cfg = json.load(f)
    with open(ACT_CONFIG_PATH) as f:
        a_cfg = json.load(f)

    if args.mode == "8bit":
        w_cfg = {k: [8]*len(v) for k, v in w_cfg.items()}
        a_cfg = {k: [8]*len(v) for k, v in a_cfg.items()}

    print("Evaluating models...\n")

    # 1. Fake-Quantization baseline (original FP32 simulation)
    print("[1] Fake Quantization (original FP32 simulation):")
    m_fake = QATWrapper(fresh_model(), w_cfg, a_cfg)
    m_fake.to(device)
    m_fake.eval()
    if os.path.exists(CALIBRATED_CKPT):
        load_calibrated_states(m_fake, device)
    acc_fake = evaluate(m_fake, testloader, device, "FakeQuant (FP32 simulation)")
    del m_fake

    # 2. True Integer Inference (no errors)
    print("\n[2] True Integer Inference:")
    m_int = fresh_model()
    wrapper = IntegerVGGWrapper(m_int, w_cfg, a_cfg)
    wrapper.to(device)
    wrapper.eval()
    if os.path.exists(CALIBRATED_CKPT):
        wrapper.calibrate(CALIBRATED_CKPT, device)
    acc_int = evaluate(wrapper, testloader, device, "True Integer Inference")

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  FakeQuant (FP32, original):   {acc_fake:.2f}%")
    print(f"  True Integer Inference:       {acc_int:.2f}%")
    print(f"  Difference:                   {abs(acc_fake - acc_int):.2f}%")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
