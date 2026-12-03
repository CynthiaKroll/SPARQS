import time
import argparse
import json
import os
import torch
import torchvision
import torchvision.transforms as transforms
from models.vgg import vgg11_bn
from models.mqf_simulator import QATWrapper, PerChannelActivationQuantizer

CALIBRATED_CKPT = "VGG11BN_CIFAR10_uniform8_calibrated.pth"


def set_quantizer_calibration_mode(model, flag: bool):
    """Flips ONLY the activation quantizer submodules into train()/eval().
    Everything else (BatchNorm, etc.) must stay in eval() so it keeps using
    the pretrained running stats instead of being corrupted by calibration batches."""
    for m in model.modules():
        if isinstance(m, PerChannelActivationQuantizer):
            m.train(flag)


def load_calibrated_quantizer_states(model, device):
    ckpt = torch.load(CALIBRATED_CKPT, map_location=device, weights_only=False)
    quantizer_states = ckpt["quantizer_states"]
    loaded, missing = [], []
    for name, module in model.named_modules():
        if isinstance(module, PerChannelActivationQuantizer):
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
        print(f"    -> [!] Warning: no calibrated state found for: {missing}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='8bit', choices=['8bit', 'mqf'])
    parser.add_argument('--use-saved-calibration', action='store_true',
                         help=f'Load quantizer ranges from {CALIBRATED_CKPT} '
                              f'(produced by calibrate_and_save.py) instead of '
                              f're-calibrating on 10 batches here.')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False)

    model = vgg11_bn(num_classes=10)
    ckpt = torch.load("VGG11BN_CIFAR10_uniform8.pth", map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()  # freeze BatchNorm on the pretrained checkpoint stats BEFORE wrapping

    if args.mode == 'mqf':
        with open("VGG11BN_CIFAR10_delta5_weight.json", "r") as f:
            w_config = json.load(f)
        with open("VGG11BN_CIFAR10_delta5_activation.json", "r") as f:
            a_config = json.load(f)
        model = QATWrapper(model, w_config, a_config)
        model.to(device)
        model.eval()  # keep the whole wrapper (incl. inner model's BatchNorm) frozen

        if args.use_saved_calibration:
            print(f"Loading pre-calibrated activation ranges from {CALIBRATED_CKPT}...")
            load_calibrated_quantizer_states(model, device)
        else:
            print("Calibrating on 10 batches (BatchNorm frozen, only activation quantizers update)...")
            set_quantizer_calibration_mode(model, True)  # ONLY quantizers train, not BatchNorm
            with torch.no_grad():
                for i, (images, _) in enumerate(testloader):
                    if i >= 10: break
                    model(images.to(device))
            set_quantizer_calibration_mode(model, False)

    model.to(device)
    model.eval()

    correct = 0
    total = 0
    print(f"Evaluating Full CIFAR-10 Accuracy in {args.mode.upper()} mode...")
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Accuracy: {acc:.2f}%")

if __name__ == '__main__':
    main()
