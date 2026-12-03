import json
import torch
import torchvision
import torchvision.transforms as transforms
from models.vgg import vgg11_bn
from models.mqf_simulator import QATWrapper, PerChannelActivationQuantizer

device = torch.device("cpu")
model = vgg11_bn(num_classes=10)
ckpt = torch.load("VGG11BN_CIFAR10_uniform8.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()  # freeze BatchNorm on the pretrained checkpoint stats BEFORE wrapping

with open("VGG11BN_CIFAR10_delta5_weight.json", "r") as f:
    w_config = json.load(f)
with open("VGG11BN_CIFAR10_delta5_activation.json", "r") as f:
    a_config = json.load(f)

model = QATWrapper(model, w_config, a_config)
model.eval()  # keep the whole wrapper (incl. inner model's BatchNorm) frozen in eval

# Only the activation quantizer submodules switch to train() to calibrate;
# BatchNorm and everything else stay in eval() the whole time, so their
# pretrained running stats are never touched by these calibration batches.
for m in model.modules():
    if isinstance(m, PerChannelActivationQuantizer):
        m.train()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False)

print("Calibrating on 10 batches (BatchNorm frozen, only activation quantizers update)...")
with torch.no_grad():
    for i, (images, _) in enumerate(testloader):
        if i >= 10: break
        model(images)

model.eval()  # switch quantizers back to eval (freeze the calibrated ranges) too

# Extract quantizer states
quantizer_states = {}
for name, module in model.named_modules():
    if hasattr(module, 'running_max') and hasattr(module, 'running_min'):
        # QATWrapper adds modules as _act_q_features_x
        # We need to map it back to "features.x"
        if name.startswith('_act_q_'):
            orig_name = name.replace('_act_q_', '').replace('_', '.')
            quantizer_states[orig_name] = {
                "running_min": module.running_min.detach().cpu(),
                "running_max": module.running_max.detach().cpu()
            }

print("Saving calibrated checkpoint...")
new_ckpt = {
    "model_state_dict": ckpt['model_state_dict'],
    "quantizer_states": quantizer_states
}
torch.save(new_ckpt, "VGG11BN_CIFAR10_uniform8_calibrated.pth")
print("Saved successfully!")
