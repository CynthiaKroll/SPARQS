import torch
import photontorch
from models.vgg import vgg11_bn

device = torch.device("cpu")

model = vgg11_bn(num_classes=10)

checkpoint = torch.load(
    "VGG11BN_CIFAR10_uniform8.pth",
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("VGG11 checkpoint loaded")
print("First photonic candidate:", model.classifier[6])
print("Photontorch version:", photontorch.__version__)