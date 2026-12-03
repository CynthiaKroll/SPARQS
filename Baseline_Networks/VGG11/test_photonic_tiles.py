import torch
from models.vgg import vgg11_bn

model = vgg11_bn(num_classes=10)
checkpoint = torch.load(
    "VGG11BN_CIFAR10_uniform8.pth",
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

layer = model.classifier[6]
x = torch.randn(1, 4096)

# Original Linear result
y_original = layer(x)

# Tiled electronic result: 10 input values per tile
tile_size = 10
y_tiled = layer.bias.clone().unsqueeze(0)

for start in range(0, 4096, tile_size):
    end = min(start + tile_size, 4096)
    x_tile = x[:, start:end]
    w_tile = layer.weight[:, start:end]
    y_tiled += x_tile @ w_tile.T

print("Original shape:", y_original.shape)
print("Tiled shape:", y_tiled.shape)
print("Maximum difference:", (y_original - y_tiled).abs().max().item())
print("Tiled execution works:", torch.allclose(
    y_original, y_tiled, atol=1e-4
))