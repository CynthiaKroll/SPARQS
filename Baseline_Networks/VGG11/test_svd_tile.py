import torch
from models.vgg import vgg11_bn

model = vgg11_bn(num_classes=10)
checkpoint = torch.load(
    "VGG11BN_CIFAR10_uniform8.pth",
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])

W = model.classifier[6].weight[:, :10]
x = torch.randn(10)

direct = W @ x

U, S, Vh = torch.linalg.svd(W)
svd_output = U @ (S * (Vh @ x))

print("Tile shape:", W.shape)
print("Maximum difference:", (direct - svd_output).abs().max().item())
print("SVD works:", torch.allclose(direct, svd_output, atol=1e-5))