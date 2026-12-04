# Swin-Tiny Multi-Precision Quantization (Python Reference Model)

Standalone Python implementation of the **Swin-Tiny (Swin-T)** Vision Transformer on CIFAR-100 featuring **Joint Weight and Activation Multi-Precision Quantization** with **True Integer Execution**.

This package contains **ONLY** the Python model and integer quantization pipeline, completely decoupled from any C, RISC-V, or FPGA hardware targets. All file paths used in this package are **purely relative**.

---

## 📁 Package Structure

```
.
├── models/
│   ├── swin.py                             # Swin-Tiny PyTorch architecture for CIFAR-100 (100 classes)
│   ├── integer_inference.py                # True integer modules (IntegerConv2d, IntegerLinear, IntegerModelWrapper)
│   └── __init__.py
├── SwinT_CIFAR100_delta5_weight.json       # Multi-Precision configuration for Weights (Delta <= 5%)
├── SwinT_CIFAR100_delta5_activation.json   # Multi-Precision configuration for Activations (Delta <= 5%)
├── SwinT_CIFAR100_uniform8.pth             # Pretrained 8-bit Baseline Checkpoint
├── npu_inference_integer.py                # True Integer inference (single-sample test + scale inspection)
├── requirements.txt                        # Python dependencies
└── README.md                               # This documentation
```

---

## ⚡ Quick Start: True Integer Inference

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run True Integer Inference
Runs a forward pass using discrete integer operations throughout linear and projection layers:

```bash
# Standard test sample (mixed precision with channel reordering)
python npu_inference_integer.py --mode mqf

# View sample exposed scales (i_scale, w_scale, o_scale) across layers
python npu_inference_integer.py --mode mqf --show-scales

# Optional: Download/load real CIFAR-100 dataset image into ./data
python npu_inference_integer.py --mode mqf --download-dataset
```

---

## 📊 Loading Real CIFAR-100 Dataset Images (Optional)

If you wish to run evaluation or error-injection over real CIFAR-100 images, you can load them directly using PyTorch:

```python
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])

# Automatically downloads CIFAR-100 to ./data if not present:
testset = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=32, shuffle=False)
```

---

## 🔬 How to Inject Errors into Integer Values (For Fault Injection Experiments)

Each layer (`IntegerConv2d` and `IntegerLinear` inside `models/integer_inference.py`) performs computation on actual integer values:

1. **Input Quantization**:
   $$x_{int} = \text{clamp}\left(\left\lfloor \frac{x}{s_x} + zp_x \right\rceil, 0, 2^{b_a}-1\right)$$
   *(Exposed per layer as `act_scale` / `i_scale` and `act_zero_point`)*

2. **Weight Quantization & Channel Reordering**:
   $$w_{int}[c] = \text{clamp}\left(\left\lfloor \frac{w[c]}{s_w[c]} \right\rceil, -2^{b_w-1}, 2^{b_w-1}-1\right)$$
   Channels are sorted by bit-width (`reorder_channels=True`) so identical bit-widths are contiguous for hardware packing. *(Exposed per layer as `scale_w` / `w_scale`)*

3. **Integer MAC Accumulation**:
   $$\text{acc}_{int32} = \text{Linear}(x_{int} - zp_x, w_{int})$$
   The accumulator output holds discrete integer sums (`int32` range).

4. **Dequantization**:
   $$\text{out}_{float} = \text{acc}_{int32} \times (s_w \times s_x) + \text{bias}$$

5. **Output Requantization Scale (for next layer)**:
   *(Exposed per layer as `out_scale` / `o_scale` and `out_zero_point`)*

---

## 🛠️ Direct Python Usage Example

```python
import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import json, torch
from models.swin import swin_tiny_patch4_window7_224
from models.integer_inference import IntegerModelWrapper

device = torch.device("cpu")
model = swin_tiny_patch4_window7_224(num_classes=100)
ckpt = torch.load("SwinT_CIFAR100_uniform8.pth", map_location=device, weights_only=False)
sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
model_sd = model.state_dict()
filtered_sd = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
model.load_state_dict(filtered_sd, strict=False)

with open("SwinT_CIFAR100_delta5_weight.json") as f: w_cfg = json.load(f)
with open("SwinT_CIFAR100_delta5_activation.json") as f: a_cfg = json.load(f)

# Wrap with True Integer execution and channel reordering
wrapper = IntegerModelWrapper(model, w_cfg, a_cfg, reorder_channels=True)
wrapper.eval()

# Inspect layer scales for error injection:
sample_layer = list(wrapper.int_layers.keys())[0]
scales = wrapper.get_layer_scales(sample_layer)
print("Layer:", sample_layer)
print("i_scale:", scales["act_scale"])
print("w_scale:", scales["scale_w"])
print("o_scale:", scales["out_scale"])
```
