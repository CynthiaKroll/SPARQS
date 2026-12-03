# VGG-11 Multi-Precision Quantization (Python Reference Model)

Standalone Python implementation of the **VGG-11** architecture on CIFAR-10 featuring **Joint Weight and Activation (W=A) Multi-Precision Quantization** with **True Integer Execution**.

This package contains **ONLY** the Python model and quantization pipeline, decoupled from any C, RISC-V, or FPGA hardware targets.

---

## 📁 Package Structure

```
.
├── models/
│   ├── vgg.py                              # VGG-11 PyTorch architecture with BatchNorm
│   ├── integer_inference.py                # True integer modules (IntegerConv2d, IntegerLinear, IntegerVGGWrapper)
│   └── mqf_simulator.py                    # Multi-Precision Fake-Quantization Wrapper (for reference)
├── VGG11BN_CIFAR10_delta5_weight.json      # Multi-Precision configuration for Weights (Delta <= 5%)
├── VGG11BN_CIFAR10_delta5_activation.json  # Multi-Precision configuration for Activations (Delta <= 5%)
├── VGG11BN_CIFAR10_uniform8.pth            # Pretrained 8-bit Baseline Checkpoint
├── VGG11BN_CIFAR10_uniform8_calibrated.pth # Pre-calibrated Activation Ranges
├── npu_inference_integer.py                # True Integer inference (single-image test + scale inspection)
├── test_accuracy_integer.py                # Accuracy comparison: FakeQuant vs True Integer
├── npu_inference.py                        # Legacy fake-quantization inference script
├── test_accuracy.py                        # Legacy fake-quantization accuracy script
├── calibrate_and_save.py                   # Script to re-calibrate activation ranges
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
Runs on a single CIFAR-10 test image using discrete integer operations throughout convolution/linear layers:

```bash
# Mixed-Precision mode
python npu_inference_integer.py --mode mqf

# View all exposed scales (i_scale, w_scale, o_scale) across layers
python npu_inference_integer.py --mode mqf --show-scales
```

### 3. Compare Accuracy (FakeQuant vs True Integer)
Evaluates test accuracy on CIFAR-10 comparing the original simulated FP32 fake quantization against true integer execution:
```bash
python test_accuracy_integer.py --mode mqf
```

---

## 🔬 How to Inject Errors into Integer Values (For Fault Injection Experiments)

Each layer (`IntegerConv2d` and `IntegerLinear` inside `models/integer_inference.py`) performs computation on actual integer values:

1. **Input Quantization**:
   $$x_{int} = \text{clamp}\left(\left\lfloor \frac{x}{s_x} + zp_x \right\rceil, 0, 2^{b_a}-1\right)$$
   *(Exposed per layer as `act_scale` / `i_scale` and `act_zero_point`)*

2. **Weight Quantization**:
   $$w_{int}[c] = \text{clamp}\left(\left\lfloor \frac{w[c]}{s_w[c]} \right\rceil, -2^{b_w-1}, 2^{b_w-1}-1\right)$$
   *(Exposed per layer as `scale_w` / `w_scale`)*

3. **Integer MAC Accumulation**:
   $$\text{acc}_{int32} = \text{Conv2D}(x_{int} - zp_x, w_{int})$$
   The accumulator output holds discrete integer sums (`int32` range).

4. **Dequantization**:
   $$\text{out}_{float} = \text{acc}_{int32} \times (s_w \times s_x) + \text{bias}$$

5. **Output Requantization Scale (for next layer)**:
   *(Exposed per layer as `out_scale` / `o_scale` and `out_zero_point`)*

### Example: How You Can Access and Modify Integer Outputs

Inside Python or your own script:

```python
import json, torch
from models.vgg import vgg11_bn
from models.integer_inference import IntegerVGGWrapper

device = torch.device("cpu")
model = vgg11_bn(num_classes=10)
ckpt = torch.load("VGG11BN_CIFAR10_uniform8.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])

with open("VGG11BN_CIFAR10_delta5_weight.json") as f: w_cfg = json.load(f)
with open("VGG11BN_CIFAR10_delta5_activation.json") as f: a_cfg = json.load(f)

wrapper = IntegerVGGWrapper(model, w_cfg, a_cfg)
wrapper.calibrate("VGG11BN_CIFAR10_uniform8_calibrated.pth", device)
wrapper.eval()

# 1. Inspect any layer's scales:
scales = wrapper.get_layer_scales("features.4")
print("Input activation scale (i_scale):", scales["act_scale"])
print("Weight scales (w_scale):", scales["scale_w"])
print("Output requant scale (o_scale):", scales["out_scale"])

# 2. In models/integer_inference.py line ~185 (IntegerConv2d.forward):
# You can directly inject bit errors into `acc_int32` before the de-quantization step:
#
#     acc_int32 = F.conv2d(x_shifted, w_int_full, ...)
#     acc_int32 = your_bit_flip_function(acc_int32)   # <--- INJECT ERROR HERE
#     out_float = acc_int32 * combined_scale
```

---

## 📋 Replaced Integer Layers (VGG-11-BN)

All Conv2d and Linear layers are wrapped with integer counterparts:
- Conv layers: `features.0`, `features.4`, `features.8`, `features.11`, `features.15`, `features.18`, `features.22`, `features.25`
- Linear layers: `classifier.0`, `classifier.3`, `classifier.6`
