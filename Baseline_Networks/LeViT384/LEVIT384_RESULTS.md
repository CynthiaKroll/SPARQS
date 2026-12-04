# LeViT-384 Photonic-Aware Evaluation

## Baseline

- Model: LeViT-384
- Dataset: CIFAR-10
- Test images: 10,000
- Checkpoint-reported baseline: 97.64%
- Reproduced baseline: 97.64%
- Device: NVIDIA A100 80GB PCIe

## Photonic-Aware Conversion

Converted:

- 59 Linear layers
- 4 Conv2d layers
- QKV projections
- Attention output projections
- MLP Linear layers
- Downsampling projections
- Final classifier

## GPU Accuracy Results

- Noise 0.000: 97.64%
- Noise 0.001: 97.63%
- Noise 0.005: 97.60%
- Noise 0.010: 97.60%

## Photonics

- Convolution layers
- QKV projections
- Attention output projections
- MLP Linear layers
- Downsampling projections
- Final classifier

## CMOS

- BatchNorm and LayerNorm
- Softmax
- Hardswish and other activations
- Residual addition
- Reshaping
- Memory and control
- E/O and O/E conversion

## Conclusion

LeViT-384 remains stable through simulated noise 0.010. The maximum measured accuracy loss is 0.04 percentage points.

This is photonic-aware PyTorch emulation. GPU runtime is simulation time, not physical optical delay. Physical power and energy efficiency are not measured.
