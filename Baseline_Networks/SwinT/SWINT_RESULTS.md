# Swin-T Photonic-Aware Evaluation

## Baseline

- Model: Swin-Tiny
- Dataset: CIFAR-100
- Test images: 10,000
- Checkpoint-reported baseline: 89.13%
- Reproduced baseline: 88.99%
- Device: NVIDIA A100 80GB PCIe

## Photonic-Aware Conversion

Converted:

- 52 Linear layers
- 1 patch-embedding Conv2d layer
- QKV projections
- Attention output projections
- MLP Linear layers
- Patch-merging Linear layers
- Final classifier

## GPU Accuracy Results

- Noise 0.000: 88.99%
- Noise 0.001: 89.09%
- Noise 0.005: 89.26%
- Noise 0.010: 88.07%

Small accuracy increases are random noise variation and should not be interpreted as improvements.

## Photonics

- Patch-embedding convolution
- QKV projections
- Attention output projections
- MLP Linear layers
- Patch-merging Linear layers
- Final classifier

## CMOS

- LayerNorm
- Softmax
- GELU
- Window partitioning and shifting
- Residual addition
- Reshaping
- Memory and control
- E/O and O/E conversion

## Conclusion

Swin-T remains stable through simulated noise 0.005. At noise 0.010, accuracy decreases by 0.92 percentage points.

This is photonic-aware PyTorch emulation. GPU runtime is simulation time, not physical optical delay. Physical power and energy efficiency are not measured.
