# VGG11 Photonic-Aware Evaluation

## Workflow

1. Ran the original VGG11 on CIFAR-10.
2. Created a photonic-aware version.
3. Added simulated noise to all Conv2d and Linear layers.
4. Ran both models on the same test set.
5. Compared accuracy.
6. Identified Photonics and CMOS operations.

## Results

- Device: Local CPU
- Simulated noise: 0.001
- Original accuracy: 89.99%
- Photonic-aware accuracy: 89.43%
- Accuracy change: -0.56 percentage points

## Photonics

- 8 Conv2d layers
- 3 Linear layers
- Matrix multiplication
- Multiply-accumulate operations

## CMOS

- BatchNorm
- ReLU
- Pooling
- Dropout
- Memory and data movement
- System control

## Conclusion

The photonic-aware VGG11 retained most of the original accuracy. At simulated noise 0.001, accuracy decreased by only 0.56 percentage points.

This is software-based photonic-aware emulation, not physical photonic hardware. Physical power, delay and energy efficiency were not measured.