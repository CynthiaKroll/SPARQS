VGG11 Photonic-Aware Evaluation

Objective

Run the baseline VGG11, convert suitable operations to a photonic-aware version, compare results, and identify which operations belong to photonics or CMOS.



Baseline

Model: VGG11-BN

Dataset: CIFAR-10

Mode: Multi-precision fake quantisation

Device: Local CPU

Accuracy: 89.99%

Photonic-Aware Conversion

Converted:



8 Conv2d layers

3 Linear layers

Linear layers divided into 10 × 10 tiles

Total Linear tiles: 189,830

The conversion is a PyTorch photonic-aware emulation. It adds configurable noise to converted layers. It is not complete physical Photontorch execution.



Accuracy Results

Noise standard deviation	Accuracy	Change from baseline

0.000	89.99%	0.00 pp

0.001	89.62%	-0.37 pp

0.005	10.00%	-79.99 pp

0.010	approximately 10%	approximately -80 pp

0.020	10.00%	-79.99 pp

Main Finding

VGG11 preserves baseline accuracy without simulated photonic noise and tolerates noise of 0.001 with a small accuracy reduction. At noise levels of 0.005 and above, accuracy collapses to approximately random-guessing performance for CIFAR-10.



The noise values are modelling assumptions, not measurements from physical photonic hardware.



Photonics

Suitable photonic operations:



Convolution mapped to matrix multiplication

Linear layers

Matrix-vector multiplication

Multiply-accumulate operations

CMOS

Operations remaining conventional:



Batch normalisation

ReLU

Max pooling

Adaptive average pooling

Dropout

Memory and data movement

System control

Calibration

E/O and O/E conversion

Partial-sum accumulation

Conversion Overhead

Each photonic section requires:



Electronic data preparation

Electrical-to-optical conversion

Optical matrix computation

Optical-to-electrical conversion

Electronic accumulation and nonlinear processing

Too many photonic-CMOS boundaries can reduce the benefit of optical acceleration.



Runtime

The local CPU runs showed that photonic-aware emulation was slower than the baseline. This is Python simulation overhead and must not be interpreted as physical optical delay.



Not Yet Measured

The current experiment does not measure:



Physical optical power

Laser, modulator, DAC or ADC power

Physical optical delay

Energy per inference

Hardware throughput

Hardware energy efficiency

These require a defined photonic hardware energy and timing model.



Final Design Rule

Use photonics for large linear operations with high computation reuse.



Keep CMOS for nonlinear operations, memory, control, calibration, conversion and accumulation.



Status

Local VGG11 analysis is complete.



Remaining work:



Run the same evaluator on the HU GPU server

Record GPU simulation runtime

Add a hardware power and timing model when hardware parameters are defined


## HU A100 GPU Result

- Device: NVIDIA A100 80GB PCIe
- Noise standard deviation: 0.001
- Baseline accuracy: 89.97%
- Photonic-aware accuracy: 89.81%
- Accuracy change: -0.16 percentage points
- Baseline GPU simulation time: 83.61 seconds
- Photonic-aware GPU simulation time: 84.53 seconds
- GPU simulation overhead: 0.92 seconds

These times represent PyTorch simulation runtime, not physical optical delay.
