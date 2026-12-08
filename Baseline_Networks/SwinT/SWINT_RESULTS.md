\# Swin-T Photonic-Aware Evaluation



\## Workflow



1\. Ran the original Swin-T on CIFAR-100.

2\. Inspected the architecture.

3\. Selected Linear and Conv2d operations for photonics.

4\. Added simulated noise to those operations.

5\. Ran both models on the same full test set.

6\. Compared accuracy and identified Photonics vs CMOS.



\## Results



\- Test images: 10,000

\- Device: Local CPU

\- Simulated noise: 0.01

\- Checkpoint-reported baseline: 89.13%

\- Reproduced original accuracy: 88.99%

\- Photonic-aware accuracy: 88.32%

\- Accuracy change: -0.67 percentage points



\## Photonics



\- 52 Linear layers

\- 1 patch-embedding Conv2d layer

\- QKV projections

\- Attention output projections

\- MLP Linear layers

\- Patch-merging projections

\- Final classifier



\## CMOS



\- LayerNorm

\- Softmax

\- GELU

\- Window partitioning and shifting

\- Residual addition

\- Reshaping

\- Memory and control



\## Conclusion



The photonic-aware Swin-T retained most of the original accuracy. At simulated noise 0.01, accuracy decreased by 0.67 percentage points.



This is software-based photonic-aware emulation, not physical photonic hardware. Physical power, delay and efficiency were not measured.

