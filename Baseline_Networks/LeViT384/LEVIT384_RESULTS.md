\# LeViT-384 Photonic-Aware Evaluation



\## Workflow



1\. Ran the original LeViT-384 on CIFAR-10.

2\. Inspected the architecture.

3\. Selected Linear and Conv2d operations for photonics.

4\. Added simulated noise to those operations.

5\. Ran both models on the same full test set.

6\. Compared accuracy and identified Photonics vs CMOS.



\## Results



\- Test images: 10,000

\- Device: Local CPU

\- Simulated noise: 0.001

\- Checkpoint-reported baseline: 97.64%

\- Reproduced original accuracy: 97.65%

\- Photonic-aware accuracy: 97.67%

\- Accuracy change: +0.02 percentage points



\## Photonics



\- 59 Linear layers

\- 4 Conv2d layers

\- QKV projections

\- Attention output projections

\- MLP Linear layers

\- Downsampling projections

\- Final classifier



\## CMOS



\- Normalisation

\- Softmax

\- Activations

\- Residual addition

\- Reshaping

\- Memory and control



\## Conclusion



The photonic-aware LeViT-384 retained the original accuracy. The increase of 0.02 percentage points is normal random-noise variation and does not indicate an accuracy improvement.



This is software-based photonic-aware emulation, not physical photonic hardware. Physical power, delay and efficiency were not measured.

