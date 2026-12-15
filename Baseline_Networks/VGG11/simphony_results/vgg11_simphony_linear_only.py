import sys
from pathlib import Path

import torch

from onnarchsim.simulator import ONNArchSimulator


# --------------------------------------------------
# Import the exact VGG11 architecture from SPARQS
# --------------------------------------------------

VGG11_FOLDER = Path(
    r"C:\Users\odudu\Desktop\Thesis_26_27"
    r"\SPARQS\Baseline_Networks\VGG11"
)

sys.path.insert(0, str(VGG11_FOLDER))

import importlib.util

vgg_file = VGG11_FOLDER / "models" / "vgg.py"

spec = importlib.util.spec_from_file_location(
    "sparqs_vgg_model",
    vgg_file,
)

vgg_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vgg_module)

vgg11_bn = vgg_module.vgg11_bn


# --------------------------------------------------
# Create VGG11
# --------------------------------------------------

model = vgg11_bn(num_classes=10)
# Simulation-only model:
# bias values are unnecessary for workload/energy estimation.
for module in model.modules():
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        module.bias = None

model.eval()

print("=" * 70)
print("VGG11 SIMPHONY: LINEAR-ONLY PHOTONIC ENERGY AND LATENCY")
print("=" * 70)

print("Input shape: 1 x 3 x 32 x 32")
print("Photonic candidate: 3 Linear layers")
print("CMOS candidate: 8 Conv2d layers")
print("Architecture: LT/TeMPO")
print("Precision: 4-bit input, weight and output")
print()


# --------------------------------------------------
# Configuration files
# --------------------------------------------------

onn_conversion_cfg = (
    "configs/onn_mapping/vgg11_linear_only.yml"
)

nn_conversion_cfg = (
    "configs/nn_mapping/simple_cnn.yml"
)

model2arch_map_cfg = (
    "configs/architecture_mapping/simple_cnn.yml"
)


# --------------------------------------------------
# Initialise SimPhony
# --------------------------------------------------

sim = ONNArchSimulator(
    nn_model=model,
    onn_conversion_cfg=onn_conversion_cfg,
    nn_conversion_cfg=nn_conversion_cfg,
    onn_model=None,
    model2arch_map_cfg=model2arch_map_cfg,
    devicelib_root="configs/devices",
    device_cfg_files=["*/*.yml"],
    arch_cfg_file=(
        "configs/design/architectures/LT_hetero.yml"
    ),
    arch_version="v1",
    input_shape=(1, 3, 32, 32),
    log_path="log/vgg11_linear_only_energy.txt",
)


# --------------------------------------------------
# Partition VGG11 operations onto the architecture
# --------------------------------------------------

partition_cycles = sim.simu_partition_cycles(
    sim.layer_workloads,
    sim.layer_sizes,
)

sim.log_report(
    partition_cycles,
    header=(
        "VGG11 Partition Cycles "
        "(Iter_N, Iter_D, Iter_M, N, D, M, "
        "Forward Factor W, Forward Factor Input)"
    ),
)


# --------------------------------------------------
# Calculate insertion loss
# --------------------------------------------------

insertion_loss_breakdown = (
    sim.simu_insertion_loss()
)

sim.log_report(
    insertion_loss_breakdown,
    header="VGG11 Insertion Loss Breakdown",
)


# --------------------------------------------------
# Calculate energy and computation latency
# --------------------------------------------------

(
    energy_cost_breakdown,
    total_energy,
    final_computation_latency,
) = sim.simu_energy(
    partition_cycles,
    insertion_loss_breakdown,
)


chip_energy_breakdown = sim.simu_chip_energy(
    energy_cost_breakdown
)


# --------------------------------------------------
# Save detailed reports
# --------------------------------------------------

sim.log_report(
    energy_cost_breakdown,
    header="VGG11 Energy Cost Breakdown (pJ)",
)

sim.log_report(
    total_energy,
    header="VGG11 Total Energy (pJ)",
)

sim.log_report(
    chip_energy_breakdown,
    header="VGG11 Chip Energy Breakdown (pJ)",
)

sim.log_report(
    final_computation_latency,
    header="VGG11 Final Computation Latency",
)


# --------------------------------------------------
# Print concise final results
# --------------------------------------------------

print()
print("=" * 70)
print("VGG11 LINEAR-ONLY SIMULATION COMPLETE")
print("=" * 70)

print("Total energy result:")
print(total_energy)

print()
print("Final computation latency result:")
print(final_computation_latency)

print()
print(
    "Detailed report saved to: "
    "log/vgg11_linear_only_energy.txt"
)

print()
print(
    "Important: These are SimPhony architecture-level "
    "estimates, not physical measurements."
)

