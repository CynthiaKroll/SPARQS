import gc
import importlib.util
import statistics
import time
from pathlib import Path

import torch


VGG_FILE = Path(
    r"C:\Users\odudu\Desktop\Thesis_26_27"
    r"\SPARQS\Baseline_Networks\VGG11\models\vgg.py"
)

spec = importlib.util.spec_from_file_location(
    "sparqs_vgg_model",
    VGG_FILE,
)
vgg_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vgg_module)

model = vgg_module.vgg11_bn(num_classes=10)
model.eval()

features = torch.nn.Sequential(
    model.features,
    model.avgpool,
    torch.nn.Flatten(1),
)
features.eval()

classifier = model.classifier
classifier.eval()

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

WARMUP = 50
RUNS = 500


def benchmark(module, sample, name):
    times_ms = []

    with torch.inference_mode():
        for _ in range(WARMUP):
            module(sample)

        gc.collect()

        for _ in range(RUNS):
            start = time.perf_counter_ns()
            module(sample)
            end = time.perf_counter_ns()

            times_ms.append((end - start) / 1_000_000)

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    std_ms = statistics.stdev(times_ms)

    print(
        f"{name}: "
        f"mean={mean_ms:.6f} ms, "
        f"median={median_ms:.6f} ms, "
        f"std={std_ms:.6f} ms"
    )

    return mean_ms, median_ms, std_ms


image = torch.randn(1, 3, 32, 32)
classifier_input = torch.randn(1, 512)

print("=" * 70)
print("VGG11 CMOS CPU LATENCY BENCHMARK")
print("=" * 70)

print("CPU: Intel Core i7-11370H")
print("Threads:", torch.get_num_threads())
print("Warm-up runs:", WARMUP)
print("Measured runs:", RUNS)
print()

full_result = benchmark(
    model,
    image,
    "Full CMOS VGG11",
)

features_result = benchmark(
    features,
    image,
    "CMOS features",
)

classifier_result = benchmark(
    classifier,
    classifier_input,
    "CMOS classifier",
)

output = Path("results/vgg11_cmos_latency.txt")

output.write_text(
    "\n".join(
        [
            "VGG11 CMOS CPU latency benchmark",
            "",
            "CPU: Intel Core i7-11370H",
            "Threads: 4",
            f"Warm-up runs: {WARMUP}",
            f"Measured runs: {RUNS}",
            "",
            (
                "Full CMOS VGG11: "
                f"mean={full_result[0]:.6f} ms, "
                f"median={full_result[1]:.6f} ms, "
                f"std={full_result[2]:.6f} ms"
            ),
            (
                "CMOS features: "
                f"mean={features_result[0]:.6f} ms, "
                f"median={features_result[1]:.6f} ms, "
                f"std={features_result[2]:.6f} ms"
            ),
            (
                "CMOS classifier: "
                f"mean={classifier_result[0]:.6f} ms, "
                f"median={classifier_result[1]:.6f} ms, "
                f"std={classifier_result[2]:.6f} ms"
            ),
        ]
    ),
    encoding="utf-8",
)

print()
print("Saved:", output)