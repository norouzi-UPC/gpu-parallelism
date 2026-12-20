"""Benchmark of the NumPy and CuPy metrics. Writes results.csv."""

import csv
import time
from statistics import median

import cupy as cp
import numpy as np

import cpu_metrics
import gpu_metrics
import gpu_variants

SIZES = [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
REPEATS = 7
OUTPUT = "results.csv"

# name, NumPy version, CuPy version, CuPy inline, CuPy fused
METRICS = [
    ("mean_abs", cpu_metrics.mean_abs, gpu_metrics.mean_abs,
     gpu_variants.mean_abs_inline, gpu_variants.mean_abs_fused),
    ("max_abs", cpu_metrics.max_abs, gpu_metrics.max_abs,
     gpu_variants.max_abs_inline, gpu_variants.max_abs_fused),
    ("relative", cpu_metrics.relative, gpu_metrics.relative,
     gpu_variants.relative_inline, gpu_variants.relative_fused),
]

COLUMNS = ["size", "dtype", "metric", "cpu_ms", "gpu_compute_ms", "gpu_end_to_end_ms",
           "speedup_compute", "speedup_end_to_end", "gpu_inline_ms", "gpu_fused_ms",
           "abs_cpu_gpu_error"]


def sync():
    # wait for the GPU, otherwise we only time the kernel launch
    cp.cuda.get_current_stream().synchronize()


def benchmark(function, *args, gpu=False):
    # one warm-up run, then the median of REPEATS runs, in ms
    function(*args)
    if gpu:
        sync()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function(*args)
        if gpu:
            sync()
        times.append((time.perf_counter() - start) * 1000)
    return median(times)


def with_transfers(metric, a, b):
    # host -> device, compute, result back to the host
    a_gpu = cp.asarray(a)
    b_gpu = cp.asarray(b)
    return cp.asnumpy(metric(a_gpu, b_gpu))


def check(result, expected, label):
    assert result.dtype == expected.dtype, label + ": wrong precision"
    assert np.allclose(result, expected), label + ": GPU and CPU results differ"


def check_example():
    # small example we can do by hand: 1.5, 3.0 and sqrt(14/30)
    a = np.array([1, -2, 3, 4], dtype=np.float64)
    b = np.array([2, -4, 3, 1], dtype=np.float64)
    assert np.isclose(cpu_metrics.mean_abs(a, b), 1.5)
    assert np.isclose(cpu_metrics.max_abs(a, b), 3.0)
    assert np.isclose(cpu_metrics.relative(a, b), np.sqrt(14 / 30))


def run_case(a, b):
    a_gpu = cp.asarray(a)
    b_gpu = cp.asarray(b)
    rows = []

    for name, cpu, gpu, inline, fused in METRICS:
        label = f"{name}, N={a.size}, {a.dtype}"
        expected = cpu(a, b)
        result = cp.asnumpy(gpu(a_gpu, b_gpu))
        check(result, expected, label)
        check(with_transfers(gpu, a, b), expected, label + " (with transfers)")

        cpu_ms = benchmark(cpu, a, b)
        gpu_ms = benchmark(gpu, a_gpu, b_gpu, gpu=True)
        end_to_end_ms = benchmark(with_transfers, gpu, a, b, gpu=True)
        row = {
            "size": a.size,
            "dtype": a.dtype.name,
            "metric": name,
            "cpu_ms": cpu_ms,
            "gpu_compute_ms": gpu_ms,
            "gpu_end_to_end_ms": end_to_end_ms,
            "speedup_compute": cpu_ms / gpu_ms,
            "speedup_end_to_end": cpu_ms / end_to_end_ms,
            "abs_cpu_gpu_error": abs(float(expected) - float(result)),
        }

        # inline and fused versions: float32 only
        if a.dtype == np.float32:
            check(cp.asnumpy(inline(a_gpu, b_gpu)), expected, label + " (inline)")
            check(cp.asnumpy(fused(a_gpu, b_gpu)), expected, label + " (fused)")
            row["gpu_inline_ms"] = benchmark(inline, a_gpu, b_gpu, gpu=True)
            row["gpu_fused_ms"] = benchmark(fused, a_gpu, b_gpu, gpu=True)
        rows.append(row)

    return rows


def main():
    print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    check_example()

    rows = []
    for size in SIZES:
        for dtype in (np.float32, np.float64):
            rng = np.random.default_rng(42)
            a = rng.random(size, dtype=dtype)
            b = rng.random(size, dtype=dtype)
            rows += run_case(a, b)
            print(f"done: N={size}, {np.dtype(dtype).name}")

    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
