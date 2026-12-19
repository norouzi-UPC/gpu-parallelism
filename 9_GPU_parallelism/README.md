# GPU Parallelism

NumPy and CuPy experiments for comparing two one-dimensional arrays `a` and `b`
with three metrics: mean absolute difference, maximum absolute difference and
relative Euclidean difference.

## Files

| File | Content |
| --- | --- |
| `cpu_metrics.py` | The three metrics with NumPy (CPU) |
| `gpu_metrics.py` | The same metrics with CuPy (GPU), using named intermediate arrays |
| `gpu_variants.py` | The same metrics written as single expressions, and with `cp.fuse` |
| `run_benchmarks.py` | Correctness checks and timings, writes `results.csv` |

## Requirements

An NVIDIA GPU, Python 3, NumPy and CuPy:

```bash
pip install numpy "cupy-cuda12x[ctk]"
```

## Running the experiments

From this folder:

```bash
python run_benchmarks.py
```

For a quick test, shorten the `SIZES` list at the top of `run_benchmarks.py`.
The script first checks that every CuPy result matches NumPy, then times each
metric for every size in `SIZES`, in float32 and float64. The input arrays are
generated with NumPy using the seed 42, so the results can be reproduced.

Each timing uses one warm-up run, synchronises the GPU before stopping the
timer, and reports the median of `REPEATS` runs in milliseconds.

## Output: `results.csv`

One row per size, precision and metric:

| Column | Meaning |
| --- | --- |
| `cpu_ms` | NumPy time |
| `gpu_compute_ms` | CuPy time with the inputs already on the GPU |
| `gpu_end_to_end_ms` | CuPy time including copying the inputs to the GPU and the result back |
| `speedup_compute`, `speedup_end_to_end` | CPU time divided by the GPU time |
| `gpu_inline_ms`, `gpu_fused_ms` | Single-expression and `cp.fuse` versions (float32 only) |
| `abs_cpu_gpu_error` | Difference between the NumPy and CuPy results |
