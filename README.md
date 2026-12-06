# U-Cast optional acceleration validation

Date: 2026-12-06. Base: PaddlePaddle/PaddleScience develop commit 12c34bd8f45afb09efab19add40f3b5342dfc862 (merged #1273).

## Scope and environment

- NVIDIA A100-SXM4-40GB, driver 525.60.11; Paddle 3.3.1; CUDA 11.8; cuDNN runtime 8.9.6; TF32 override disabled.
- Full released 895M U-Cast model, released Paddle checkpoint, batch 1, 240 x 121 grid, 20 cached real ERA5 windows.
- Training: forward O1 FP16, Muon Newton-Schulz BF16. Inference: O2 FP16. Input tensors are GPU resident and stop_gradient=True.
- Eager baseline uses the unaccelerated code path of this integration. All four optimization switches default to false.
- Muon CINN compiles Newton-Schulz only. Fused EMA/Muon updates and inference padding are custom CUDA, so their gains must not be attributed entirely to CINN.
- Experimental backward/training padding is excluded. No shared Solver or generic PaddleScience optimizer framework changes.
- The benchmark asserts that ppsci resolves to the same checkout as its source. The full source path is recorded in train.json, infer.json and replay.json. An earlier run imported another editable checkout; it was invalidated and archived separately on the server and is excluded from this report.

## Paired training performance

Five warmup steps per round, 40 timed steps per round; order eager, CINN, optimized, optimized, CINN, eager. GPU synchronized per step. Timed region includes forward, loss, backward, GradScaler/optimizer, gradient clearing and EMA; excludes I/O, compilation, logging and scheduler execution. Mean of the two round means is reported. These are compute-path measurements rather than complete data-loader throughput.

| Configuration | Mean ms/step | samples/s | Throughput vs eager |
| --- | ---: | ---: | ---: |
| Eager | 626.368535 | 1.596504204 | baseline |
| Muon CINN | 603.439362 | 1.657167337 | +3.799748% |
| Muon CINN + fused CUDA updates | 570.418681 | 1.753098266 | +9.808559% |

## Paired inference performance and precision

Order eager, optimized, optimized, eager; five warmup and 100 timed steps per round. Eager mean 73.997842 ms, fused padding mean 65.601924 ms; latency reduction 11.346166%. No input/output serialization is timed. The inference optimization here is custom padding CUDA.

All outputs match elementwise on all 20 windows (max absolute difference 0). MC dropout remains active: for seeds 77, 123 and 987, two successive calls per seed match elementwise across paths while successive samples differ from one another. Raw checks are in infer.json.

## 500-step training alignment

Both paths start from identical released weights, fresh optimizer/scaler/EMA and the same RNG seed. The same 20 windows repeat in order; learning rate uses 50-step warmup and a 500-step schedule. Five warmup steps are followed by a full state/RNG reset before the recorded replay. Each path completes 500 successful, finite optimizer updates without overflow skips.

Mean WMAE over steps 401-500 (inclusive):

- Eager: **0.196199569553**
- Muon CINN + CUDA updates: **0.196203342825**
- Absolute mean difference: **3.77327203749e-06**
- Relative mean difference: **0.001923181%**
- Largest individual-step absolute loss difference: 0.000324323773384
- Final EMA FP32 evaluation output relative L2 difference on window 0: 0.00713611478371

The upper plot shows a 20-step moving average; the lower plot contains every per-step loss difference. The shaded region marks steps 401-500. Raw per-step losses are provided in both JSONL files and loss-comparison.csv.

![500-step loss comparison](loss-comparison.png)

This replay checks short-run alignment on repeated windows. It does not establish held-out weather forecasting skill or long-term convergence. CUDA training backward and subsequent training trajectories are not asserted bitwise identical; component arithmetic and inference precision are checked separately.

## One full-model update with fixed gradients

Starting from the same released weights, both paths receive identical synthetic FP32 gradients (seed 314159, normal standard deviation 0.01), use gradient clipping 1 and perform one hybrid optimizer plus EMA update. This diagnostic covers the actual full-model parameter shapes. It isolates update arithmetic from backward and dropout; it does not establish the cause of the 500-step training-trajectory difference.

| Compared tensors | Count | Unequal elements | Maximum absolute difference | Relative L2 difference |
| --- | ---: | ---: | ---: | ---: |
| Model parameters | 518 | 0 | 0 | 0 |
| Optimizer tensor states | 886 | 0 | 0 | 0 |
| EMA shadows | 518 | 0 | 0 | 0 |

The diagnostic source, per-tensor differences and raw execution log are in full-update-check.py, full-update-check.json and full-update-check.log.

## Regression and documentation checks

26 tests pass (unit.log, unit.xml): exact CINN/eager Newton-Schulz arithmetic, fused optimizer/EMA updates and state, resume, overflow skips, vector/scalar/offset-view CUDA paths, explicit inference-kernel execution, inference output/fallback/state keys, and the official PaddleScience Solver training/save/resume entry with a tiny model.

Black, isort, Ruff, clang-format and git diff --check pass (final-style-checks.json). Both language pages render with snippet expansion, and training/inference Hydra overrides parse (docs-validation.json and config logs).

## Reproduction

Use the PR source branch in an environment satisfying PaddleScience requirements and a compatible CUDA development toolkit. From the repository root:

~~~sh
export PYTHONPATH="$PWD"
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export NVIDIA_TF32_OVERRIDE=0
python -m pytest -q test/arch/test_ucast_muon_cinn.py test/arch/test_ucast_cuda_updates.py test/arch/test_ucast_cuda_solver.py test/arch/test_ucast_fused_padding.py
python examples/ucast/benchmark_performance.py --task train --checkpoint /path/to/ucast.pdparams --data-dir /path/to/windows --output ./validation --warmup 5 --steps 40
python examples/ucast/benchmark_performance.py --task infer --checkpoint /path/to/ucast.pdparams --data-dir /path/to/windows --output ./validation --warmup 5 --steps 100
python examples/ucast/benchmark_performance.py --task replay --checkpoint /path/to/ucast.pdparams --data-dir /path/to/windows --output ./validation --warmup 5 --replay-steps 500
~~~

Each window-*.npz contains normalized input, dynamical_condition, static_condition and target without a batch axis, using the example dataset's channel order. latitude.npy contains the latitude grid. Weights: https://aistudio.baidu.com/modelsdetail/56266/space . The private cache/checkpoint paths in logs identify this run and are not bundled.

source-manifest.json records the submitted commit and SHA256 of every changed source file. Full raw final logs, timing arrays, per-step losses, JUnit results and summaries are retained alongside this report. Files are taken from the corrected completed pipeline only.
