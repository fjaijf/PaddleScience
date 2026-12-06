# U-Cast source scope consolidation

Source commit: `e30e5f55770475b82932c38b6271d42e95c5742c`. The PR now changes six existing runtime/configuration files and adds only `examples/ucast/ucast_cuda.py` and `examples/ucast/ucast_kernels.cu`. Benchmark scripts, regression test sources and extra documentation edits are excluded from the PR diff.

The two CUDA implementations were combined into one source file. Their implementation bodies are unchanged apart from formatting, and the six existing runtime/configuration file changes are byte-identical to the prior PR revision. The Python helper now lazily compiles and caches a single extension shared by both entry points.

The combined extension was rebuilt on the same A100-SXM4-40GB host. All 26 external regression checks passed with zero skips; Black 22.3.0, isort 5.11.5, Ruff 0.0.272, clang-format 3.8 and git diff --check passed. Tests remain outside the code PR. See the attached logs, XML result and exact source manifest.

The performance and 500-step alignment results in the parent evidence directory were measured at `966ab64e5eed51318e10cf0f50ce32a1b431ab07` before source consolidation. Those measurements were not repeated for this packaging change. The previous final EMA relative L2 difference of 0.713611% remains a limitation of that short training comparison.
