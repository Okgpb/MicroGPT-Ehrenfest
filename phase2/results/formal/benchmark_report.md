# Float64 CUDA benchmark

The host has an Intel Core Ultra 7 255HX with 20 logical processors and 31.5 GiB of physical RAM. PyTorch 2.10.0+cu128 recognized an NVIDIA GeForce RTX 5070 Ti Laptop GPU with 11.9 GiB of VRAM. At measurement, CUDA reported 10.8 GiB free and the workspace drive had 44.1 GiB free. The benchmark used Float64 with TF32 disabled. [Raw benchmark and environment](benchmark_results.json)

| N | L | Context | Milliseconds per update | Estimated seconds per 1,000 × 1,000 rollout |
| --- | --- | --- | ---: | ---: |
| 50 | 10 | Variable | 6.7 | 1.10 |
| 50 | 10 | Fixed | 5.7 | 1.19 |
| 50 | 100 | Variable | 5.6 | 1.51 |
| 50 | 100 | Fixed | 11.1 | 1.22 |
| 50 | 1000 | Variable | 11.8 | 2.06 |
| 50 | 1000 | Fixed | 11.8 | 1.16 |
| 100 | 200 | Variable | 5.4 | 1.28 |
| 100 | 200 | Fixed | 11.4 | 1.10 |

Largest sampled PyTorch CUDA allocation was 165.7 MiB for training and 503.2 MiB for batched inference. Across the configurations, the maximum difference from Phase 1 forward logits was 2.22×10⁻¹⁶ for causal attention and 1.11×10⁻¹⁶ for rolling inference. An independent unit test also compared the GPU Float64 causal logits and gradients to Phase 1 on CPU at L=1000. [Validation report](../test_report.md)

The serial projection is roughly 17.4 minutes for the optimizer updates and 2.75 hours for the full rollout matrix. The projection excludes validation, test and common-history probes, archive compression, checkpoint and CSV writes, metric computation, and figure rendering. Inference timing samples several context lengths to account for a growing prefix before the fixed-size rolling phase.

## Whole-start generation after CUDA graph replay

The follow-up benchmark timed full batches of 1,000 trajectories with 1,000 transitions and compared the resulting arrays with eager inference. All seven configurations eligible for graph replay produced identical arrays. C=1000 spends its evaluation horizon growing the context, so it uses eager lookup.

| N | L | Context | Eager seconds | Active sampler seconds |
| --- | --- | --- | ---: | ---: |
| 50 | 10 | Variable | 1.351 | 0.176 |
| 50 | 10 | Fixed | 1.239 | 0.194 |
| 50 | 100 | Variable | 1.338 | 0.597 |
| 50 | 100 | Fixed | 1.250 | 0.196 |
| 50 | 1000 | Variable | 2.956 | 2.956 |
| 50 | 1000 | Fixed | 1.263 | 0.227 |
| 100 | 200 | Variable | 1.231 | 1.122 |
| 100 | 200 | Fixed | 1.233 | 0.213 |

This measurement projects **1.49 hours** of generation for the full rollout matrix, excluding reference simulation, diagnostics, compressed writes, figures, and the artifact audit. The largest allocation sampled in the whole-start benchmark was **592.4 MiB**. This captures memory for the complete trajectory sampler, including device-side trajectory storage. [Whole-start benchmark](rollout_benchmark.json)
