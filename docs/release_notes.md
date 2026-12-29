# Planned release 0.1.2 (unreleased)

This unreleased version adds A100 source/gold measurements to the existing timing
histories of 118 of the 119 compatible tasks. All 160 task definitions, task
revisions, and published H100 reference values are preserved.

See [A100 hardware comparison](experiments/a100.md)
for GPU-specific access, the original selection snapshot, and a reproducible
106-task, 95-PR list.

## Reference snapshot retained from 0.1.1

This release contains 160 tasks and their recorded revisions.
It retains only each workload's paper-selected source baseline and its matching
statistics and samples. Gold measurements, correctness, provenance and paper
speedups are unchanged. Task IDs and revisions are listed in the
[manifest](../src/swe_kernel_bench/entries/manifest.json). The fixed task cohort
includes tasks whose recorded speedup is below 1.0; membership does not change
when a timing crosses that threshold.

## Admission and reference measurements

The admission criterion is a geometric-mean gold speedup of at least 1.0×.
Admission establishes membership in the fixed task cohort. Later measurements
update the reference results while preserving that cohort.

The release contains the paper's 160 tasks and recorded reference measurements.
Those references reproduce the paper's 1.77× median and 3.19× geometric-mean
gold speedup. In the paper snapshot, 147 tasks have reference gold speedups of at least 1.0×
and 13 are below it. All 13 had qualifying full H100 runs in the original admission
snapshot from September 25, 2026, under the same source-baseline policy.

| Task ID | Original admission speedup | Paper reference speedup |
| --- | ---: | ---: |
| NVIDIA_TensorRT-LLM/12642/e1 | 1.996× | 0.447× |
| NVIDIA_TransformerEngine/1641/e3 | 1.061× | 0.569× |
| linkedin_Liger-Kernel/135/e0 | 1.038× | 0.625× |
| flashinfer-ai_flashinfer/585/e0 | 3.020× | 0.745× |
| NVIDIA_TensorRT-LLM/6818/e0 | 1.742× | 0.838× |
| flashinfer-ai_flashinfer/1926/e0 | 1.075× | 0.909× |
| linkedin_Liger-Kernel/618/e0 | 1.854× | 0.925× |
| linkedin_Liger-Kernel/169/e0 | 1.507× | 0.962× |
| linkedin_Liger-Kernel/1171/e0 | 1.771× | 0.973× |
| sgl-project_sglang/26318/e0 | 1.673× | 0.983× |
| vllm-project_vllm/42527/e0 | 1.153× | 0.983× |
| vllm-project_vllm/23414/e0 | 1.003× | 0.987× |
| NVIDIA_TensorRT-LLM/14869/e0 | 1.508× | 0.991× |

The original admission and paper reference runs retain their recorded harness
fingerprints; they represent different measurement snapshots. The table labels
them separately. `results/target.json` contains the paper reference, with its
original timing precision, environment, and harness fingerprint.

The source-baseline policy uses default `torch.compile` for PyTorch sources,
with the recorded direct fallback, and direct timing for other sources.
Each task's speedup is aggregated geometrically over verified, timed workloads.
Task IDs, workload definitions and paper reference values are preserved.

## Accepted reference limitations

### vllm-project_vllm/26132/e0

The extracted source and target retain an upstream FP16 quantization defect:
the scaling calculation uses the raw half-storage words before decoding their
floating-point values. Agreement with this source oracle therefore does not
establish intended numerical FP16 quantization. All six FP16 and two BF16 workloads
are retained. The BF16 path does not have this particular raw-word scaling defect.

### sgl-project_sglang/25460/e0

The task is retained in the fixed cohort with the accepted repeated-input
exception. Its recorded measurements should be interpreted with that input
qualification; the release does not replace the task's workload definitions.

## Using reference measurements

The saved records preserve the measured hardware and harness fingerprint. Read
them through `task.get_evaluation()` as shown in the [README](../README.md).
Benchmark execution and solution scoring belong to the separate harness package.
