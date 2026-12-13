# Task release bench-v4

This release contains 160 tasks with their recorded source-versus-target reference
measurements. Task IDs and revisions are listed in the
[manifest](../src/swe_kernel_bench/entries/manifest.json). The fixed task cohort
includes tasks whose recorded speedup is below 1.0; membership does not change
when a timing crosses that threshold.

## Fixed cohort and the admission threshold

The admission criterion is a geometric-mean gold speedup of at least 1.0×.
This release preserves the paper's fixed 160-task cohort and its recorded
reference measurements: 147 tasks meet that threshold in this snapshot and
13 are below it. Reapplying the threshold would change the published benchmark.
The references match the paper's pinned measurements and reproduce its
1.77× median and 3.19× geometric-mean gold speedup.

| Task ID | Recorded gold speedup |
| --- | ---: |
| NVIDIA_TensorRT-LLM/12642/e1 | 0.447× |
| NVIDIA_TransformerEngine/1641/e3 | 0.569× |
| linkedin_Liger-Kernel/135/e0 | 0.625× |
| flashinfer-ai_flashinfer/585/e0 | 0.745× |
| NVIDIA_TensorRT-LLM/6818/e0 | 0.838× |
| flashinfer-ai_flashinfer/1926/e0 | 0.909× |
| linkedin_Liger-Kernel/618/e0 | 0.925× |
| linkedin_Liger-Kernel/169/e0 | 0.962× |
| linkedin_Liger-Kernel/1171/e0 | 0.973× |
| sgl-project_sglang/26318/e0 | 0.983× |
| vllm-project_vllm/42527/e0 | 0.983× |
| vllm-project_vllm/23414/e0 | 0.987× |
| NVIDIA_TensorRT-LLM/14869/e0 | 0.991× |

These values use the reported source-baseline policy: default `torch.compile`
for PyTorch sources, with the recorded direct fallback, and direct timing for
other sources. Each task's speedup is aggregated geometrically over verified,
timed workloads. The reference JSON retains its recorded measurement precision.
The exceptions are explicit; no workloads or measurements are replaced to
make a task cross the threshold.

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
