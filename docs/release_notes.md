# Task release bench-v4

This release contains 160 tasks with their recorded source-versus-target reference
measurements. Task IDs and revisions are listed in the
[manifest](../src/swe_kernel_bench/entries/manifest.json). The fixed task cohort
includes tasks whose recorded speedup is below 1.0; membership does not change
when a timing crosses that threshold.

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
