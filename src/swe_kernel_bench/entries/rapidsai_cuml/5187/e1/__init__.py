"""KernelSHAP exact-dataset scatter kernel (cuML `exact_rows_kernel`).

Benchmarks the pre-PR `exact_rows_kernel` from cpp/src/explainer/kernel_shap.cu,
which indexes the background matrix with `(row_idx % nrows_background)`, against
the post-PR version that keeps a separate background row counter and drops the
integer modulo from the inner loop.
"""
