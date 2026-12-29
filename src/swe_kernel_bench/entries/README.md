# swe-kernel-bench — 0.1.2

Original H100 reference release: 2026-12-14
Entries: 160 (11 tagged `challenging`)
Reference measurements: H100 for all 160 tasks; A100 for 118 of 119 compatible tasks.
The table below retains H100 values. See the [A100 experiment](../../../docs/experiments/a100.md)
for its selection criteria.

## Criteria

gold target speedup >= 1.00x on h100, measured against the compile_default source baseline (a non-pytorch source is always measured against its direct timing). A task whose source and target are both pytorch is excluded: it poses no kernel-writing task.

Tag 'challenging' = no solution benchmarked on h100 reproduced the optimization (correct and >= 100% of the gold target's paired speed), best of every solution generated for the entry. Entries with no benchmarked solution are untagged.

## Entries

Each entry is one optimization of its pull request: `<repo>/<pr_number>/e<index>`, named by
its variant key.

| Entry ID | Variant | Source → Target | Architecture | Target Speedup | Tags |
|----------|---------|----------------|--------------|----------------|------|
| NVIDIA_TensorRT-LLM/11662/e0 | scale_matrix_per_tensor_vec | cuda → cuda | sm90+ | 1.49x | — |
| NVIDIA_TensorRT-LLM/12642/e0 | triton_paged_flash_decode | pytorch → triton | sm70+ | 10.83x | — |
| NVIDIA_TensorRT-LLM/12642/e1 | triton_paged_context | pytorch → triton | sm70+ | 0.45x | — |
| NVIDIA_TensorRT-LLM/14775/e1 | dequant_nvfp4_2d_linear | pytorch → triton | sm90+ | 1.10x | challenging |
| NVIDIA_TensorRT-LLM/14869/e0 | promote_mamba_state | pytorch → triton | sm80+ | 0.99x | — |
| NVIDIA_TensorRT-LLM/15714/e0 | mxfp4_dequantize_unswizzled | cpp → cuda | sm70+ | 25.35x | — |
| NVIDIA_TensorRT-LLM/15714/e1 | unpack_int4_packed_tensor_to_int8 | cpp_cpu → cuda | sm70+ | 86.71x | — |
| NVIDIA_TensorRT-LLM/4955/e0 | renorm_moe_routing | pytorch → cuda | sm80+ | 3.61x | — |
| NVIDIA_TensorRT-LLM/6818/e0 | custom_moe_routing_softmax_before_topk | pytorch → cuda | sm80+ | 0.84x | — |
| NVIDIA_TensorRT-LLM/7068/e1 | moe_topk_last_dim_fast_path | cuda → cuda | sm80+ | 2.79x | — |
| NVIDIA_TensorRT-LLM/7126/e0 | per_token_fp4_global_scale | pytorch → cuda | sm80+ | 1.22x | — |
| NVIDIA_TensorRT-LLM/8104/e0 | helix_postprocess | pytorch → cuda | sm80+ | 1.57x | — |
| NVIDIA_TensorRT-LLM/8960/e0 | indexer_k_cache_scatter | pytorch → cuda | sm90+ | 3.89x | — |
| NVIDIA_TensorRT-LLM/9924/e0 | helix_postprocess_native | pytorch → cuda | sm80+ | 1.08x | — |
| NVIDIA_TransformerEngine/1456/e0 | online_softmax_cross_entropy | pytorch → triton | sm80+ | 1.27x | — |
| NVIDIA_TransformerEngine/1641/e2 | fp8_block_scaling_partial_cast | pytorch → cuda | sm90+ | 1.76x | — |
| NVIDIA_TransformerEngine/1641/e3 | fp8_block_scaling_compute_partial_amax | pytorch → cuda | sm80+ | 0.57x | — |
| NVIDIA_TransformerEngine/166/e0 | fa_prepare_fwd | pytorch → cuda | sm80+ | 1.00x | — |
| NVIDIA_TransformerEngine/2019/e0 | multi_tensor_swizzle | cuda → cuda | sm70+ | 3.70x | — |
| NVIDIA_TransformerEngine/2732/e1 | unswizzle_col_scaling | cpp → cuda | sm70+ | 16.77x | — |
| NVIDIA_TransformerEngine/2790/e2 | mhc_fused_sinkhorn | pytorch → triton | sm80+ | 9.30x | — |
| NVIDIA_TransformerEngine/2790/e3 | mhc_fused_scale | pytorch → triton | sm70+ | 1.26x | — |
| NVIDIA_TransformerEngine/2864/e0 | grouped_dbias_dscales | pytorch → triton | sm80+ | 2.08x | — |
| NVIDIA_TransformerEngine/45/e0 | rmsnorm_fwd | pytorch → cuda | sm90+ | 1.47x | — |
| NVIDIA_TransformerEngine/45/e1 | rmsnorm_bwd | pytorch → cuda | sm70+ | 1.03x | — |
| NVIDIA_TransformerEngine/47/e2 | dgeglu_cast_transpose | cuda → cuda | sm90+ | 1.47x | — |
| NVIDIA_TransformerEngine/73/e0 | fp8_transpose_dbias | cuda → cuda | sm90+ | 3.00x | — |
| cupy_cupy/7413/e0 | pba_2d_edt | scipy → cuda | sm70+ | 83.01x | — |
| cupy_cupy/7474/e0 | exprel_ufunc | scipy → cuda | sm70+ | 82.74x | — |
| cupy_cupy/7526/e0 | symiirorder2_bwd_sc | cupy → cuda | sm70+ | 35.54x | — |
| cupy_cupy/8916/e0 | bbox_coords | cuda → cuda | sm70+ | 6.13x | — |
| flashinfer-ai_flashinfer/1025/e0 | pad_ragged_tensor_to_multiple_of | pytorch → triton | sm70+ | 3.14x | — |
| flashinfer-ai_flashinfer/1025/e1 | pack_ragged_tensor | pytorch → triton | sm70+ | 2.95x | — |
| flashinfer-ai_flashinfer/1843/e0 | qk_rmsnorm | cuda → cuda | sm70+ | 1.67x | challenging |
| flashinfer-ai_flashinfer/1926/e0 | general_layernorm | pytorch → cuda | sm80+ | 0.91x | — |
| flashinfer-ai_flashinfer/207/e3 | sampling_from_prob | pytorch → cuda | sm70+ | 1.22x | — |
| flashinfer-ai_flashinfer/2119/e1 | radix_topk_renorm_probs | cuda → cuda | sm70+ | 4.03x | — |
| flashinfer-ai_flashinfer/2243/e0 | rmsnorm_quant | cuda → cuda | sm90+ | 3.43x | — |
| flashinfer-ai_flashinfer/2243/e1 | fused_add_rmsnorm_quant | cuda → cuda | sm90+ | 8.01x | — |
| flashinfer-ai_flashinfer/2301/e1 | selective_state_update_producer_consumer_sm90 | triton → cuda | sm90+ | 1.68x | — |
| flashinfer-ai_flashinfer/2679/e1 | gdn_decode_bf16state_ilp | cuda → cuda | sm90+ | 1.11x | — |
| flashinfer-ai_flashinfer/2752/e0 | air_top_p_renorm | cuda → cuda | sm70+ | 1.25x | — |
| flashinfer-ai_flashinfer/2757/e0 | nvfp4_kv_dequant | pytorch → cuda | sm90+ | 49.99x | — |
| flashinfer-ai_flashinfer/3249/e0 | moe_bgmv_shrink | pytorch → cuda | sm90+ | 91.25x | — |
| flashinfer-ai_flashinfer/3249/e1 | moe_bgmv_expand | pytorch → cuda | sm80+ | 189.03x | — |
| flashinfer-ai_flashinfer/3285/e0 | mhc_post | pytorch → cuda | sm80+ | 4.42x | — |
| flashinfer-ai_flashinfer/3285/e1 | mhc_pre_big_fuse | pytorch → cuda | sm80+ | 3.25x | — |
| flashinfer-ai_flashinfer/585/e0 | rope_pos_ids_cos_sin_cache | pytorch → cuda | sm70+ | 0.75x | — |
| flashinfer-ai_flashinfer/588/e0 | append_paged_kv_cache_kernel | cuda → cuda | sm70+ | 22.08x | — |
| flashinfer-ai_flashinfer/592/e0 | fused_add_rmsnorm_vec_smem | cuda → cuda | sm70+ | 1.08x | — |
| flashinfer-ai_flashinfer/609/e0 | rope_pos_ids_head_parallel | cuda → cuda | sm70+ | 2.79x | — |
| flashinfer-ai_flashinfer/716/e0 | silu_and_mul_triton | cuda → triton | sm90+ | 2.05x | — |
| flashinfer-ai_flashinfer/804/e0 | batch_mla_page_attention_fa2 | cuda → cuda | sm90+ | 5.37x | — |
| flashinfer-ai_flashinfer/844/e0 | decode_mla_cute_sm80 | cuda → cuda | sm80+ | 2.39x | — |
| flashinfer-ai_flashinfer/888/e0 | append_paged_mla_kv_cache | pytorch → cuda | sm70+ | 2.41x | — |
| jax-ml_jax/36442/e0 | orgqr_small_batched | cusolver → cuda | sm70+ | 171.99x | — |
| linkedin_Liger-Kernel/1112/e0 | group_norm_forward_flat_affine_loop | triton → triton | sm70+ | 1.01x | — |
| linkedin_Liger-Kernel/1130/e0 | kldiv_backward_fused_grad_scale_reduction | triton → triton | sm80+ | 3.11x | — |
| linkedin_Liger-Kernel/1171/e0 | relu_squared | pytorch → triton | sm80+ | 0.97x | — |
| linkedin_Liger-Kernel/1208/e0 | dyt_fwd_autotune | triton → triton | sm80+ | 1.06x | — |
| linkedin_Liger-Kernel/135/e0 | liger_embedding | pytorch → triton | sm70+ | 0.63x | — |
| linkedin_Liger-Kernel/169/e0 | liger_layer_norm | pytorch → triton | sm70+ | 0.96x | — |
| linkedin_Liger-Kernel/195/e0 | mm_int8int2 | pytorch → triton | sm75+ | 2.68x | — |
| linkedin_Liger-Kernel/384/e0 | qwen2vl_mrope | pytorch → triton | sm80+ | 1.22x | — |
| linkedin_Liger-Kernel/618/e0 | dyt | pytorch → triton | sm70+ | 0.93x | — |
| linkedin_Liger-Kernel/673/e0 | dyt_fwd_elementwise | triton → triton | sm80+ | 1.29x | — |
| linkedin_Liger-Kernel/673/e1 | dyt_bwd_persistent | triton → triton | sm70+ | 1.60x | — |
| linkedin_Liger-Kernel/731/e0 | block_rms_norm_forward | triton → triton | sm80+ | 2.92x | — |
| pytorch_ao/1455/e1 | reduction_block_size | triton → triton | sm90+ | 24.15x | — |
| pytorch_ao/2064/e0 | fp8_row_major_jagged_rowwise_scales | pytorch → triton | sm90+ | 1.87x | — |
| pytorch_ao/2668/e0 | fp8_row_major_jagged_rowwise_scales | triton → triton | sm90+ | 8.63x | challenging |
| pytorch_ao/2668/e1 | fp8_col_major_jagged_colwise_scales | triton → triton | sm90+ | 3.46x | — |
| pytorch_ao/2827/e0 | fp8_blockwise_act_quant_lhs | triton → triton | sm90+ | 2.48x | — |
| pytorch_ao/2827/e1 | fp8_blockwise_act_quant_rhs | triton → triton | sm90+ | 4.37x | — |
| pytorch_ao/2894/e0 | triton_mx_block_rearrange_per_group_3d | pytorch → triton | sm70+ | 1.64x | — |
| pytorch_ao/4069/e1 | fp8_per_group_colwise_scales_dual | triton → triton | sm90+ | 1.00x | — |
| pytorch_ao/415/e0 | dequantize_tensor_core_tiled_layout | cuda → cuda | sm80+ | 9.27x | — |
| pytorch_ao/415/e1 | unpack_tensor_core_tiled_layout | pytorch → cuda | sm80+ | 2.70x | — |
| rapidsai_cuml/5187/e1 | exact_rows_kernel | cuda → cuda | sm70+ | 1.15x | — |
| sgl-project_sglang/16273/e0 | store_kvcache | pytorch → cuda | sm80+ | 1.15x | challenging |
| sgl-project_sglang/16397/e0 | layer_norm_fwd_1pass_multirow | triton → triton | sm80+ | 1.20x | — |
| sgl-project_sglang/16725/e0 | per_token_quant_fp8_smem | cuda → cuda | sm90+ | 1.31x | — |
| sgl-project_sglang/17305/e0 | triton_one_pass_rms_norm | cuda → triton | sm80+ | 10.03x | — |
| sgl-project_sglang/18844/e0 | fused_rope | cuda → cuda | sm80+ | 1.03x | challenging |
| sgl-project_sglang/19148/e0 | fused_store_indexer_cache | triton → cuda | sm90+ | 4.14x | — |
| sgl-project_sglang/20976/e0 | resolve_future_token_ids | pytorch → cuda | sm70+ | 1.00x | — |
| sgl-project_sglang/21387/e0 | rotary_embedding_multihead_block | triton → triton | sm80+ | 2.65x | — |
| sgl-project_sglang/21766/e0 | act_and_mul | cuda → cuda | sm90+ | 1.01x | — |
| sgl-project_sglang/23938/e0 | group_norm_apply_scalar_affine | triton → triton | sm80+ | 1.05x | — |
| sgl-project_sglang/24728/e0 | hash_topk_triton | pytorch → triton | sm70+ | 1.99x | — |
| sgl-project_sglang/24732/e0 | ltx2_split_rotary_head_blocking | triton → triton | sm80+ | 1.75x | — |
| sgl-project_sglang/24756/e0 | update_token_table_decode | cuda → cuda | sm70+ | 3.12x | challenging |
| sgl-project_sglang/25418/e0 | dequantize_k_cache_paged | pytorch → triton | sm90+ | 2.18x | — |
| sgl-project_sglang/25460/e0 | fp8_quantize | pytorch → triton | sm90+ | 1.01x | challenging |
| sgl-project_sglang/26318/e0 | fused_pack_qkv | pytorch → triton | sm80+ | 0.98x | — |
| sgl-project_sglang/26318/e1 | fused_scatter_to_padded | pytorch → triton | sm80+ | 1.33x | challenging |
| sgl-project_sglang/26733/e1 | grouped_gated_rmsnorm | pytorch → triton | sm80+ | 1.38x | — |
| sgl-project_sglang/26818/e0 | scatter_req_token_ids | pytorch → triton | sm70+ | 17.38x | — |
| sgl-project_sglang/29281/e0 | causal_conv3d_cat_pad_cuda | triton → cuda | sm80+ | 1.81x | — |
| sgl-project_sglang/4104/e0 | awq_dequantize | cuda → cuda | sm75+ | 1.87x | — |
| sgl-project_sglang/4639/e0 | per_token_quant_fp8 | cuda → cuda | sm70+ | 1.08x | — |
| sgl-project_sglang/4639/e1 | per_tensor_quant_fp8 | cuda → cuda | sm90+ | 1.00x | — |
| sgl-project_sglang/6699/e0 | ep_moe_pre_reorder | triton → cuda | sm70+ | 1.18x | — |
| sgl-project_sglang/9477/e0 | moe_sum_reduce | triton → triton | sm80+ | 1.18x | — |
| vllm-project_vllm/11523/e0 | w8a8_block_fp8_matmul | pytorch → triton | sm90+ | 39.00x | — |
| vllm-project_vllm/12185/e0 | fused_moe_kernel_gptq_awq | cuda → triton | sm80+ | 2.98x | — |
| vllm-project_vllm/13321/e0 | moe_wna16_gemm | triton → cuda | sm80+ | 3.54x | — |
| vllm-project_vllm/14431/e0 | kernel_paged_attention_2d_gqa | triton → triton | sm70+ | 1.08x | — |
| vllm-project_vllm/14568/e1 | moe_unpermute | cuda → cuda | sm80+ | 3.91x | — |
| vllm-project_vllm/14930/e1 | rejection_greedy_sample | pytorch → triton | sm70+ | 45.53x | — |
| vllm-project_vllm/14930/e2 | sample_recovered_tokens | pytorch → triton | sm70+ | 14.14x | — |
| vllm-project_vllm/16828/e0 | kernel_unified_attention_2d | triton → triton | sm80+ | 1.10x | — |
| vllm-project_vllm/1804/e0 | bgmv_shrink | pytorch → cuda | sm80+ | 1.97x | — |
| vllm-project_vllm/1804/e1 | bgmv_expand | pytorch → cuda | sm80+ | 93.99x | — |
| vllm-project_vllm/18844/e0 | scaled_fp8_quant_vec16 | cuda → cuda | sm90+ | 1.19x | — |
| vllm-project_vllm/20308/e0 | unified_attention_2d_causal_tile_skip | triton → triton | sm80+ | 1.44x | — |
| vllm-project_vllm/20331/e0 | vectorize_read_with_alignment | cuda → cuda | sm70+ | 1.14x | — |
| vllm-project_vllm/20839/e0 | rms_norm_gated | cuda → triton | sm70+ | 7.46x | — |
| vllm-project_vllm/21083/e0 | per_token_group_quant_8bit | triton → cuda | sm90+ | 1.06x | — |
| vllm-project_vllm/21229/e0 | fused_moe_lora | pytorch → triton | sm80+ | 167.90x | — |
| vllm-project_vllm/22036/e0 | reshape_and_cache_flash | cuda → cuda | sm90+ | 1.17x | — |
| vllm-project_vllm/22375/e0 | triton_qwen2vl_mrope | triton → triton | sm80+ | 1.51x | — |
| vllm-project_vllm/23414/e0 | poly_norm | pytorch → cuda | sm80+ | 0.99x | — |
| vllm-project_vllm/23791/e0 | cp_fused_concat_and_cache_mla | cuda → cuda | sm80+ | 1.71x | — |
| vllm-project_vllm/23791/e1 | cp_gather_cache | pytorch → cuda | sm70+ | 30.19x | — |
| vllm-project_vllm/23972/e0 | unified_encode_int4b | cuda → cuda | sm70+ | 12.92x | — |
| vllm-project_vllm/2566/e0 | awq_dequant_fp16_matmul | cuda → cuda | sm75+ | 3.00x | — |
| vllm-project_vllm/26132/e0 | concat_and_cache_ds_mla | cuda → cuda | sm90+ | 1.27x | — |
| vllm-project_vllm/26207/e0 | layer_norm_fwd_multirow_tile | triton → triton | sm80+ | 1.39x | — |
| vllm-project_vllm/26234/e0 | rms_norm_vectorized_variance | cuda → cuda | sm80+ | 1.33x | — |
| vllm-project_vllm/27532/e0 | cp_gather_and_upconvert_fp8_kv_cache | pytorch → cuda | sm90+ | 10.77x | — |
| vllm-project_vllm/27931/e0 | rms_norm_vectorized | cuda → cuda | sm80+ | 1.31x | — |
| vllm-project_vllm/27931/e1 | rms_norm_static_fp8_quant_vectorized | cuda → cuda | sm90+ | 1.27x | — |
| vllm-project_vllm/29210/e0 | gumbel_sample_two_step_argmax | triton → triton | sm70+ | 4.89x | — |
| vllm-project_vllm/29345/e0 | bmm_batch_invariant_triton | triton → triton | sm80+ | 13.61x | — |
| vllm-project_vllm/29470/e0 | silu_mul_per_token_group_quant_fp8_colmajor | cuda+triton → triton | sm90+ | 2.60x | — |
| vllm-project_vllm/29512/e0 | act_and_mul_vectorized | cuda → cuda | sm80+ | 1.27x | — |
| vllm-project_vllm/29512/e1 | swigluoai_and_mul_vectorized | cuda → cuda | sm80+ | 1.16x | — |
| vllm-project_vllm/29703/e0 | apply_penalties_triton | pytorch+cuda → triton | sm70+ | 4.08x | — |
| vllm-project_vllm/3/e0 | single_query_cached_kv_attention | pytorch → cuda | sm70+ | 18289.18x | — |
| vllm-project_vllm/31246/e0 | topk_sigmoid | pytorch → cuda | sm80+ | 3.32x | — |
| vllm-project_vllm/34854/e0 | gumbel_sample_kernel | triton → triton | sm70+ | 1.26x | — |
| vllm-project_vllm/36596/e0 | fused_recurrent_gated_delta_rule_packed_decode | triton → triton | sm80+ | 1.94x | challenging |
| vllm-project_vllm/39458/e0 | prepare_uniform_decode | pytorch → triton | sm70+ | 1.89x | — |
| vllm-project_vllm/40033/e0 | triton_nvfp4_quant_dequant | pytorch → triton | sm90+ | 2.19x | — |
| vllm-project_vllm/40033/e1 | triton_dequantize_nvfp4 | pytorch → triton | sm90+ | 1.09x | — |
| vllm-project_vllm/42290/e0 | fused_moe_lora_one_shot | triton → triton | sm80+ | 1.65x | — |
| vllm-project_vllm/42290/e1 | fused_moe_lora_small_batch | triton → triton | sm80+ | 1.46x | — |
| vllm-project_vllm/42527/e0 | pack_topk_ids_weights | pytorch → triton | sm80+ | 0.98x | — |
| vllm-project_vllm/4353/e0 | reshape_and_cache_flash | pytorch → cuda | sm80+ | 114.41x | — |
| vllm-project_vllm/43827/e2 | cutedsl_full_cache_store | pytorch → cute_dsl | sm90+ | 117.64x | — |
| vllm-project_vllm/44173/e0 | silu_and_mul_per_block_quant | cuda → cuda | sm80+ | 1.77x | — |
| vllm-project_vllm/44340/e0 | dequant_gather | pytorch → triton | sm80+ | 1.77x | — |
| vllm-project_vllm/46643/e0 | moe_sum_vec_fp32 | cuda → cuda | sm80+ | 1.25x | challenging |
| vllm-project_vllm/5396/e0 | scaled_fp8_quant_vectorized | cuda → cuda | sm90+ | 1.20x | — |
| vllm-project_vllm/6338/e0 | advance_step | pytorch → cuda | sm70+ | 1.37x | — |
| vllm-project_vllm/6612/e1 | awq_marlin_repack | pytorch → cuda | sm80+ | 327.82x | — |
| vllm-project_vllm/7386/e1 | awq_dequantize_triton | pytorch → triton | sm70+ | 1.75x | — |
| vllm-project_vllm/8248/e1 | awq_dequantize_kernel | triton → triton | sm70+ | 1.18x | — |
| vllm-project_vllm/9857/e0 | triton_scaled_mm | pytorch → triton | sm90+ | 3.00x | challenging |
