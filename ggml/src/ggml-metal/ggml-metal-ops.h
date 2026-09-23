#pragma once

#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_metal_op * ggml_metal_op_t;

struct ggml_metal_fusion; // forward decl (ggml-metal-device.h)

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        struct ggml_cgraph * gf,
        struct ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph);

void ggml_metal_op_free(ggml_metal_op_t ctx);

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx);

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx);

// retro delta: the device half of the RIR contract for Metal, in the shape
// ggml_rir_evaluate/ggml_rir_preflight_graph consume.
// `device_ctx` is a ggml_metal_library_t; returns a ggml_rir_reject.
int32_t ggml_metal_rir_device_check(void * device_ctx, const struct ggml_tensor * node);

// retro delta: the RIR selection chain for the node at `idx`. Returns the
// number of nodes it encoded (non-zero) when the registry both registers a
// dispatchable variant for this (op, backend) and its contract matches, and 0
// when the native kernel below must run. Every op integrated with RIR opens
// with `if (const int n = ggml_metal_op_rir_try(ctx, idx)) { return n; }`
// — that one line is the whole integration.
int ggml_metal_op_rir_try(ggml_metal_op_t ctx, int idx);

//
// available ops:
//

// tokens per expert
size_t ggml_metal_op_mul_mat_id_extra_tpe(const struct ggml_tensor * op);

// id map [n_tokens, n_expert]
size_t ggml_metal_op_mul_mat_id_extra_ids(const struct ggml_tensor * op);

// return true if we should use the FA vector kernel for this op
bool ggml_metal_op_flash_attn_ext_use_vec(const struct ggml_tensor * op);

size_t ggml_metal_op_flash_attn_ext_extra_pad(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_blk(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_tmp(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_idx(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_rows(const struct ggml_tensor * op);

size_t ggml_metal_op_argmax_extra(const struct ggml_tensor * op);

// return true if the top-k op uses the radix path
bool ggml_metal_op_top_k_use_radix(const struct ggml_tensor * op);

size_t ggml_metal_op_top_k_extra(const struct ggml_tensor * op);

size_t ggml_metal_op_conv_2d_extra_tmp(const struct ggml_tensor * op);

size_t ggml_metal_op_ssm_scan_back_extra_tmp(const struct ggml_tensor * op); // retro delta
size_t ggml_metal_op_gated_delta_net_back_extra_tmp(const struct ggml_tensor * op); // retro delta
size_t ggml_metal_op_cross_entropy_loss_extra_tmp(const struct ggml_tensor * op); // retro delta
size_t ggml_metal_op_fused_sparse_ce_extra_tmp(const struct ggml_tensor * op); // retro delta

int ggml_metal_op_concat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_repeat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_acc               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_unary             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_glu               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cumsum            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_get_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_diag              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_lightning_indexer (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k_mask        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_dsv4_hc           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_soft_max          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_scan          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv_back     (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_conv_rs_gather    (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_ssm_scan_back     (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_rwkv              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net   (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net_back(ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_solve_tri         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cpy               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_1d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_fwht              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_add_id            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_flash_attn_ext    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_flash_attn_back   (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_bin               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_silu_back         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_l2_norm           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_group_norm        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_norm              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rope              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_im2col            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d_dw        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_3d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_1d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_2d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_col2im_1d         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_snake_fused       (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_upscale           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad_reflect_1d    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_roll              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_arange            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argmax            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argsort           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_topk_moe          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_moe_reduce        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tri               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_adamw    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_sgd      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_gefen_stats(ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_opt_step_gefen      (ggml_metal_op_t ctx, int idx); // retro delta
// retro delta: the encoder of a pair that has no native kernel.
// RMS_NORM_BACK and L2_NORM_BACK both route here and
// neither has an entry of its own: the generated variant is the only
// implementation, so there is nothing op-specific left to name.
int ggml_metal_op_rir_only          (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_out_prod          (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_repeat_back       (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_fused_sparse_ce   (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_fused_sparse_ce_back(ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_soft_max_back     (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_cross_entropy_loss     (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_cross_entropy_loss_back(ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_get_rows_back     (ggml_metal_op_t ctx, int idx); // retro delta
int ggml_metal_op_count_equal       (ggml_metal_op_t ctx, int idx);

#ifdef __cplusplus
}
#endif
