#include "common-context.cuh"
#include "out-prod.cuh"
#include "retro-quant-loader.cuh"

#include <cstdint>

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2,  const size_t s3) {
    const int64_t i2 = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y*blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3*ne2 + i2;

    ptrs_a[idx] = src0_d + (i3/dps3)*s03 + (i2/dps2)*s02;
    ptrs_b[idx] = src1_d +  i3      *s13 +  i2      *s12;
    ptrs_c[idx] = dst_d  +  i3      *s3  +  i2      *s2;
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    // retro delta: OUT_PROD with a quantized src0 is the weight-gradient of a
    // quantized (frozen base) projection during LoRA training. Upstream CUDA
    // only handles F32 x F32; the CPU/Vulkan forks dequantize src0 and accumulate
    // in F32. Here we dequantize src0 to a contiguous F32 scratch with ggml-cuda's
    // existing per-type kernels (bit-identical to the CPU oracle's dequant) and
    // then reuse the proven cuBLAS path, so every quant type with a to_fp32
    // kernel is covered with F32 accumulation.
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || ggml_is_quantized(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    // retro delta: OUT_PROD is a *gradient* (dW for a LoRA factor, dX through a
    // frozen projection), so it runs in true F32 rather than the TF32 mode
    // common.cuh installs on every handle for inference mul_mat. Two reasons, and
    // the second is why this is not merely a nicety:
    //   - TF32 keeps 10 mantissa bits, i.e. ~1e-3 relative. A gradient that wrong
    //     does not fail a loss test, it slowly degrades training.
    //   - cuBLAS picks TF32 tensor-core kernels per shape, so with TF32 on, the
    //     result depends on `k` -- and `k` is the reduction slice width chosen from
    //     a scratch budget below. That made a pure regrouping of the k-sum move the
    //     result by 1.3e-3 (measured, RTX 4090) and would make the budget, a memory
    //     knob, silently change numerics.
    // Same set/restore idiom as solve_tri.cu, which needs it for the same reason.
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));


    // src0 element strides (in floats). For a quantized src0 we dequantize into a
    // fully contiguous F32 scratch, so the strides are the packed row layout.
    int64_t lda, s02, s03;
    const float * src0_d;
    ggml_cuda_pool_alloc<float> src0_f32(ctx.pool());
    if (ggml_is_quantized(src0->type)) {
        // The dequant kernels consume a contiguous quantized block, matching the
        // packed weight layout (nb00 == type size, rows tightly packed).
        GGML_ASSERT(nb00 == ggml_type_size(src0->type));
        GGML_ASSERT(ggml_is_contiguous(src0));
        const int64_t n_src0 = ggml_nelements(src0);
        src0_f32.alloc(n_src0);
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(to_fp32 != nullptr);
        to_fp32(src0->data, src0_f32.get(), n_src0, stream);
        src0_d = src0_f32.get();
        lda = ne00;
        s02 = ne00*ne01;
        s03 = ne00*ne01*ne02;
    } else {
        src0_d = (const float *) src0->data;
        lda = nb01 / sizeof(float);
        s02 = nb02 / sizeof(float);
        s03 = nb03 / sizeof(float);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t           ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));

    // data strides in dimensions 2/3 (s02/s03 for src0 were resolved above so the
    // dequantized-scratch layout is used when src0 is quantized)
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda, s02,
                                src1_d +  i3     *s13, ldb, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc, s2,
                        batch_count));
        }
    } else if (ne2 > 1 || ne3 > 1) {
        // dps2 > 1 (src0 broadcast along dim 2 with non-uniform stride) or multiple GEMMs
        // along dim 3: compute per-GEMM pointers on the device and use a single batched GEMM.
        GGML_ASSERT(ne3 > 0);
        GGML_ASSERT(ne2 <= (int64_t) std::numeric_limits<int>::max() / ne3);
        const int batch_count = (int) (ne2 * ne3);

        ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<      float *> ptrs_c(ctx.pool(), batch_count);

        const dim3 block_dims(16, 16);
        const dim3 grid_dims((ne2 + block_dims.x - 1)/block_dims.x, (ne3 + block_dims.y - 1)/block_dims.y);
        k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
            src0_d, src1_d, dst_d,
            ptrs_a.get(), ptrs_b.get(), ptrs_c.get(),
            ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
            cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, ptrs_a.get(), lda,
                            ptrs_b.get(), ldb,
                    &beta,  ptrs_c.get(), ldc,
                    batch_count));
    } else {
        // ne2 == 1 && ne3 == 1: single GEMM
        CUBLAS_CHECK(
            cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, src0_d, lda,
                            src1_d, ldb,
                    &beta,  dst_d,  ldc));
    }

    // revert to standard mode from common.cuh
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
}
