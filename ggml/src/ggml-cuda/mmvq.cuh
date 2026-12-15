#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// GCN decode MUL_MAT_ID with short expert rows (e.g. Qwen4's q6_K expert down, K = 512): LPR lanes per row and 256/LPR rows
// per block instead of MMVQ's one wave per row, which leaves half its lanes idle once a row is fewer than 4 q6_K blocks
// (GGML_CUDA_GCN_MOE_DOWN=0 off). dst must be zeroed by the caller for skipped slots (id -1).
bool ggml_cuda_gcn_moe_rowlane_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                         const ggml_tensor * dst);
void ggml_cuda_gcn_moe_rowlane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                               const ggml_tensor * ids, ggml_tensor * dst);
