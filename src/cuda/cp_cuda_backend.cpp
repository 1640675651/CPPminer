/* Entry point of the CUDA backend library (cp_cuda_backend.h), and the executable's functions and
 * variables that the CUDA code uses, reached through the table the executable passes in. */
#include "cp_cuda_backend.h"
#include "cp_state.h"

#include <cuda_runtime_api.h>

#if defined(_WIN32)
#define CP_CUDA_BACKEND_EXPORT __declspec(dllexport)
#else
#define CP_CUDA_BACKEND_EXPORT __attribute__((visibility("default")))
#endif

#ifndef CP_CUDA_SASS_ARCHS
#define CP_CUDA_SASS_ARCHS ""
#endif
#ifndef CP_CUDA_PTX_ARCHS
#define CP_CUDA_PTX_ARCHS ""
#endif

static CpCudaHostApi g_host;

/* cp_state.h and cp_noise.h map the host variables to these pointers. */
extern "C" {
int* cp_cuda_host_cutlass_fused;
const int* cp_cuda_host_verbose;
int* cp_cuda_host_m_active;
int* cp_cuda_host_n_active;
const uint8_t* cp_cuda_host_seed_label_a;
}

#if defined(CP_FP8_SM120)
static const CpFp8CudaOps fp8_ops = {
    &cp_fp8_cuda_create, &cp_fp8_cuda_prepare, &cp_fp8_cuda_scan_prepared, &cp_fp8_cuda_destroy,
    &cp_fp8_cuda_prepare_poshalf, &cp_fp8_cuda_build_commitment
};
#endif

#ifdef CP_FP8_INTEGER
extern const CpFp8CudaOps cp_fp8_integer_ops;
static const CpFp8CudaOps fp8_integer_ops = [] {
    CpFp8CudaOps ops = cp_fp8_integer_ops;
    ops.build_commitment = cp_fp8_cuda_build_commitment;
    return ops;
}();
#endif

static const CpCudaBackendApi g_api = {
    CP_CUDA_BACKEND_ABI,
    sizeof(CpCudaBackendApi),
    CUDART_VERSION,
    CP_CUDA_SASS_ARCHS,
    CP_CUDA_PTX_ARCHS,
    &cp_cuda_worker_init,
    &cp_cuda_worker_shutdown,
    &cp_cuda_worker_set_contiguous_tiles,
    &cp_cuda_worker_set_period_gemm,
    &cp_cuda_worker_set_period_batch,
    &cp_cuda_worker_set_row_period_batch,
    &cp_cuda_worker_set_col_period_batch,
    &cp_cuda_worker_set_step_major_ap,
    &cp_cuda_worker_set_cutlass_fused,
    &cp_cuda_worker_set_cuda_mma,
    &cp_cuda_worker_begin_job,
    &cp_cuda_worker_handles_matrix_prep,
    &cp_cuda_worker_mine_attempt,
    &cp_cuda_worker_fetch_share_signals,
    &cp_cuda_worker_fetch_share_witness,
    &cp_gpu_list_devices,
    &cp_gpu_run_alignment_tests,
    &cp_gpu_run_scan_profile,
    &cp_cutlass_set_tb,
    &cp_qpow_cuda_worker_init,
    &cp_qpow_cuda_worker_shutdown,
    &cp_qpow_cuda_worker_is_ready,
    &cp_qpow_cuda_worker_set_batch_size,
    &cp_qpow_cuda_worker_batch_size,
    &cp_qpow_cuda_worker_search,
#if defined(CP_FP8_SM120)
    &cp_fp8_cuda_scan,
#else
    nullptr,
#endif
    &cp_gpu_proof_rows,
#if defined(CP_FP8_SM120)
    &fp8_ops,
#else
    nullptr,
#endif
    &cp_gpu_onchip_8x20_supported,
#ifdef CP_FP8_INTEGER
    &fp8_integer_ops,
#else
    nullptr,
#endif
};

extern "C" CP_CUDA_BACKEND_EXPORT const CpCudaBackendApi* cp_cuda_backend_open(
    const CpCudaHostApi* host)
{
    if(!host || host->abi != CP_CUDA_BACKEND_ABI || host->size != sizeof(CpCudaHostApi))
        return nullptr;
    g_host = *host;
    cp_cuda_host_cutlass_fused = host->cutlass_fused;
    cp_cuda_host_verbose = host->verbose;
    cp_cuda_host_m_active = host->m_active;
    cp_cuda_host_n_active = host->n_active;
    cp_cuda_host_seed_label_a = host->seed_label_a;
    return &g_api;
}

extern "C" {

void cp_api_add_device(const char* name, const char* pci)
{
    g_host.api_add_device(name, pci);
}

int cp_job_should_cancel(void)
{
    return g_host.job_should_cancel();
}

int cp_pool_conn_lost(void)
{
    return g_host.pool_conn_lost();
}

double cp_now_sec(void)
{
    return g_host.now_sec();
}

int cp_random_u64(uint64_t* out)
{
    return g_host.random_u64(out);
}

void cp_log_attempt_timing(const char* tag, double prep_sec, double scan_sec, uint64_t tiles,
                           double post_sec)
{
    g_host.log_attempt_timing(tag, prep_sec, scan_sec, tiles, post_sec);
}

void cp_scale_jackpot_target(const uint32_t pool_tgt[8], uint32_t bound[8])
{
    g_host.scale_jackpot_target(pool_tgt, bound);
}

uint64_t cp_jackpot_scale_factor(void)
{
    return g_host.jackpot_scale_factor();
}

int cp_pp_num_row_parts(int m, int contiguous)
{
    return g_host.pp_num_row_parts(m, contiguous);
}

int cp_pp_num_col_parts(int n, int contiguous)
{
    return g_host.pp_num_col_parts(n, contiguous);
}

int cp_pp_num_row_periods(int m, int contiguous)
{
    return g_host.pp_num_row_periods(m, contiguous);
}

int cp_pp_num_col_periods(int n, int contiguous)
{
    return g_host.pp_num_col_periods(n, contiguous);
}

double cp_pp_macs_per_hash_tile(void)
{
    return g_host.pp_macs_per_hash_tile();
}

double cp_pp_mac_rate_from_tiles(uint64_t tiles_scanned, double elapsed_sec)
{
    return g_host.pp_mac_rate_from_tiles(tiles_scanned, elapsed_sec);
}

void cp_pp_fmt_mac_rate(double mac_s, char* out, size_t out_sz)
{
    g_host.pp_fmt_mac_rate(mac_s, out, out_sz);
}

void pearl_commitment_seeds(const uint8_t job_key[32], const int8_t* A, const int8_t* Bt, int m,
                            int n, int k, int salted, uint8_t b_noise_seed[32],
                            uint8_t a_noise_seed[32])
{
    g_host.commitment_seeds(job_key, A, Bt, m, n, k, salted, b_noise_seed, a_noise_seed);
}

void pearl_derive_noise_seeds(const uint8_t job_key[32], const uint8_t hash_a[32],
                              const uint8_t hash_b[32], uint32_t m, uint32_t n, int salted,
                              uint8_t b_noise_seed[32], uint8_t a_noise_seed[32])
{
    g_host.derive_noise_seeds(job_key, hash_a, hash_b, m, n, salted, b_noise_seed, a_noise_seed);
}

void pearl_b_noise_seed_from_bt(const uint8_t job_key[32], const int8_t* Bt, int n, int k,
                                int salted, uint8_t b_noise_seed[32])
{
    g_host.b_noise_seed_from_bt(job_key, Bt, n, k, salted, b_noise_seed);
}

void pearl_b_noise_seed_from_root(const uint8_t job_key[32], const uint8_t hash_b[32], int n,
                                  int salted, uint8_t seed[32])
{
    g_host.b_noise_seed_from_root(job_key, hash_b, n, salted, seed);
}

void pearl_a_noise_seed_from_hash(const uint8_t b_noise_seed[32], const uint8_t hash_a[32],
                                  uint32_t m, int salted, uint8_t a_noise_seed[32])
{
    g_host.a_noise_seed_from_hash(b_noise_seed, hash_a, m, salted, a_noise_seed);
}

void pearl_keyed_matrix_digest(const uint8_t* data, size_t len, const uint8_t job_key[32],
                               uint8_t out[32])
{
    g_host.keyed_matrix_digest(data, len, job_key, out);
}

void pearl_keyed_digest_int8(const int8_t* mat, size_t raw_len, const uint8_t job_key[32],
                             uint8_t out[32])
{
    g_host.keyed_digest_int8(mat, raw_len, job_key, out);
}

void pearl_get_random_hash(int index, const uint8_t seed[32], const uint8_t key[32],
                           int prepend_index, uint8_t out[32])
{
    g_host.get_random_hash(index, seed, key, prepend_index, out);
}

void pearl_build_perm_pairs_a(const uint8_t noise_seed[32], int k, int rank, uint32_t* pairs_out)
{
    g_host.build_perm_pairs_a(noise_seed, k, rank, pairs_out);
}

void pearl_fuse_noise_row_a(int row, int k, int rank, const uint8_t a_noise_seed[32],
                            const uint32_t* pairs, const int8_t* signal_row, int8_t* noisy_row)
{
    g_host.fuse_noise_row_a(row, k, rank, a_noise_seed, pairs, signal_row, noisy_row);
}

int cp_proof_witness_blocks(int tile_layout, int is_bt, int anchor, int rows, int k,
                            uint32_t* out_idx, size_t cap)
{
    return g_host.proof_witness_blocks(tile_layout, is_bt, anchor, rows, k, out_idx, cap);
}

} /* extern "C" */
