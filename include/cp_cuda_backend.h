#ifndef CP_CUDA_BACKEND_H
#define CP_CUDA_BACKEND_H

/* The CUDA code is a library of its own, one per CUDA toolkit major version N:
 * cppminer_cudaN.dll on Windows, libcppminer_cudaN.so elsewhere, next to the executable. A
 * release carries a CUDA 12 build (Pascal and Volta, CUDA 12 drivers) and a CUDA 13 build, and
 * the executable loads the newest one the driver and every GPU can run (cp_cuda_loader.cpp).
 *
 * The two sides talk through two tables. The executable passes CpCudaHostApi: its own variables
 * and functions that the CUDA code uses, so the library shares the executable's state instead of
 * carrying a copy of it. The library returns CpCudaBackendApi: the entry points the executable
 * calls, and what it was built with. Both are built from the same source revision; abi and size
 * turn away a library left over from another one. */

#ifndef __cplusplus
#error "cp_cuda_backend.h is C++ only"
#endif

#include <stddef.h>
#include <stdint.h>

#include "cp_api.h"
#include "cp_cuda_worker.h"
#include "cp_cutlass.h"
#include "cp_fp8_cuda.h"
#include "cp_gpu.h"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_pool.h"
#include "cp_proof.h"
#include "cp_qpow_cuda_worker.h"
#include "cp_util.h"

/* Raise on any change to either table. */
#define CP_CUDA_BACKEND_ABI 8
/* extern "C" const CpCudaBackendApi* cp_cuda_backend_open(const CpCudaHostApi* host): nullptr if
 * host has another abi or size. */
#define CP_CUDA_BACKEND_OPEN "cp_cuda_backend_open"

struct CpCudaHostApi {
    uint32_t abi;  /* CP_CUDA_BACKEND_ABI */
    uint32_t size; /* sizeof(CpCudaHostApi) */

    /* Variables: cp_state.h and cp_noise.h name these in the library (CP_CUDA_BACKEND_DLL). */
    int* cutlass_fused;
    const int* verbose;
    int* m_active;
    int* n_active;
    const uint8_t* seed_label_a;

    /* Functions, each with the type of the function it points to. */
    decltype(&::cp_api_add_device) api_add_device;
    decltype(&::cp_job_should_cancel) job_should_cancel;
    decltype(&::cp_pool_conn_lost) pool_conn_lost;
    decltype(&::cp_now_sec) now_sec;
    decltype(&::cp_random_u64) random_u64;
    decltype(&::cp_log_attempt_timing) log_attempt_timing;
    decltype(&::cp_scale_jackpot_target) scale_jackpot_target;
    decltype(&::cp_jackpot_scale_factor) jackpot_scale_factor;
    decltype(&::cp_pp_num_row_parts) pp_num_row_parts;
    decltype(&::cp_pp_num_col_parts) pp_num_col_parts;
    decltype(&::cp_pp_num_row_periods) pp_num_row_periods;
    decltype(&::cp_pp_num_col_periods) pp_num_col_periods;
    decltype(&::cp_pp_macs_per_hash_tile) pp_macs_per_hash_tile;
    decltype(&::cp_pp_mac_rate_from_tiles) pp_mac_rate_from_tiles;
    decltype(&::cp_pp_fmt_mac_rate) pp_fmt_mac_rate;
    decltype(&::pearl_commitment_seeds) commitment_seeds;
    decltype(&::pearl_derive_noise_seeds) derive_noise_seeds;
    decltype(&::pearl_b_noise_seed_from_bt) b_noise_seed_from_bt;
    decltype(&::pearl_b_noise_seed_from_root) b_noise_seed_from_root;
    decltype(&::pearl_a_noise_seed_from_hash) a_noise_seed_from_hash;
    decltype(&::pearl_keyed_matrix_digest) keyed_matrix_digest;
    decltype(&::pearl_keyed_digest_int8) keyed_digest_int8;
    decltype(&::pearl_get_random_hash) get_random_hash;
    decltype(&::pearl_build_perm_pairs_a) build_perm_pairs_a;
    decltype(&::pearl_fuse_noise_row_a) fuse_noise_row_a;
    decltype(&::cp_proof_witness_blocks) proof_witness_blocks;
};

struct CpCudaBackendApi {
    uint32_t abi;  /* CP_CUDA_BACKEND_ABI */
    uint32_t size; /* sizeof(CpCudaBackendApi) */

    /* CUDART_VERSION of the toolkit, e.g. 12090 for 12.9. */
    int cudart_version;
    /* Architectures with machine code (SASS) and with PTX, comma separated, e.g. "61,70,75,120"
     * and "120"; an arch-specific target keeps its suffix ("90a", "100f"). Both empty when the
     * build did not name its architectures (native, all): the loader then takes it as covering
     * every GPU. */
    const char* sass_archs;
    const char* ptx_archs;

    decltype(&::cp_cuda_worker_init) worker_init;
    decltype(&::cp_cuda_worker_shutdown) worker_shutdown;
    decltype(&::cp_cuda_worker_set_contiguous_tiles) worker_set_contiguous_tiles;
    decltype(&::cp_cuda_worker_set_period_gemm) worker_set_period_gemm;
    decltype(&::cp_cuda_worker_set_period_batch) worker_set_period_batch;
    decltype(&::cp_cuda_worker_set_row_period_batch) worker_set_row_period_batch;
    decltype(&::cp_cuda_worker_set_col_period_batch) worker_set_col_period_batch;
    decltype(&::cp_cuda_worker_set_step_major_ap) worker_set_step_major_ap;
    decltype(&::cp_cuda_worker_set_cutlass_fused) worker_set_cutlass_fused;
    decltype(&::cp_cuda_worker_set_cuda_mma) worker_set_cuda_mma;
    decltype(&::cp_cuda_worker_begin_job) worker_begin_job;
    decltype(&::cp_cuda_worker_handles_matrix_prep) worker_handles_matrix_prep;
    decltype(&::cp_cuda_worker_mine_attempt) worker_mine_attempt;
    decltype(&::cp_cuda_worker_fetch_share_signals) worker_fetch_share_signals;
    decltype(&::cp_cuda_worker_fetch_share_witness) worker_fetch_share_witness;
    decltype(&::cp_gpu_list_devices) gpu_list_devices;
    decltype(&::cp_gpu_run_alignment_tests) gpu_run_alignment_tests;
    decltype(&::cp_gpu_run_scan_profile) gpu_run_scan_profile;
    decltype(&::cp_cutlass_set_tb) cutlass_set_tb;
    decltype(&::cp_qpow_cuda_worker_init) qpow_init;
    decltype(&::cp_qpow_cuda_worker_shutdown) qpow_shutdown;
    decltype(&::cp_qpow_cuda_worker_is_ready) qpow_is_ready;
    decltype(&::cp_qpow_cuda_worker_set_batch_size) qpow_set_batch_size;
    decltype(&::cp_qpow_cuda_worker_batch_size) qpow_batch_size;
    decltype(&::cp_qpow_cuda_worker_search) qpow_search;
    decltype(&::cp_fp8_cuda_scan) fp8_scan; /* null when this build has no SM120a image */
    decltype(&::cp_gpu_proof_rows) gpu_proof_rows;
    const CpFp8CudaOps* fp8_prepared;
    decltype(&::cp_gpu_onchip_8x20_supported) onchip_8x20_supported;
    const CpFp8CudaOps* fp8_integer;
};

typedef const CpCudaBackendApi* (*CpCudaBackendOpenFn)(const CpCudaHostApi* host);

#endif /* CP_CUDA_BACKEND_H */
