#ifndef CP_OPENCL_WORKER_H
#define CP_OPENCL_WORKER_H

#include <stdint.h>

#include "cp_share_witness.h"

#ifdef __cplusplus
extern "C" {
#endif

void cp_opencl_worker_init(int *devices, int ndev);
/* Nonzero once the OpenCL context and kernels are built. */
int cp_opencl_worker_is_ready(void);
void cp_opencl_worker_shutdown(void);
void cp_opencl_worker_set_macro_batch(int batch);
/* Restrict OpenCL enumeration to platform index (default -1 = all). */
void cp_opencl_worker_set_platform(int platform_index);
/* OpenCL hash tile MR (4 or 8) and width (8 or 16) after configure. */
int cp_opencl_hash_tile_mr(void);
int cp_opencl_hash_tile_w(void);
/* --batch-size as given (0 = not set: the device profile decides) and the batch that
   cp_opencl_configure_tile_for_worker resolved from it. */
void cp_opencl_worker_request_macro_batch(int batch);
int cp_opencl_worker_resolved_macro_batch(void);
/* The setters below hold flags. A value left at auto comes from the device's row of the defaults
   table (ocl_device_profile.cpp). */
/* OpenCL register tile size. Pass mr<=0 to restore auto. */
void cp_opencl_worker_set_tile(int mr, int nr);
/* OpenCL macro block MxN (64x64 or 128x128). Pass <=0 to restore auto. */
void cp_opencl_worker_set_macro(int macro_m, int macro_n);
/* OpenCL GEMM issue: 0 = auto (DPI then cpm), 1 = broadcast/cpm, 2 = packed. */
void cp_opencl_worker_set_issue_mode(int mode);
/* Legacy: on → broadcast (1), off → auto (0). */
void cp_opencl_worker_set_issue_broadcast(int on);
/* Dot backend policy: 0=auto, 1=force-khr, 2=off, 3=sudot, 4=sdot4, 5=asm, 6=khr, 7=wmma, 8=dpas. */
void cp_opencl_worker_set_dot_policy(int policy);
/* Scalar MAC nest (Case32OclCpmType): 0 = auto (default), 1 = float, 2 = int, 3 = mad24. */
void cp_opencl_worker_set_cpm_type(int type);
/* Stage A/B in __local: 1 = on, 0 = off, -1 = auto (off). */
void cp_opencl_worker_set_use_lds(int on);
/* Register double-buffered GEMM k-group loop: 1 = on, 0 = off, -1 = auto. */
void cp_opencl_worker_set_double_buffer(int on);
/* Resolve the settings for the device and apply its tile and macro block, before the kernel build. */
void cp_opencl_configure_tile(int device_index, int platform_filter);
/* Same as above using worker platform filter (-1 = all platforms). */
void cp_opencl_configure_tile_for_worker(int device_index);
/* Print OpenCL devices; returns count. */
int cp_opencl_worker_list_devices(void);
int cp_opencl_worker_handles_matrix_prep(void);
void cp_opencl_worker_begin_job(const uint8_t job_key[32], int m, int n,
                                uint32_t cert_version);

int cp_opencl_worker_mine_attempt(
        const uint8_t *ab_seed, int ab_seed_len, const uint8_t job_key[32],
        const uint32_t pool_tgt[8], int m, int n, int cpu_matrices,
        const int8_t *h_A_noisy, const int8_t *h_B_noisy, const uint8_t *a_key,
        int8_t *h_A_sig, int8_t *h_Bt_sig, int *out_t_rows, int *out_t_cols,
        uint64_t *out_tiles_scanned);

int cp_opencl_worker_fetch_share_signals(int8_t *h_A_sig, int8_t *h_Bt_sig);
/* GPU-prep share witness (A sub-roots + covering blocks; B^T all-zero). Allocates *out. */
/* m + 1 in constant-64 mode (the committed A has a dummy row after the m scanned rows), else m. */
int cp_opencl_worker_proof_rows(int m);
int cp_opencl_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout,
                                         CpShareWitness **out);

#ifdef __cplusplus
}
#endif

#endif /* CP_OPENCL_WORKER_H */
