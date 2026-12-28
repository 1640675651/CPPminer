#ifndef CP_WORKER_H
#define CP_WORKER_H

#include <stdint.h>

#include "cp_share_witness.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CP_BACKEND_NONE   = 0,
    CP_BACKEND_CPU    = 1,
    CP_BACKEND_CUDA   = 2,
    CP_BACKEND_OPENCL = 3,
    CP_BACKEND_ONEDNN = 4,
    CP_BACKEND_WGPU   = 5,
    CP_BACKEND_HEXAGON = 6,
    CP_BACKEND_INTEL_NPU = 7,
    CP_BACKEND_PROXY = 8 /* remote workers over TCP (cp_proxy.h) */
} CpBackendId;

/* Compile-time availability (1 if linked). */
int cp_worker_has_cpu(void);
int cp_worker_has_cuda(void);
int cp_worker_has_opencl(void);
int cp_worker_has_onednn(void);
int cp_worker_has_wgpu(void);
int cp_worker_has_hexagon(void);
int cp_worker_has_intel_npu(void);
int cp_worker_has_proxy(void);

const char* cp_worker_backend_name(void);
CpBackendId cp_worker_backend_id(void);

/* Select backend before init when several are compiled. Returns 0 on ok. */
int cp_worker_select(CpBackendId id);

/* Algo for backends shared by pearl/quantus (wgpu). Call before init/list. */
void cp_worker_set_algo(int algo_id); /* CpAlgoId without including cp_algo.h */
int cp_worker_algo(void);

void cp_worker_init(int* devices, int ndev);
int cp_worker_is_ready(void);
void cp_worker_shutdown(void);

/* Print devices for the selected backend (OpenCL/CUDA). Returns count, or 0. */
int cp_worker_list_devices(void);
/* OpenCL-only: restrict device enumeration to platform index (-1 = all). */
void cp_worker_set_ocl_platform(int platform_index);
/* OneDNN-only: same as --ocl-platform (shared OpenCL enumeration). */
void cp_worker_set_onednn_platform(int platform_index);
/* OpenCL-only: register tile MR x NR (4x4, 4x8, 8x8, or 8x16). mr<=0 restores auto (4x8; 8x16 on AMD). */
void cp_worker_set_ocl_tile(int mr, int nr);
/* OpenCL-only: macro block 64x64 or 128x128. <=0 restores default 128x128. */
void cp_worker_set_ocl_macro(int macro_m, int macro_n);
/* OpenCL-only: GEMM issue. 0 = auto (DPI then cpm), 1 = broadcast/cpm, 2 = packed. */
void cp_worker_set_ocl_issue_mode(int mode);
/* Legacy: on → broadcast, off → auto. */
void cp_worker_set_ocl_issue_broadcast(int on);
/* OpenCL-only: dot backend. 0=auto, 1=force-khr, 2=off, 3=sudot, 4=sdot4, 5=asm, 6=khr. */
void cp_worker_set_ocl_dot_policy(int policy);
/* OpenCL-only: scalar MAC nest. 0 = auto (default), 1 = float, 2 = int, 3 = mad24. */
void cp_worker_set_ocl_cpm_type(int type);
/* OpenCL-only: stage A/B panels in local memory (0 = off default, 1 = on). */
void cp_worker_set_ocl_lds(int on);
/* OpenCL-only: register double-buffered GEMM k-group loop (0 = off default, 1 = on). */
void cp_worker_set_ocl_double_buff(int on);
/* OpenCL and oneDNN backends: cl_khr_throttle_hints level of new OpenCL queues. 0 = no hint
 * (default until set), 1 = high, 2 = med, 3 = low (Intel's runtime then sleeps in waits instead of
 * spinning). main sets low for oneDNN and no hint for the OpenCL backend unless --ocl-throttle. */
void cp_ocl_set_queue_throttle(int level);
/* wgpu-only (pearl): stage A/B panels in workgroup memory (-1 = auto default, 0 = off, 1 = on). */
void cp_worker_set_wgpu_lds(int mode);
/* wgpu-only (pearl): register tile 4x4/4x8/8x8/8x16 (default 8x8), macro 64x64/128x128. */
void cp_worker_set_wgpu_tile(int mr, int nr);
void cp_worker_set_wgpu_macro(int macro_m, int macro_n);
/* hexagon-only: DSP launch in 128x128 macro blocks, rows x columns (<= 0 = default 32). */
void cp_worker_set_hexagon_launch(int row_macros, int col_macros);
/* intel_npu-only: launch in 128x128 macro blocks, rows x columns (<= 0 = default
 * CP_INTEL_NPU_ROW_MACROS_DEFAULT x CP_INTEL_NPU_COL_MACROS_DEFAULT); the launch in rows x columns. */
void cp_worker_set_intel_npu_launch(int row_macros, int col_macros);
void cp_worker_intel_npu_launch_shape(int* rows, int* cols);
/* intel_npu-only: --fused-jackpot, the jackpot on the NPU's SHAVEs instead of the host. */
void cp_worker_set_intel_npu_fused_jackpot(int on);
/* hexagon-only: --fused-jackpot, the jackpot on the DSP instead of the host. */
void cp_worker_set_hexagon_fused_jackpot(int on);
/* OpenCL-only: resolve the device's tile and launch batch before init. batch_request is --batch-size,
 * 0 = not set; returns the batch to use. */
int cp_worker_configure_ocl(int device_index, int batch_request);

void cp_worker_apply_backend_defaults(void);
int cp_worker_uses_contiguous_tiles(void);
void cp_worker_set_period_gemm(int on);
void cp_worker_set_period_batch(int batch); /* also --batch-size for Quantus nonces/launch */
void cp_worker_set_row_period_batch(int batch);
void cp_worker_set_col_period_batch(int batch); /* alias of set_period_batch on OpenCL/Pearl */
void cp_worker_set_step_major_ap(int on);
void cp_worker_set_cutlass_fused(int on);
/* CUDA only, CP_CUTLASS_MMA_*: 0 = auto (tensor cores on sm_75+), 1 = simt
 * dp4a, 2 = tensorop (m8n8k16), 3 = tensorop80 (m16n8k32, sm_80+),
 * 4 = tensoropms (multistage + m8n8k16). */
void cp_worker_set_cuda_mma(int mode);
void cp_worker_set_onednn_fused_jackpot(int on);

typedef enum {
    CP_PREPACK_SEPARATE = 0, /* row-major noisy + persistent a_pre_/b_pre_ */
    CP_PREPACK_REUSE    = 1, /* row-major noisy + prepack swap into scan buf */
    CP_PREPACK_FUSED    = 2, /* noise injection directly into scan/prepack layout */
} CpPrepackMode;

void cp_worker_set_prepack_mode(CpPrepackMode mode);
/* Legacy alias for CP_PREPACK_REUSE. */
void cp_worker_set_inplace_prepack(int on);

/* CPU SIMD ISA preference (ignored on CUDA/OpenCL). */
typedef enum {
    CP_SIMD_AUTO    = 0, /* architecture-specific best ISA → scalar */
    CP_SIMD_AVX2    = 1,
    CP_SIMD_SSE     = 2, /* force SSSE3 path */
    CP_SIMD_SCALAR  = 3,
    CP_SIMD_NEON    = 4,
    CP_SIMD_DOTPROD = 5,
    CP_SIMD_AVXVNNI = 6, /* force AVX-VNNI vpdpbusd path */
    CP_SIMD_HYBRID  = 7, /* quantus: scalar + AVX2 split across SMT siblings; pearl: auto */
    CP_SIMD_AVX512VNNI = 8, /* force AVX512-VNNI (EVEX vpdpbusd) path */
    CP_SIMD_AVX512BW   = 9, /* force base AVX-512 (F+BW, zmm vpmaddubsw) path */
    CP_SIMD_I8MM       = 10, /* force AArch64 I8MM (smmla) path */
    CP_SIMD_AVXVNNIINT8 = 11, /* force AVX-VNNI-INT8 vpdpbssd path (signed A, no u8s8 offset) */
} CpSimdIsa;

/* Returns 0, or -1 when an explicit ISA is unavailable. */
int cp_worker_set_simd_isa(CpSimdIsa isa);

/* Prefer host matrix path when non-zero (CPU backend always uses host matrices). */
int cp_worker_prefers_host_matrices(void);

/* Non-zero when the worker writes signal A into h_Ap_global every attempt (CPU, oneDNN host
 * fallback), so the host slot must be reclaimed before each attempt rather than on a share. */
int cp_worker_writes_host_signal_a(void);

/* Host signal A (h_Ap_global, zero-filled). A backend whose device reads it in place
 * (Hexagon: shared rpcmem) allocates it; every other backend gets calloc/free. Anything
 * that frees an A buffer (mine loop, share queue) must use cp_worker_free_host_signal_a. */
int8_t* cp_worker_alloc_host_signal_a(size_t bytes);
void cp_worker_free_host_signal_a(int8_t* p);

/* Worker generates noisy matrices internally (CPU zero-B). */
int cp_worker_worker_handles_matrix_prep(void);
void cp_worker_begin_job(const uint8_t job_key[32], int m, int n, uint32_t cert_version);
/* The mining loop left the job (new job, fee switch, reconnect, stop). Proxy: cancel remote work. */
void cp_worker_end_job(void);

/* Default tile layout for proof build (matches CP_TILE_LAYOUT_* in cp_proof.h). */
int cp_worker_default_tile_layout(void);
/* CP_TILE_LAYOUT_* for a contiguous mr x w hash tile, or -1 when the proof path has no layout for it
   (supported: 4x8, 4x64, 8x8, 8x16, 16x16; see pearl_active_mining_config in cp_noise.c). */
int cp_contiguous_tile_layout_for_shape(int mr, int w);
/* Layout proofs are built with: default, or CUTLASS when --cutlass-fused. */
int cp_worker_proof_tile_layout(void);

/*
 * One matrix attempt: prepare noisy A/B (host or device), scan for jackpot.
 * Returns 1 on share, 0 on miss, -1 on cancel/error.
 * On share with device-generated matrices, signal download may be deferred via
 * cp_worker_fetch_share_signals when h_A_sig was NULL (buffer loaned to proof).
 */
int cp_worker_mine_attempt(
    const uint8_t* ab_seed, int ab_seed_len,
    const uint8_t job_key[32],
    const uint32_t pool_tgt[8],
    int m, int n,
    int cpu_matrices,
    const int8_t* h_A_noisy, const int8_t* h_B_noisy,
    const uint8_t* a_key,
    int8_t* h_A_sig, int8_t* h_Bt_sig,
    int* out_t_rows, int* out_t_cols,
    uint64_t* out_tiles_scanned);

/* Device → host signal matrices after a share (no-op for CPU / already-host paths). */
int cp_worker_fetch_share_signals(int8_t* h_A_sig, int8_t* h_Bt_sig);

/* Non-zero when shares are proven from device Merkle sub-roots (cp_worker_fetch_share_witness)
 * instead of host signal matrices; the miner then allocates no host A/B buffers. */
int cp_worker_supports_share_witness(void);
/* Rows of the committed (proven) A for a scan of m rows: m + 1 when the backend appends a dummy row
 * that the GEMM never reads (gemmstone constant-64 mode), else m. */
int cp_worker_proof_rows(int m);
/* Rows to allocate for the host signal A when the job shape has m rows. Proxy: at least
 * --proxy-max-m, since each remote worker may mine its own shape. Everyone else: m. */
int cp_worker_host_signal_rows(int m);
/* After a hit: the attempt shape the hit was mined at. Leaves *m / *n unchanged when it is the job
 * shape (every backend but proxy, whose workers each choose a shape). */
void cp_worker_hit_shape(int* m, int* n);
/* After a hit: a signal B^T the backend keeps alive for this hit's proof (proxy const64: all 64),
 * or NULL for the usual B^T. */
const int8_t* cp_worker_hit_bt(void);
/* Every byte of the signal B^T a proof without a B^T buffer covers: 64 for the CPU and Hexagon
 * constant-64 signals, else 0 (zero-B). */
int cp_worker_proof_bt_fill(void);
/* Non-zero when the miner must keep a host signal B^T (h_BpT_global). Zero when B^T is always
 * all-zero and proofs pass bt=NULL to cp_proof_build, or when shares use device witnesses. */
int cp_worker_needs_host_bt(void);
/* After a hit, before the next attempt. Allocates *out (cp_share_witness_free). */
int cp_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout, CpShareWitness** out);

#ifdef __cplusplus
}
#endif

#endif /* CP_WORKER_H */
