#ifndef CP_CPU_WORKER_H
#define CP_CPU_WORKER_H

#include "cp_worker.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void cp_cpu_worker_init(void);
void cp_cpu_worker_shutdown(void);
int cp_cpu_worker_handles_matrix_prep(void);
void cp_cpu_worker_begin_job(const uint8_t job_key[32], int m, int n,
                             uint32_t cert_version);
void cp_cpu_worker_set_prepack_mode(CpPrepackMode mode);
void cp_cpu_worker_set_inplace_prepack(int on);
int cp_cpu_worker_set_simd_isa(CpSimdIsa isa);

/* Rows of the committed signal A for an m-row attempt: m + 1 with the constant-64 signal (the
 * unscanned entropy row m), m with zero-B (CP_CPU_ZERO_B=1). */
int cp_cpu_worker_proof_rows(int m);
/* Value of every signal B^T byte (never materialized): 64 with the constant-64 signal, 0 with zero-B. */
int cp_cpu_worker_signal_bt_fill(void);

int cp_cpu_worker_mine_attempt(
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

/* Proxy worker (profile pearl-int8-contig16-sparse1-v1): scan hash tiles [first, first+count) of an
 * m x n attempt whose signal is all-zero A except the pearl_fill_random_a_row row for seed8, with
 * zero B^T and the given noise seeds. bound_le is the already scaled jackpot bound. Every hit's unit
 * (row-major 16x16 tile ordinal) is appended to hits (up to max_hits; *n_hits counts all).
 * Returns 0 when the range was scanned, 1 when stop() asked to stop, -3 when m or n is unsupported
 * here, -2 on failure.
 * const64 != 0: profile pearl-int8-contig16-const64-v1 instead. Signal A and B^T are 64 everywhere
 * the GEMM reads (the host's dummy row m is never scanned) and seed8 is ignored (may be NULL).
 * Operands are then 64 + noise in [1, 127], so the GEMM runs in raw u8s8 mode (A as is, no +128
 * offset or compensation; the offset path's A + 128 could saturate vpmaddubsw's pair sums). */
int cp_cpu_worker_scan_remote(int const64, int m, int n, const uint8_t seed8[8],
                              const uint8_t a_noise[32], const uint8_t b_noise[32],
                              const uint32_t bound_le[8], uint32_t first,
                              uint32_t count, uint32_t* hits, int max_hits, int* n_hits,
                              int (*stop)(void*), void* stop_ctx);

#ifdef __cplusplus
}
#endif

#endif /* CP_CPU_WORKER_H */
