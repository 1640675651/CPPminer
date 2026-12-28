#ifndef CP_PEARL_HEXAGON_WORKER_H
#define CP_PEARL_HEXAGON_WORKER_H

#include <stddef.h>
#include <stdint.h>

#include "cp_share_witness.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pearl on the Hexagon cDSP (HVX): fused GEMM + milestone XOR in pearlx (dsp/), 4x64
 * hash tiles, noise generated on the DSP, constant-64 signals (zero-B with
 * CP_HEXAGON_ZERO_B=1 or an older DSP library), host BLAKE3 jackpot. */
void cp_pearl_hexagon_worker_init(void);
void cp_pearl_hexagon_worker_shutdown(void);
int cp_pearl_hexagon_worker_is_ready(void);
int cp_pearl_hexagon_worker_list_devices(void);
/* Rows of the committed signal A for an m-row scan: m + 1 with constant-64 signals (the random
 * row is not scanned), else m. Known once the worker is initialized. */
int cp_pearl_hexagon_worker_proof_rows(int m);
/* Non-zero with constant-64 signals: signal A is not stored, and a hit is proven from
 * fetch_share_witness (call it before the next attempt; cp_share_witness_free). */
int cp_pearl_hexagon_worker_supports_share_witness(void);
int cp_pearl_hexagon_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout,
                                                CpShareWitness **out);
/* Zero-B: host signal A in memory shared with the DSP (zero-filled), which reads each
 * panel's signal rows in place to generate noisy A. Needs the worker initialized. */
int8_t *cp_pearl_hexagon_worker_alloc_signal_a(size_t bytes);
void cp_pearl_hexagon_worker_free_signal_a(int8_t *p);
/* DSP launch size in 128x128 macro blocks: row_macros x col_macros (<= 0 restores the
 * default, CP_HEXAGON_LAUNCH_MACROS_DEFAULT each). */
void cp_pearl_hexagon_worker_set_launch(int row_macros, int col_macros);
/* --fused-jackpot: the BLAKE3 jackpot on the DSP instead of the host. */
void cp_pearl_hexagon_worker_set_fused_jackpot(int on);
/* Launch rows x cols for an m x n matrix (clipped to the matrix). */
void cp_pearl_hexagon_worker_launch(int m, int n, int *rows, int *cols);
void cp_pearl_hexagon_worker_begin_job(const uint8_t job_key[32], int m, int n,
                                       uint32_t cert_version);

int cp_pearl_hexagon_worker_mine_attempt(
        const uint8_t *ab_seed, int ab_seed_len, const uint8_t job_key[32],
        const uint32_t pool_tgt[8], int m, int n, int cpu_matrices,
        const int8_t *h_A_noisy, const int8_t *h_B_noisy, const uint8_t *a_key,
        int8_t *h_A_sig, int8_t *h_Bt_sig, int *out_t_rows, int *out_t_cols,
        uint64_t *out_tiles_scanned);

#ifdef __cplusplus
}
#endif

#endif /* CP_PEARL_HEXAGON_WORKER_H */
