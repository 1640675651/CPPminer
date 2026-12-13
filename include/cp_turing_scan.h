/* Turing (sm_75) fused scan kernel: INT8 mma.sync.m8n8k16 GEMM with the 32
 * cumulative milestone folds, keyed BLAKE3 and target check, on noisy operands
 * stored in the packed layout of cp_turing_layout.cuh. Produces the same hash
 * tiles, words and hit coordinates as the CUTLASS fused kernel. */
#ifndef CP_TURING_SCAN_H
#define CP_TURING_SCAN_H

#include <stddef.h>
#include <stdint.h>

#include "cp_cutlass.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if dev runs the packed kernel by default (sm_75, sm_8x, sm_12x), 2 if it can run it
 * on request only (sm_90, sm_10x: CP_CUDA_PACKED=1, not measured yet), 0 otherwise --
 * including when the binary has no kernel image for the arch (e.g. a --cuda-arch 75
 * build on an Ampere card, where the m16n8k32 kernel would JIT to an empty stub). */
int cp_turing_scan_supported(int dev);

/* Description of the packed kernel dev runs, for the startup log. */
const char* cp_turing_scan_name(int dev);

/* One period batch: rows [row_period0, +row_batch) x cols [col_period0,
 * +col_batch) in 128-row/col periods of packed d_Ap (m x K) and d_BpT (n x K).
 * row_period0 and row_batch must be even. Launches on the legacy stream of the
 * current device. d_dump_words (optional) receives the 16 transcript words of
 * every hash tile, indexed like the CUTLASS tile dump: (cta * 256 + vt) * 16
 * with cta = local virtual row period * col_batch + local col period. */
int cp_turing_period_batch(int dev, const int8_t* d_Ap, const int8_t* d_BpT, int m, int n,
                           int row_period0, int col_period0, int row_batch, int col_batch,
                           const CpCutlassJackpotLaunch* jackpot, uint32_t* d_dump_words);

/* Rank-128 operands reconstructed inside the scan, portable sm_80+ or native sm_120a.
 * Every scanned signal byte is 64. The entropy row lies outside the scan.
 * Table bytes are padded per 256 A / 128 B rows for shared-memory gathers. */
enum { CP_ONCHIP_OFF, CP_ONCHIP_PORTABLE, CP_ONCHIP_NATIVE };
/* Highest available mode, with shared-memory launch attributes set also for portable fallback. */
int cp_onchip_supported(int dev, int portable_only);
size_t cp_onchip_table_bytes(int rows, int block_rows);
int cp_onchip_build_table(const int8_t* dense, int8_t* table, int rows, int block_rows, int mode);
/* All buffers are on the current CUDA device. Build order once per B, offsets once per A. */
int cp_onchip_build_b_order(const uint32_t* pairs_b, uint8_t* order);
int cp_onchip_build_offsets(const uint32_t* pairs_a, const uint32_t* pairs_b,
                            const uint8_t* order, uint32_t* offsets);
int cp_onchip_period_batch(int dev, const int8_t* table_a, const int8_t* table_b,
                           const uint32_t* offsets, int mode, int m, int n,
                           int row_period0, int col_period0, int row_batch, int col_batch,
                           const CpCutlassJackpotLaunch* jackpot, uint32_t* d_dump_words);

/* Native sm_120a, one contiguous 8x20 proof tile per lane. Tables include
 * padding for the last physical 256-row A / 160-column B block. */
int cp_onchip_8x20_supported(int dev);
size_t cp_onchip_8x20_table_bytes(int rows, int block_rows);
int cp_onchip_8x20_build_table(const int8_t* dense, int8_t* table, int rows, int block_rows);
int cp_onchip_8x20_build_offsets(const uint32_t* pairs_a, const uint32_t* pairs_b,
                                 const uint8_t* order, uint32_t* offsets);
/* Origin and extent are physical CTA blocks. Each batch uses the legacy stream
 * and resets its device-local counter. An optional compact row-major dump has
 * 16 words per complete logical ticket in this batch, including edge blocks. */
int cp_onchip_8x20_batch(int dev, const int8_t* table_a, const int8_t* table_b,
                         const uint32_t* offsets, int m, int n, int row_block0, int col_block0,
                         int row_blocks, int col_blocks, const CpCutlassJackpotLaunch* jackpot,
                         uint32_t* d_dump_words, int* d_counter);

/* Row-major rows x K -> packed (blk = 256 for A, 128 for B^T), async on stream 0. */
int cp_turing_pack(const int8_t* d_src, int8_t* d_dst, int rows, int blk);

#ifdef __cplusplus
}
#endif

#endif /* CP_TURING_SCAN_H */
