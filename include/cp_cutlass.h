#ifndef CP_CUTLASS_H
#define CP_CUTLASS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Warp-level MMA selection for the fused Case-10 kernel (--cuda-mma). */
#define CP_CUTLASS_MMA_AUTO        0  /* tensorop80 on sm_80+, tensorop on sm_75+,
                                         simt otherwise */
#define CP_CUTLASS_MMA_SIMT        1  /* dp4a SIMT (Pascal path) */
#define CP_CUTLASS_MMA_TENSOROP    2  /* Sm75: mma.sync.m8n8k16, 2-stage */
#define CP_CUTLASS_MMA_TENSOROP80  3  /* Sm80+: mma.sync.m16n8k32, multistage
                                         cp.async mainloop */
#define CP_CUTLASS_MMA_TENSOROP_MS 4  /* multistage mainloop + m8n8k16 (sm_75+;
                                         A/B and sm_75 validation) */
#define CP_CUTLASS_MMA_KINDS       5
/* CUDA worker selection, outside the CUTLASS kernel enum. */
#define CP_CUDA_MMA_ONCHIP          5
#define CP_CUDA_MMA_ONCHIP_PORTABLE 6
#define CP_CUDA_MMA_ONCHIP_8X20     7
#define CP_CUDA_MMA_PACKED          8  /* host option: automatic materialized scan */

static inline int cp_cuda_mma_onchip(int mode)
{
    return mode == CP_CUDA_MMA_ONCHIP || mode == CP_CUDA_MMA_ONCHIP_PORTABLE ||
           mode == CP_CUDA_MMA_ONCHIP_8X20;
}

/* Threadblock tile of the tensor-op kinds (CP_CUDA_TB env / --cuda-tb).
 * 256x128 and 128x256 run as two virtual 128x128 CTAs each, so hash tiles,
 * tile-xor words and hit coordinates are those of the 128x128 kernel.
 * Only tensorop and tensorop80 have the larger tiles; simt and tensoropms
 * always use 128x128. A period batch whose row (256x128) or column
 * (128x256) count is odd falls back to 128x128 for that launch. */
#define CP_CUTLASS_TB_128x128 0
#define CP_CUTLASS_TB_256x128 1
#define CP_CUTLASS_TB_128x256 2
#define CP_CUTLASS_TB_COUNT   3

void cp_cutlass_set_mma_mode(int mode);
int cp_cutlass_mma_mode(void);
/* Kernel actually used on this device under the current mode (a kind other
 * than AUTO). */
int cp_cutlass_mma_kind(int dev);
/* Name of the `kind` kernel with threadblock tile `tb` (128x128 if the kind
 * has no such tile). */
const char* cp_cutlass_variant_name(int kind, int tb);

/* Threadblock tile selection. An explicit tile (--cuda-tb via
 * cp_cutlass_set_tb, else the CP_CUDA_TB environment variable: 128x128 |
 * 256x128 | 128x256) applies to every GPU; without one each GPU uses its
 * architecture default (256x128 on sm_75, 128x128 otherwise).
 * cp_cutlass_set_tb(-1) clears the explicit tile. */
void cp_cutlass_set_tb(int tb);
/* Explicit tile, or -1 if none. */
int cp_cutlass_tb_override(void);
/* Architecture default for dev. */
int cp_cutlass_tb_default(int dev);
/* Tile used on dev: the explicit one if set, else the default. */
int cp_cutlass_tb(int dev);
/* Parses "128x128" / "256x128" / "128x256"; -1 if invalid. Inline: the executable parses --cuda-tb
 * before it loads the CUDA backend library. */
static inline int cp_cutlass_tb_parse(const char* s)
{
  if (s == NULL)
    return -1;
  if (!strcmp(s, "128x128"))
    return CP_CUTLASS_TB_128x128;
  if (!strcmp(s, "256x128"))
    return CP_CUTLASS_TB_256x128;
  if (!strcmp(s, "128x256"))
    return CP_CUTLASS_TB_128x256;
  return -1;
}
const char* cp_cutlass_tb_name(int tb);
/* Nonzero if `kind` has a kernel with threadblock tile `tb`. */
int cp_cutlass_kind_has_tb(int kind, int tb);
/* CLI name of a kind/mode ("auto", "simt", "tensorop", "tensorop80", ...). */
const char* cp_cutlass_mma_mode_name(int mode);
/* Nonzero if kernel `kind` can run on dev: the GPU has the instruction
 * (dp4a sm_61, mma.m8n8k16 sm_75, mma.m16n8k32 sm_80) and the binary has a
 * kernel image for it (a cubin or PTX built for at least that arch; the body
 * is compiled out below it). */
int cp_cutlass_kind_supported(int dev, int kind);

/* Returns nonzero if the fused GEMM selected by the MMA mode can run on dev. */
int cp_cutlass_device_ok(int dev);

/* Checks the hash-tile policy of tensor-op kind `kind` with threadblock tile
 * `tb` against CUTLASS's own accumulator iterator (no MMA executed, runs on
 * any sm_61+ device): random fragments are stored through the warp IteratorC
 * and the 256 virtual SIMT hash-tile XORs of every virtual 128x128 CTA are
 * recomputed on the host. Returns 0 if all words match and each tile is
 * emitted exactly once, the number of bad tiles otherwise, -1 on CUDA error.
 * *out_tiles (if non-NULL) receives the number of tiles checked. */
int cp_cutlass_hash_policy_selftest(int dev, int kind, int tb, int* out_tiles);

/* Fused GEMM + in-register milestone XOR for one period batch panel.
 * Panel covers row_batch x col_batch CTAs of 128x128 (Case 10 / MMA lane).
 * When jackpot is non-NULL, BLAKE3/target check runs in the GEMM kernel tail
 * and d_tile_xor may be NULL. */
typedef struct {
    uint32_t bound[8];
    const uint32_t* d_a_key8;
    int* d_found;
    int* d_out_t_rows;
    int* d_out_t_cols;
    int row_period0;
    int col_period0;
} CpCutlassJackpotLaunch;

int cp_cutlass_period_batch(
    int dev,
    const int8_t* d_Ap,
    const int8_t* d_BpT,
    int m,
    int n,
    int row_period0,
    int col_period0,
    int row_batch_count,
    int col_batch_count,
    int step_major,
    uint32_t* d_tile_xor,
    size_t tiles_per_batch,
    const CpCutlassJackpotLaunch* jackpot);

size_t cp_cutlass_tiles_per_batch(int row_batch_count, int col_batch_count);

size_t cp_cutlass_tile_xor_bytes(int row_batch_count, int col_batch_count);

#ifdef __cplusplus
}
#endif

#endif /* CP_CUTLASS_H */
