/* Shared scan geometry, MMA fragment and V3 jackpot mapping. */
#pragma once

#include <cuda_runtime.h>
#include "cp_config.h"
#include "cp_cutlass_jackpot.cuh"
#include "cp_onchip_layout.h"
#include "cp_turing_layout.cuh"
#include "hash_tile_policy.h"

namespace cp_scan {

constexpr int kBM = 256, kBN = 128, kBK = CP_TURING_BK, kThreads = 256;
constexpr int kTiles = K_DIM / kBK;     /* 128 k-tiles */
constexpr int kMilestones = K_DIM / R_RANK;
constexpr int kTilesPerMilestone = R_RANK / kBK;
constexpr int kStageA = kBM * kBK;      /* 8 KB */
constexpr int kStageB = kBN * kBK;      /* 4 KB */
constexpr int kWords = CP_CUTLASS_JACKPOT_WORDS;
constexpr int kSmem = 2 * (kStageA + kStageB) + 2 * kWords * kThreads * 4;  /* 56 KB */

static_assert(kTilesPerMilestone == 4, "loop is unrolled for 4 k-tiles per milestone");
static_assert(kMilestones % kWords == 0, "transcript folds whole 16-word cycles");

struct ScanParams {
    const int8_t* A;
    const int8_t* B;
    int row_block0;      /* first 256-row block of the panel */
    int col_block0;      /* first 128-col block of the panel */
    int row_blocks;
    int col_blocks;
    int group;
    uint32_t bound[8];
    const uint32_t* a_key8;
    int* found;
    int* out_t_rows;
    int* out_t_cols;
    uint32_t* dump_words;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return (uint32_t)__cvta_generic_to_shared(p);
}

/* Milestone fold shared by both kernels: reduce-scatter the lane's 16 partial
 * hash-tile XORs (HashTileTensorOp's three steps) so the lane owns the full
 * word of its two hash tiles, then fold them into transcript word idx (rotl
 * 13, as cp_cutlass_jackpot_fold_step). tr = [2 tiles x 16 words][kThreads]
 * in shared memory. */
__device__ __forceinline__ void fold_milestone(uint32_t* tr, int tid, int lane, int idx,
                                               uint32_t (&part)[16])
{
    cp_cutlass::reduce_scatter_step<16, 8>(part, lane);
    cp_cutlass::reduce_scatter_step<8, 4>(part, lane);
    cp_cutlass::reduce_scatter_step<4, 1>(part, lane);
    uint32_t* t0 = tr + idx * kThreads + tid;
    uint32_t* t1 = tr + (kWords + idx) * kThreads + tid;
    *t0 = cp_cutlass_rotl32(*t0, CP_CUTLASS_JACKPOT_LROT) ^ part[0];
    *t1 = cp_cutlass_rotl32(*t1, CP_CUTLASS_JACKPOT_LROT) ^ part[1];
}

/* Tail shared by both kernels: the two hash tiles this lane owns after the
 * reduce-scatter (HashTileTensorOp::virtual_thread) as their virtual 128x128
 * CTA and virtual SIMT thread, so the dump index, the BLAKE3/target check and
 * the hit coordinates are exactly the CUTLASS kernel's (cp_cutlass_jackpot_try
 * -> MmaLaneTile128x128). */
template <bool LaneLocal = false>
__device__ __forceinline__ void emit_hash_tiles(const ScanParams& p, const uint32_t* tr,
                                                int tid, int lane, int wm, int wn, int rb,
                                                int cb)
{
    const int vr = rb * 2 + (wm >> 1), vc = cb; /* global virtual 128x128 CTA */
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        int vt;
        if constexpr (LaneLocal) {
            vt = cp_onchip_virtual_thread(wm, wn, lane, t);
        } else {
            const int b0 = lane & 1, b1 = (lane >> 1) & 1, b2 = (lane >> 2) & 1;
            const int b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
            const int j = (b3 * 4 + b2 * 2 + b0) * 2 + t;
            const int h = j >> 3, aa = (j >> 2) & 1, bb = j & 3;
            const int gm = aa * 2 + b4, gn = bb * 2 + b1;
            const int simt_warp = ((wm * 2 + h) & 3) + 4 * wn;
            const int simt_lane = (gn >> 1) * 8 + gm * 2 + (gn & 1);
            vt = simt_warp * 32 + simt_lane;
        }
        uint32_t msg[kWords];
#pragma unroll
        for (int w = 0; w < kWords; ++w) msg[w] = tr[(t * kWords + w) * kThreads + tid];
        if (p.dump_words) {
            const int cta = (vr - 2 * p.row_block0) * p.col_blocks + (vc - p.col_block0);
            const size_t tile = (size_t)cta * CutlassJackpotTile::kThreadsPerCta + vt;
#pragma unroll
            for (int w = 0; w < kWords; ++w) p.dump_words[tile * kWords + w] = msg[w];
        }
        if (p.found && p.a_key8)
            cp_cutlass_jackpot_try(msg, p.a_key8, p.bound, vr, vc, vt, p.found, p.out_t_rows,
                                   p.out_t_cols);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma16832(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* gptr)
{
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(saddr), "l"(gptr));
}

__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#endif

/* m16n8k32 warp tile 64x64: acc[mi][ni][e] holds row mi*16 + (e>>1)*8 + lane/4, col
 * ni*8 + (lane%4)*2 + (e&1). Partial p = h*8 + a*4 + b of the SIMT tiles this lane
 * touches: rows mi = 2h + dm, cols ni = b + 4dn, elements e = 2a + j. */
__device__ __forceinline__ void local_xor_m16(const int (&acc)[4][8][4], uint32_t (&part)[16])
{
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int h = p >> 3, a = (p >> 2) & 1, b = p & 3;
        uint32_t x = 0;
#pragma unroll
        for (int dm = 0; dm < 2; ++dm)
#pragma unroll
            for (int dn = 0; dn < 2; ++dn)
                x ^= (uint32_t)acc[2 * h + dm][b + 4 * dn][2 * a] ^
                     (uint32_t)acc[2 * h + dm][b + 4 * dn][2 * a + 1];
        part[p] = x;
    }
}

}  // namespace cp_scan
