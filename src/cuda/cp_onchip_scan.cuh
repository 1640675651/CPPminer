/* Instantiated separately for the portable and optional architecture-specific scans. */
#pragma once

#include <type_traits>

#include "cp_scan_common.cuh"
#include "cp_onchip_gather.cuh"

namespace cp_scan {

static_assert(CP_RANGE_MASK == 63, "on-chip gather expects six-bit unsigned factors");
constexpr int kPitchA = kBM + 16, kPitchB = kBN + 16;
constexpr int kTableA = R_RANK * kPitchA, kTableB = R_RANK * kPitchB;
constexpr int kTableSmem = kTableA + kTableB + 2 * kWords * kThreads * sizeof(uint32_t);

static_assert(kPitchA * (R_RANK - 1) <= 0xffff && kPitchB * (R_RANK - 1) <= 0xffff,
              "factor table offsets must fit in 16 bits");

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma16832_first(int (&c)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

template <bool Native>
__global__ void __launch_bounds__(kThreads, 1) onchip_scan_kernel(
    ScanParams p, const uint2* offsets)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (!p.dump_words && __syncthreads_or(p.found && *p.found)) return;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, wm = (tid >> 5) & 3, wn = tid >> 7;
    const int rb = p.row_block0 + blockIdx.y, cb = p.col_block0 + blockIdx.x;
    const uint32_t base = smem_u32(smem);
    for (int i = tid * 16; i < kTableA; i += kThreads * 16)
        cp_async16(base + i, p.A + (size_t)rb * kTableA + i);
    for (int i = tid * 16; i < kTableB; i += kThreads * 16)
        cp_async16(base + kTableA + i, p.B + (size_t)cb * kTableB + i);
    cp_commit();
    uint32_t* tr = reinterpret_cast<uint32_t*>(smem + kTableA + kTableB);
    cp_wait<0>();
    __syncthreads();

    /* Each of the 32 MMA positions updates four cells. Rows alternate direction
     * and the direction reverses on each K tile, as in the arena NT=8 scan. */
    constexpr int ntiles = 8, positions = 4 * ntiles, lag = 24;
    static_assert(lag <= positions - (ntiles - 1), "fold each C before its next update");
    static_assert(kTilesPerMilestone == 4 && kMilestones > 1, "four k32 tiles per milestone");
    const uint32_t ta = base + 64 * wm, tb = base + kTableA + 64 * wn;
    int acc[4][ntiles][4];
    uint32_t fa[4][4], fb[ntiles / 2][4];
    uint32_t x[2] = {};  /* two independent original V3 hash tiles per lane */
    uint2 current = __ldg(offsets + lane);

    auto column = [](int dir, int pos) {
        const int row = pos / ntiles, col = pos % ntiles;
        return ((row + dir) & 1) ? ntiles - 1 - col : col;
    };
    auto fold_position = [&](int dir, int pos) {
        const int i = pos / ntiles, j = column(dir, pos);
        uint32_t& hash = x[j / 4];
        asm("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(hash)
            : "r"(acc[i][j][0]), "r"(acc[i][j][1]));
        asm("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(hash)
            : "r"(acc[i][j][2]), "r"(acc[i][j][3]));
    };
    auto finish_milestone = [&](int ms) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t* word = tr + ((ms % kWords) + t * kWords) * kThreads + tid;
            const uint32_t carry = ms < kWords ? 0 : cp_cutlass_rotl32(*word, CP_CUTLASS_JACKPOT_LROT);
            *word = carry ^ x[t];
            x[t] = 0;
        }
    };
    auto gather_a = [&](uint2 o, int i) {
        cp_onchip_gather<Native>(ta + (o.x & 0xffff) + 16 * i,
                                 ta + (o.x >> 16) + 16 * i, fa[i]);
    };
    auto gather_b = [&](uint2 o, int pair) {
        cp_onchip_gather<Native>(tb + (o.y & 0xffff) + 16 * pair,
                                 tb + (o.y >> 16) + 16 * pair, fb[pair]);
    };

    /* A and B fragments persist across K tiles. Refill each after its last use:
     * A rows 0/1/2 in the following row, B pairs in row 3. The last A row and B
     * pair wait until the second MMA of the next tile, before its first use. */
    auto ktile = [&](auto first, auto close, auto tail, auto direction, int next_k, int prev_ms) {
        constexpr int dir = decltype(direction)::value;
        uint2 next;
#pragma unroll
        for (int pos = 0; pos < positions; ++pos) {
            const int i = pos / ntiles, j = column(dir, pos);
            if constexpr (decltype(tail)::value) {
                /* Previous milestone's tail, always before this position is overwritten. */
                if (pos < lag) fold_position(dir ^ 1, positions - lag + pos);
            }
            if constexpr (decltype(first)::value)
                mma16832_first(acc[i][j], fa[i], fb[j / 2][j & 1], fb[j / 2][2 + (j & 1)]);
            else
                mma16832(acc[i][j], fa[i], fb[j / 2][j & 1], fb[j / 2][2 + (j & 1)]);
            if constexpr (decltype(close)::value) {
                if (pos >= lag) fold_position(dir, pos - lag);
            }
            if constexpr (decltype(tail)::value) {
                if (pos == lag) finish_milestone(prev_ms);
            }
            if (pos == 0) next = __ldg(offsets + next_k * kBK + lane);
            if (pos == 1) {
                gather_b(current, dir == 0 ? ntiles / 2 - 1 : 0);
                gather_a(current, 3);
            }
            if (pos == ntiles + 1 || pos == 2 * ntiles + 1 || pos == 3 * ntiles + 1)
                gather_a(next, pos / ntiles - 1);
            if (pos >= 3 * ntiles + 3 && (pos & 1)) {
                const int pair = dir ? (pos - 3 * ntiles - 3) / 2 : (4 * ntiles + 1 - pos) / 2;
                gather_b(next, pair);
            }
        }
        current = next;
    };
    using Yes = std::true_type;
    using No = std::false_type;
    using Forward = std::integral_constant<int, 0>;
    using Reverse = std::integral_constant<int, 1>;
#pragma unroll
    for (int j = 0; j < ntiles / 2 - 1; ++j) gather_b(current, j);
#pragma unroll
    for (int i = 0; i < 3; ++i) gather_a(current, i);

    ktile(Yes{}, No{}, No{}, Forward{}, 1, 0);
    ktile(No{}, No{}, No{}, Reverse{}, 2, 0);
    ktile(No{}, No{}, No{}, Forward{}, 3, 0);
    ktile(No{}, Yes{}, No{}, Reverse{}, 4, 0);
#pragma unroll 1
    for (int ms = 1; ms < kMilestones; ++ms) {
        const int kb = ms * kTilesPerMilestone;
        ktile(No{}, No{}, Yes{}, Forward{}, kb + 1, ms - 1);
        ktile(No{}, No{}, No{}, Reverse{}, kb + 2, 0);
        ktile(No{}, No{}, No{}, Forward{}, kb + 3, 0);
        /* Last tile's speculative prefetch is valid; its fragments are never consumed. */
        ktile(No{}, Yes{}, No{}, Reverse{}, ms + 1 == kMilestones ? 0 : kb + 4, 0);
    }
#pragma unroll
    for (int pos = positions - lag; pos < positions; ++pos) fold_position(1, pos);
    finish_milestone(kMilestones - 1);
    emit_hash_tiles<true>(p, tr, tid, lane, wm, wn, rb, cb);
#endif
}

}  // namespace cp_scan
