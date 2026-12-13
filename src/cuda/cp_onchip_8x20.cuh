/* SM120a constant-64 V3 scan, adapted from the onchip_lane experiment.
 * Each lane owns one contiguous logical 8x20 tile; the rank-table builder
 * permutes rows/columns into that lane's physical 64x80 MMA warp layout. */
#pragma once

#include "cp_onchip_scan.cuh"

namespace cp_scan_8x20 {

constexpr int kBM = CP_ONCHIP_8X20_CTA_M, kBN = CP_ONCHIP_8X20_CTA_N, kBK = 32, kNT = 10;
constexpr int kHashH = CP_ONCHIP_8X20_HASH_H, kHashW = CP_ONCHIP_8X20_HASH_W;
constexpr int kBlockH = kBM / kHashH, kBlockW = kBN / kHashW;
constexpr int kPos = 4 * kNT, kLag = 24, kFoldPos = kLag;
constexpr int kThreads = 256, kWords = CP_CUTLASS_JACKPOT_WORDS;
constexpr int kMilestones = K_DIM / R_RANK;
constexpr int kTA = R_RANK * (kBM + 16), kTB = R_RANK * (kBN + 16);
constexpr int kTBOff = kTA, kTrPitch = kThreads, kTrOff = kTA + 2 * kTB;
constexpr int kInfoOff = kTrOff + kWords * kTrPitch * 4;
constexpr int kBarOff = kInfoOff + 4 * 32, kSmem = kBarOff + 5 * 8;
constexpr uint32_t kBias = 0x40404040u;
static_assert(R_RANK == 4 * kBK && kWords == 16 && kMilestones >= 16);
static_assert(kLag <= kPos - (kNT - 1), "fold every accumulator before its next update");
static_assert(kSmem <= 101376 && kTA < 65536 && kTB < 65536);
static_assert(kBlockH == 32 && kBlockW == 8 && kBM == 256 && kBN == 160);

struct Params {
    const int8_t* TA;
    const int8_t* TB;
    const uint2* off;
    unsigned* counter;
    int rb0, cb0, cbs, tiles, m, n, dump_cols;
    const uint32_t* key;
    uint32_t bound[8];
    int *found, *out_rows, *out_cols;
    uint32_t* dump;
};

struct TileInfo {
    int t, rb, cb, row, col;
};
static_assert(sizeof(TileInfo) <= 32);

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity)
{
    asm volatile("{ .reg .pred p;\n"
                 "W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra W;\n}" ::"r"(bar),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar)
{
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}

/* Gather: lane j supplies the address of k-row j (rows 0-15 matrix 0, 16-31 matrix 1). Result =
 * mma.m16n8k32 A fragment {m g, k 4t | m g+8, k 4t | m g, k 16+4t | m g+8, k 16+4t} of the 16 bytes
 * at each address. */
template <int kOff>
__device__ __forceinline__ void ldsm_t2o(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4+%5];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr), "n"(kOff));
}
/* off is a compile-time constant after unrolling: one ldmatrix with an immediate offset. */
__device__ __forceinline__ void ldsm_t2(uint32_t addr, int off, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    switch (off) {
    case 0: ldsm_t2o<0>(addr, r0, r1, r2, r3); break;
    case 16: ldsm_t2o<16>(addr, r0, r1, r2, r3); break;
    case 32: ldsm_t2o<32>(addr, r0, r1, r2, r3); break;
    case 48: ldsm_t2o<48>(addr, r0, r1, r2, r3); break;
    default: ldsm_t2o<64>(addr, r0, r1, r2, r3); break;
    }
}

/* Output tile t -> TileInfo, column blocks fastest (a CTA's consecutive tiles mostly share the
 * row block, so TA rarely changes). */
__device__ void make_info(const Params& p, unsigned t, TileInfo* ti)
{
    if (t >= (unsigned)p.tiles) {
        ti->t = -1;
        return;
    }
    const int r = (int)t / p.cbs;
    ti->t = (int)t;
    ti->rb = p.rb0 + r;
    ti->cb = p.cb0 + ((int)t - r * p.cbs);
    ti->row = ti->rb * kBM;
    ti->col = ti->cb * kBN;
}
__global__ void __launch_bounds__(kThreads, 1) scan_kernel(const __grid_constant__ Params p)
{
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t sbase = cp_scan::smem_u32(smem);
    const uint32_t bar_ta = sbase + kBarOff, full_tb = bar_ta + 8, empty_tb = bar_ta + 24;
    uint32_t* tr = reinterpret_cast<uint32_t*>(smem + kTrOff);
    TileInfo* info = reinterpret_cast<TileInfo*>(smem + kInfoOff);

    /* Tables (one thread): TA of a row block (single buffer), TB of a column block into buffer b. */
    auto load_ta = [&](const TileInfo* ti) {
        mbar_expect_tx(bar_ta, (uint32_t)kTA);
        bulk_g2s(sbase, p.TA + (size_t)ti->rb * kTA, kTA, bar_ta);
    };
    auto load_tb = [&](const TileInfo* ti, uint32_t b) {
        mbar_expect_tx(full_tb + 8 * b, (uint32_t)kTB);
        bulk_g2s(sbase + kTBOff + b * kTB, p.TB + (size_t)ti->cb * kTB, kTB, full_tb + 8 * b);
    };

    if (tid == 0) {
        mbar_init(bar_ta, 1);
        mbar_init(full_tb, 1);
        mbar_init(full_tb + 8, 1);
        mbar_init(empty_tb, kThreads);
        mbar_init(empty_tb + 8, kThreads);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        make_info(p, atomicAdd(p.counter, 1u), &info[0]);
        if (info[0].t >= 0) {
            load_ta(&info[0]);
            load_tb(&info[0], 0);
        }
    }
    __syncthreads();
    if (info[0].t < 0) return;

    const int wm = warp & 3, wn = warp >> 2;
    const uint32_t ta_w = sbase + wm * 64;
    uint32_t tb_cur = sbase + kTBOff + wn * 80, tb_nxt = tb_cur + kTB; /* this tile's / the next tile's TB */
    uint32_t ta_phase = 0;
    int acc[4][kNT][4];
    uint32_t fa[4][4], fb[kNT][2];
    uint32_t xw = 0u;   /* running XOR of the milestone's accumulators */
    uint2 o_cur, o_nxt; /* row offsets of this lane's k position in the current / next k-tile */

    /* MMA order: row mi = p / kNT, rows alternate direction, and so does every k-tile. */
    auto pos_ni = [](int dir, int p) {
        const int r = p / kNT, st = p % kNT;
        return (((r + dir) & 1) == 0) ? st : kNT - 1 - st;
    };
    auto xor_pos = [&](int dir, int p) {
        const int mi = p / kNT, ni = pos_ni(dir, p);
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;"
                     : "+r"(xw)
                     : "r"((uint32_t)acc[mi][ni][0]), "r"((uint32_t)acc[mi][ni][1]));
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;"
                     : "+r"(xw)
                     : "r"((uint32_t)acc[mi][ni][2]), "r"((uint32_t)acc[mi][ni][3]));
    };
    /* Fold milestone ms into transcript word ms % 16 (plain store for ms < 16). */
    auto fold = [&](int ms, uint32_t w) {
        uint32_t* dst = tr + (ms & 15) * kTrPitch + tid;
        *dst = (ms < kWords ? 0u : cp_cutlass_rotl32(*dst, CP_CUTLASS_JACKPOT_LROT)) ^ w;
    };
    /* A fragment mi / B pair j (n8 tiles 2j, 2j+1) of the k-tile whose row offsets are o. */
    auto gather_a = [&](uint2 o, int mi) {
        uint32_t q0, q1, q2, q3;
        ldsm_t2(ta_w + (o.x & 0xffffu), 16 * mi, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3]);
        ldsm_t2(ta_w + (o.x >> 16), 16 * mi, q0, q1, q2, q3);
        fa[mi][0] = fa[mi][0] + kBias - q0;
        fa[mi][1] = fa[mi][1] + kBias - q1;
        fa[mi][2] = fa[mi][2] + kBias - q2;
        fa[mi][3] = fa[mi][3] + kBias - q3;
    };
    auto gather_b = [&](uint2 o, int j, uint32_t tb_w) {
        uint32_t q0, q1, q2, q3;
        ldsm_t2(tb_w + (o.y & 0xffffu), 16 * j, fb[2 * j][0], fb[2 * j + 1][0], fb[2 * j][1], fb[2 * j + 1][1]);
        ldsm_t2(tb_w + (o.y >> 16), 16 * j, q0, q1, q2, q3);
        fb[2 * j][0] = fb[2 * j][0] + kBias - q0;
        fb[2 * j + 1][0] = fb[2 * j + 1][0] + kBias - q1;
        fb[2 * j][1] = fb[2 * j][1] + kBias - q2;
        fb[2 * j + 1][1] = fb[2 * j + 1][1] + kBias - q3;
    };

    /* One k-tile: kPos MMAs from fa / fb while the next k-tile's fragments are gathered, each two
     * MMAs after the last use of its registers (A[mi] early in row mi+1, the B pairs during row 3;
     * A[3] and one B pair spill over into position 1 of the next k-tile). kt_next = index of the
     * next k-tile in the tile (0 after the last), tb_pref = TB of the next k-tile. Flags:
     *   zero : C = 0 (first k-tile of an output tile)
     *   lag  : last k-tile of a milestone: XOR position p - kLag after MMA p
     *   tail : first k-tile of a milestone: XOR the previous k-tile's last kLag positions, one per
     *          MMA, then fold */
    auto ktile = [&](auto zero, auto lag, auto tail, auto dirc, uint32_t kt_next, int ms_fold, uint32_t tb_pref) {
        constexpr int dir = decltype(dirc)::value;
#pragma unroll
        for (int pp = 0; pp < kPos; ++pp) {
            const int mi = pp / kNT, ni = pos_ni(dir, pp);
            if constexpr (decltype(tail)::value) {
                if (pp < kLag) xor_pos(dir ^ 1, kPos - kLag + pp);
            }
            if constexpr (decltype(zero)::value)
                cp_scan::mma16832_first(acc[mi][ni], fa[mi], fb[ni][0], fb[ni][1]);
            else
                cp_scan::mma16832(acc[mi][ni], fa[mi], fb[ni][0], fb[ni][1]);
            if constexpr (decltype(lag)::value) {
                if (pp >= kLag) xor_pos(dir, pp - kLag);
            }
            if constexpr (decltype(tail)::value) {
                if (pp == kFoldPos) {
                    fold(ms_fold, xw);
                    xw = 0u;
                }
            }
            if (pp == 0) o_nxt = p.off[kt_next * kBK + lane];
            if (pp == 1) { /* spill-over gathers of this k-tile */
                gather_b(o_cur, dir == 0 ? kNT / 2 - 1 : 0, tb_cur);
                gather_a(o_cur, 3);
            }
            if (pp == kNT + 1 || pp == 2 * kNT + 1 || pp == 3 * kNT + 1) gather_a(o_nxt, pp / kNT - 1);
            /* row 3: B pair j is free two MMAs after its second n8 tile (forward for dir 1) */
            if (pp >= 3 * kNT + 3 && (pp & 1))
                gather_b(o_nxt, dir == 1 ? (pp - 3 * kNT - 3) / 2 : (4 * kNT + 1 - pp) / 2, tb_pref);
        }
        o_cur = o_nxt;
    };
    using T_ = std::true_type;
    using F_ = std::false_type;
    using D0 = std::integral_constant<int, 0>;
    using D1 = std::integral_constant<int, 1>;

    /* first tile's tables, then k-tile 0's fragments except the spill-over ones */
    mbar_wait(bar_ta, ta_phase);
    ta_phase ^= 1;
    mbar_wait(full_tb, 0);
    o_cur = p.off[lane];
#pragma unroll
    for (int j = 0; j < kNT / 2 - 1; ++j) gather_b(o_cur, j, tb_cur);
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) gather_a(o_cur, mi);

    unsigned t_claim = 0;
    for (int it = 0;; ++it) {
        /* claim the tile after this one (its info is written at milestone milestones / 2) */
        if (tid == 0) t_claim = atomicAdd(p.counter, 1u);

        const uint32_t b = (uint32_t)it & 1u;
        ktile(T_{}, F_{}, F_{}, D0{}, 1u, 0, tb_cur);
        ktile(F_{}, F_{}, F_{}, D1{}, 2u, 0, tb_cur);
        ktile(F_{}, F_{}, F_{}, D0{}, 3u, 0, tb_cur);
        ktile(F_{}, T_{}, F_{}, D1{}, 4u, 0, tb_cur);
#pragma unroll 1
        for (int ms = 1; ms < kMilestones; ++ms) {
            if (ms == kMilestones / 2 && tid == 0) {
                /* next tile's info, then its TB into the other buffer, which tile it-1 released */
                TileInfo* nx = &info[(it + 1) & 3];
                make_info(p, t_claim, nx);
                if (nx->t >= 0) {
                    if (it >= 1) mbar_wait(empty_tb + 8 * (b ^ 1), (((uint32_t)it - 1) >> 1) & 1);
                    load_tb(nx, b ^ 1);
                } else {
                    mbar_arrive(full_tb + 8 * (b ^ 1)); /* no next tile: complete the phase empty */
                }
            }
            const bool last = ms + 1 == kMilestones;
            /* the last k-tile gathers the next tile's k-tile 0 from the other TB buffer */
            if (last) mbar_wait(full_tb + 8 * (b ^ 1), (((uint32_t)it + 1) >> 1) & 1);
            const uint32_t kb = 4u * (uint32_t)ms;
            ktile(F_{}, F_{}, T_{}, D0{}, kb + 1, ms - 1, tb_cur);
            ktile(F_{}, F_{}, F_{}, D1{}, kb + 2, 0, tb_cur);
            ktile(F_{}, F_{}, F_{}, D0{}, kb + 3, 0, tb_cur);
            const uint32_t pref = last && info[(it + 1) & 3].t >= 0 ? tb_nxt : tb_cur;
            ktile(F_{}, T_{}, F_{}, D1{}, last ? 0u : kb + 4, 0, pref);
        }
        mbar_arrive(empty_tb + 8 * b); /* this thread's reads of TB[b] are done */
        /* last word of the tile */
#pragma unroll
        for (int t = kPos - kLag; t < kPos; ++t) xor_pos(1, t);
        fold(kMilestones - 1, xw);
        xw = 0u;

        /* BLAKE3 + bound compare of the owned hash tile */
        const TileInfo* ti = &info[it & 3];
        const unsigned row = (unsigned)ti->row + wm * 64 + kHashH * (lane >> 2);
        const unsigned col = (unsigned)ti->col + wn * 80 + kHashW * (lane & 3);
        if (row <= (unsigned)(p.m - kHashH) && col <= (unsigned)(p.n - kHashW)) {
            uint32_t msg[kWords];
#pragma unroll
            for (int w = 0; w < kWords; ++w) msg[w] = tr[w * kTrPitch + tid];
            if (p.dump) {
                const size_t tile = (size_t)(row / kHashH - p.rb0 * kBlockH) * p.dump_cols +
                                    (col / kHashW - p.cb0 * kBlockW);
#pragma unroll
                for (int w = 0; w < kWords; ++w) p.dump[tile * kWords + w] = msg[w];
            }
            if (p.found && p.key) {
                uint32_t digest[8];
                b3_compress64(p.key, msg, digest);
                if (cp_cutlass_jackpot_target_ok(digest, p.bound) && atomicCAS(p.found, 0, 1) == 0) {
                    *p.out_rows = row;
                    *p.out_cols = col;
                }
            }
        }

        /* Next tile: its TB is already in the other buffer (acquired before the last k-tile, which
         * also made its info visible). A new row block needs TA reloaded behind a barrier, and the
         * A fragments gathered from the old TA gathered again. */
        const TileInfo* nx = &info[(it + 1) & 3];
        if (nx->t < 0) break;
        if (nx->rb != ti->rb) {
            __syncthreads();
            if (tid == 0) load_ta(nx);
            mbar_wait(bar_ta, ta_phase);
            ta_phase ^= 1;
#pragma unroll
            for (int mi = 0; mi < 3; ++mi) gather_a(o_cur, mi);
        }
        const uint32_t tmp = tb_cur;
        tb_cur = tb_nxt;
        tb_nxt = tmp;
    }
}

} // namespace cp_scan_8x20
