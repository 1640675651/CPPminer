// Exact B200 FP8 GEMM on INT8 tensor cores, adapted for mining.
// ---- geometry ---------------------------------------------------------------------------
// One warp owns a tile of 16 rows x 32 columns: four m16n8k32 accumulator fragments
// side by side. A lane (g = lane / 4, t = lane % 4) holds, per fragment f, the cells
//   rows g and g + 8, columns 8 f + 2 t and 8 f + 2 t + 1,
// numbered 4 f + 2 (row half) + (column parity): 16 cells per lane.
// One block is two such tiles on top of each other; the operands of its 32 rows and 32
// columns are staged in shared memory a group ahead. Larger blocks would share each
// fetched byte among more warps, but all warps of a block wait for its slowest at every
// group, and the exact path makes them uneven: 4 x 4 tiles measured a quarter slower
// than this on the designed operands, 2 x 4 a fifth. Smaller ones lose too: one-warp
// blocks (each stages its own B tile), tiles read from global memory without staging,
// and a third stage (fewer resident blocks) were all measured slower.
constexpr int kTileRows = 16;
constexpr int kTileCols = 32;
constexpr int kFragments = kTileCols / 8;
constexpr int kBlockRowTiles = 2;
constexpr int kBlockColTiles = 1;
constexpr int kBlockWarps = kBlockRowTiles * kBlockColTiles;
constexpr int kBlockThreads = 32 * kBlockWarps;
constexpr int kWindowBits = 25;

// ---- the fast path's number format ---------------------------------------------------------
// 64-bit integer <-> float conversions and FP64 are an order of magnitude slower than
// 32-bit ones on this class of GPU, so the accumulator of a cell is kept as
//     C = f * 2^gamma,   f a float holding an integer, gamma a bit position,
// with C a multiple of 2^gamma at all times: gamma is also the accumulator "grid" of the
// CPU kernel. (f has at most 24 significant bits but may exceed 2^31, so it is converted
// to an integer only after scaling to a grid where it fits.) A group picks a new scale
// gamma' at which the old accumulator and the product sum are both integers that fit 32
// bits, adds them there, and lets the int32 -> float conversion (round toward zero) do RZ24.
//
// With top = top(C), xs' >= xs and lb <= the lowest bit of any product (bounds from the
// row groups, see b200_core.hpp; lb only holds when no product pairs two low operands):
//     gamma' = min(max(gamma, top - 23), lb)
//     fast path iff  top - 25 <= gamma'  and  xs' - 24 <= gamma'  and  no low pair
// (one bit tighter in xs' than exactness needs, so that the sum stays below 2^31).
// gamma is stored biased by 150: gamma150 = 255 marks an accumulator that is zero.
constexpr int kScaleBias = 150;
constexpr int kScaleZero = 255;
constexpr int kNone = 100;      // bound of a row group without operands
constexpr int kShiftBias = 126; // B's shift bytes: the product sum is formed scaled by 2^24

// ---- packed operands --------------------------------------------------------------------
// Bounds of the two rows (g, g + 8) or columns (2t, 2t + 1) a lane works on, reduced to
// one conservative set so that a lane needs one 16-byte load per side and fragment.
struct PairMeta {
    uint32_t bounds; // A: lo_min | lo_high << 8 | xp_min << 16 | wide4 << 24
                     // B: lo_high + 150 | (lo_min + 150) << 8 | (160 - xp_min) << 16 | wide4 << 24
    uint32_t shift4; // per cell 2 (row half) + (column parity): A {s0, s0, s1, s1}, B {s0, s1, s0, s1} + 126
    uint32_t mask[2]; // the low operands of each row / column, bit per product
};
static_assert(sizeof(PairMeta) == 16);

// A, per (group, row tile). The 16-bit operands V >> shift are split into a signed high
// and an unsigned low byte; each limb is stored per lane in mma A-fragment order:
//   [0] row g, k 4t..4t+3   [1] row g+8, k 4t..4t+3   [2] row g, k 16+4t..   [3] row g+8, k 16+4t..
// A "wide" row group (no exact 16-bit form) stores zero high bytes and its e4m3 codes as
// the low bytes; the kernel rebuilds its operands from them (24-bit pass, warp path).
// B tiles likewise.
struct ATile {
    uint32_t hi[32][4];
    uint32_t lo[32][4];
    PairMeta pair[8]; // [g]
};
static_assert(sizeof(ATile) == 1152);

// B, per (group, column tile): per lane and fragment f the B fragments of column 8 f + g,
//   {hi k 4t..4t+3, hi k 16+4t.., lo k 4t.., lo k 16+4t..}
struct BTile {
    uint32_t frag[32][kFragments][4];
    PairMeta pair[kFragments][4]; // [f][t]
};
static_assert(sizeof(BTile) == 2304);

constexpr int kStageA = kBlockRowTiles * int(sizeof(ATile));
constexpr int kStageBytes = kStageA + kBlockColTiles * int(sizeof(BTile));
constexpr int kStageChunks = kStageBytes / 16;

struct KernelArgs {
    const ATile* a;         // [groups][row tiles]
    const BTile* b;         // [groups][col tiles]
    int m, n, row_tiles, col_tiles, groups, block_row;
    uint64_t first, end;
    Lottery lottery;
    CpFp8CudaHit* hits;
    uint32_t capacity;
    uint32_t* found;

};

// ---- device code ------------------------------------------------------------------------

#if __CUDA_ARCH__ >= 800
#define FP8_IMMA(name, atype, btype)                                                                                  \
    __device__ __forceinline__ void name(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {             \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." #atype "." #btype ".s32 "                               \
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"                                        \
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                                 \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));                                 \
    }
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
// On SM75 a lane owns the same two adjacent columns. Split the A rows
// and K halves into four independent 8x8x16 instructions.
#define FP8_IMMA(name, atype, btype) \
    __device__ __forceinline__ void name(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { \
        for (int half = 0; half < 2; ++half) { \
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32." #atype "." #btype ".s32 " \
                         "{%0,%1}, {%2}, {%3}, {%0,%1};" \
                         : "+r"(c[2*half]), "+r"(c[2*half+1]) : "r"(a[half]), "r"(b0)); \
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32." #atype "." #btype ".s32 " \
                         "{%0,%1}, {%2}, {%3}, {%0,%1};" \
                         : "+r"(c[2*half]), "+r"(c[2*half+1]) : "r"(a[2+half]), "r"(b1)); \
        } \
    }
#else
#define FP8_IMMA(name, atype, btype) \
    __device__ __forceinline__ void name(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { asm("trap;"); }
#endif
FP8_IMMA(imma_ss, s8, s8)
FP8_IMMA(imma_su, s8, u8)
FP8_IMMA(imma_us, u8, s8)
FP8_IMMA(imma_uu, u8, u8)
#undef FP8_IMMA

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* global) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(global));
#else
    *reinterpret_cast<uint4*>(__cvta_shared_to_generic(smem_addr)) = *static_cast<const uint4*>(global);
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

template<bool Maximum>
__device__ __forceinline__ int warp_reduce(int v) {
#if __CUDA_ARCH__ >= 800
    return Maximum ? __reduce_max_sync(0xffffffffu, v) : __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
    for(int d = 16; d; d >>= 1){
        int other = __shfl_xor_sync(0xffffffffu, v, d);
        v = Maximum ? max(v, other) : v + other;
    }
    return v;
#endif
}

// A power of two as a float, from its exponent biased by 127.
__device__ __forceinline__ float pow2_biased(int exponent127) { return __int_as_float(exponent127 << 23); }

constexpr unsigned kFull = 0xFFFFFFFFu;

// An e4m3 code as V = +-sig << (e - 1), units of 2^-9 (e = 1 for subnormals).
__device__ __forceinline__ void decode_e4m3(int code, int& v) {
    const int ef = (code >> 3) & 15, sig = ef ? (code & 7) | 8 : code & 7;
    const int mag = sig << max(ef - 1, 0);
    v = (code & 0x80) ? -mag : mag;
}
// Each byte replaced by its sign (0x00 or 0xFF): the top limb of 16-bit operands whose
// high bytes these are. (PTX prmt's sign-replicate selectors; __byte_perm ignores them.)
__device__ __forceinline__ uint32_t sign_bytes(uint32_t x) {
    uint32_t r;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(r) : "r"(x));
    return r;
}
// Four e4m3 codes (one per byte) as the three byte limbs of V >> shift: a signed top limb
// and two unsigned ones, byte i of each limb word belonging to code i.
__device__ __forceinline__ void widen_codes(uint32_t codes, int shift, uint32_t& l2, uint32_t& l1, uint32_t& l0) {
    l2 = l1 = l0 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v;
        decode_e4m3(int((codes >> (8 * i)) & 0xFF), v);
        const uint32_t w = uint32_t(v >> shift);
        l2 |= ((w >> 16) & 0xFF) << (8 * i);
        l1 |= ((w >> 8) & 0xFF) << (8 * i);
        l0 |= (w & 0xFF) << (8 * i);
    }
}
// The position of the highest set bit (bfind; -1 for zero).
__device__ __forceinline__ int top_bit(unsigned x) {
    int r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
// e + 2 of an operand V = +-sig << (e - 1), e the exponent with subnormals at 1: the top
// bit of |V|, at least 3. The sum over a product's two operands is its xs.
__device__ __forceinline__ int exp2_of(int v) { return top_bit(unsigned(abs(v)) | 8u); }

// The low 32 bits of v >> n, arithmetic; PTX clamps n to 64 (special cells may pass any
// n, their result is discarded), so no mask is needed.
__device__ __forceinline__ int shr64_lo(long long v, int n) {
    long long r;
    asm("shr.s64 %0, %1, %2;" : "=l"(r) : "l"(v), "r"(n));
    return int(r);
}

// The warp path: one cell's group redone at full precision by its whole warp, lane u
// taking product u. The cell's state lives in lane `owner`; only that lane keeps the
// result. Products and the accumulator are truncated at 2^tau and summed in units of
// 2^tau (each term is then below 2^27), the sum is rounded by the int64 -> float
// conversion (RZ24), and the result is stored at scale tau. kWide: the owner's row or
// column may be wide (operands rebuilt from codes); a separate instance, so that the
// usual owners never pay for the decode.
template <bool kWide>
__device__ __forceinline__ void warp_path(const ATile* at, const BTile* bt, int fr, int row_half, int parity,
                                          int owner, int lane, int a_lane, int b_lane, float& f_cell, int& g_cell) {
    const PairMeta& oa = at->pair[owner >> 2];
    const PairMeta& ob = bt->pair[fr][owner & 3];
    // Operand u = lane of the owner's row and column (units of 2^-9), from the staged limbs:
    // a_lane, b_lane are the lane's part of the address. A row or column too wide for 16
    // bits has its e4m3 codes in the low-byte plane.
    const unsigned char* a_at = (const unsigned char*)at + 64 * (owner >> 2) + 4 * row_half + a_lane;
    const unsigned char* b_at = (const unsigned char*)bt + 512 * (owner & 3) + 256 * parity + 16 * fr + b_lane;
    int va = (int((signed char)a_at[0]) * 256 + int(a_at[sizeof(at->hi)])) << ((oa.shift4 >> (16 * row_half)) & 0xFF);
    int vb = (int((signed char)b_at[0]) * 256 + int(b_at[8])) << (((ob.shift4 >> (8 * parity)) & 0xFF) - kShiftBias);
    if (kWide) {
        if (((oa.bounds >> (24 + 2 * row_half)) & 1) != 0) decode_e4m3(a_at[sizeof(at->hi)], va);
        if (((ob.bounds >> (24 + parity)) & 1) != 0) decode_e4m3(b_at[8], vb);
    }
    // xs of product u (0 for a zero product), then of the largest product. A group without
    // products leaves C as it is.
    const int xs_u = min(abs(va), abs(vb)) != 0 ? exp2_of(va) + exp2_of(vb) : 0;
    const int xs = warp_reduce<true>(xs_u);
    if (xs == 0) return;
    const float fo = __shfl_sync(kFull, f_cell, owner);
    const int gamma = __shfl_sync(kFull, g_cell, owner) - kScaleBias;
    // top(C). A zero accumulator (f 0, gamma 105) gives -22, below any xs: it does not anchor.
    const int c_top = int((__float_as_uint(fo) >> 23) & 0xFF) - 127 + gamma;
    const int tau = max(max(c_top, xs) - kWindowBits, 0);
    // Each product truncated toward zero at 2^tau, in units of 2^tau: below 2^27, so the
    // 32 of them are summed in two 16-bit halves.
    const long long product = (long long)va * vb;
    const unsigned pu = unsigned((unsigned long long)(product < 0 ? -product : product) >> tau);
    const int lo = int(pu & 0xFFFF), hi = int(pu >> 16);
    const int sum_lo = warp_reduce<false>(product < 0 ? -lo : lo);
    const int sum_hi = warp_reduce<false>(product < 0 ? -hi : hi);
    // The accumulator truncated likewise (|C| / 2^tau < 2^26; the conversion truncates).
    const int cu = __float2int_rz(fo * pow2_biased(127 + gamma - tau));
    const long long total = (long long)cu + ((long long)sum_hi << 16) + sum_lo;
    // RZ24 by the conversion.
    const float f_new = __ll2float_rz(total);
    const int g_new = f_new != 0.0f ? tau + kScaleBias : kScaleZero;
    if (lane == owner) {
        f_cell = f_new;
        g_cell = g_new;
    }
}

// One block of warp tiles, all groups. The integer engine.
//
// Per group and fragment: four int8 mma.sync give the limb sums of the 16-bit operands,
// hence S. Every cell takes RZ24(C + S) in 32-bit arithmetic and keeps it unless the
// test above fails ("special" cells). Special cells in which one known product is the
// only one that can lose bits are repaired in place (the pair path); the others are
// redone by their whole warp (the warp path). Cells of wide rows or columns are left to
// the end of the group: their S again from 24-bit operands, the same test, and the warp
// path for those that fail it.
//
// Ten blocks of two warps fill an SM (shared memory allows ten). The launch bound keeps
// the register count at 96 for that: without it the rare paths raise the allocation and
// the SM holds fewer blocks, which costs far more than the bound's extra instructions.
template<bool CheckCells>
__global__ void __launch_bounds__(kBlockThreads, 10) int_kernel(KernelArgs p, float* reference) {
    __shared__ __align__(16) unsigned char stage_mem[2][kStageBytes];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row_tile_local = warp / kBlockColTiles, col_tile_local = warp % kBlockColTiles;
    const int row_tile0 = (p.block_row + blockIdx.x) * kBlockRowTiles;
    const int col_tile0 = blockIdx.y * kBlockColTiles;
    const int tile_cols = p.n / 16;
    const uint64_t first_ticket = uint64_t(row_tile0) * tile_cols + col_tile0 * 2;
    if(!CheckCells && (first_ticket >= p.end || first_ticket + tile_cols + 1 < p.first)) return;
    const int g4 = lane >> 2, t4 = lane & 3;
    const int row0 = (row_tile0 + row_tile_local) * kTileRows, col0 = (col_tile0 + col_tile_local) * kTileCols;
    // The lane's part of the staged-operand addresses of product u = lane (warp path).
    const int a_lane = 16 * ((lane >> 2) & 3) + 8 * (lane >> 4) + (lane & 3);
    const int b_lane = 64 * ((lane >> 2) & 3) + 4 * (lane >> 4) + (lane & 3);

    // Stage `s` receives group `g`: this block's A tiles, then its B tiles, 16 bytes per
    // thread at a time.
    const uint32_t stage_base = uint32_t(__cvta_generic_to_shared(stage_mem));
    const auto issue = [&](int g, int s) {
        constexpr int kAChunks = kStageA / 16, kBChunks = kStageChunks - kAChunks;
        const char* a_src = (const char*)(p.a + size_t(g) * p.row_tiles + row_tile0);
        const char* b_src = (const char*)(p.b + size_t(g) * p.col_tiles + col_tile0);
        const uint32_t dst = stage_base + uint32_t(s * kStageBytes);
#pragma unroll
        for (int i = 0; i < (kAChunks + kBlockThreads - 1) / kBlockThreads; ++i) {
            const int c = int(threadIdx.x) + i * kBlockThreads;
            if ((i + 1) * kBlockThreads <= kAChunks || c < kAChunks) cp_async16(dst + uint32_t(16 * c), a_src + 16 * c);
        }
#pragma unroll
        for (int i = 0; i < (kBChunks + kBlockThreads - 1) / kBlockThreads; ++i) {
            const int c = int(threadIdx.x) + i * kBlockThreads;
            if ((i + 1) * kBlockThreads <= kBChunks || c < kBChunks)
                cp_async16(dst + uint32_t(kStageA + 16 * c), b_src + 16 * c);
        }
    };

    float f[16];      // accumulators: C = f * 2^(gamma150 - 150)
    int gamma150[16]; // their scale, 255 for zero
#pragma unroll
    for (int cell = 0; cell < 16; ++cell) {
        f[cell] = 0.0f;
        gamma150[cell] = kScaleZero;
    }
    if (p.groups > 0) issue(0, 0);
    cp_async_wait_all();
    __syncthreads();

    for (int g = 0; g < p.groups; ++g) {
        if (g + 1 < p.groups) issue(g + 1, (g + 1) & 1);
        const unsigned char* stage = stage_mem[g & 1];
        const ATile* at = (const ATile*)(stage + row_tile_local * sizeof(ATile));
        const BTile* bt = (const BTile*)(stage + kStageA + col_tile_local * sizeof(BTile));

        const uint4 ah = *(const uint4*)at->hi[lane];
        const uint4 al = *(const uint4*)at->lo[lane];
        const uint32_t a_hi[4] = {ah.x, ah.y, ah.z, ah.w};
        const uint32_t a_lo[4] = {al.x, al.y, al.z, al.w};
        const PairMeta am = at->pair[g4];
        const int a_lo_min = int(am.bounds & 0xFF), a_lo_high = int((am.bounds >> 8) & 0xFF);
        const int a_xp = int((am.bounds >> 16) & 0xFF);

#pragma unroll
        for (int fr = 0; fr < kFragments; ++fr) {
            const uint4 bf = *(const uint4*)bt->frag[lane][fr];
            const PairMeta bm = bt->pair[fr][t4];
            int hh[4] = {0, 0, 0, 0}, mid[4] = {0, 0, 0, 0}, ll[4] = {0, 0, 0, 0};
            imma_ss(hh, a_hi, bf.x, bf.y);
            imma_su(mid, a_hi, bf.z, bf.w);
            imma_us(mid, a_lo, bf.x, bf.y);
            imma_uu(ll, a_lo, bf.z, bf.w);

            // Bounds shared by the lane's four cells of this fragment, biased by 150.
            const int lb150 = min(a_lo_min + int(bm.bounds & 0xFF), a_lo_high + int((bm.bounds >> 8) & 0xFF));
            const int xs_limit = int((bm.bounds >> 16) & 0xFF) - a_xp; // xs' - 24 + 150
            const uint32_t shift4 = am.shift4 + bm.shift4;             // per cell: shift + 126
            const uint32_t wide4 = ((am.bounds | bm.bounds) >> 24) & 0xF; // rows / columns too wide for 16 bits

            // ---- The fast path, every cell: RZ24(C + S) at the new scale, kept unless the
            // cell is special.
            unsigned special4 = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cell = 4 * fr + q;
                const float f_old = f[cell];
                const int g_old = gamma150[cell];
                // refresh is (top - 23) + 150, or below g_old for a zero accumulator.
                const int refresh = int((__float_as_uint(f_old) >> 23) & 0xFF) + g_old - kScaleBias;
                const int g_new = min(max(g_old, refresh), lb150);
                // The product sum scaled by 2^24, brought to the new scale. The shift count
                // is 24 - (shift - gamma') and lies in [0, 63] whenever the cell is not special.
                const long long sum24 = ((long long)(hh[q] * 256 + mid[q]) << 32) + (long long)ll[q] * 16777216ll;
                const int count = g_new - int(__byte_perm(shift4, 0, 0x4440 + q));
                const int s_scaled = shr64_lo(sum24, count);
                // The old accumulator at the new scale, the sum, and RZ24 by the conversion.
                const int c_scaled = __float2int_rz(f_old * pow2_biased(127 + g_old - g_new));
                const float f_new = __int2float_rz(c_scaled + s_scaled);
                // Special: the window or the largest product may cut a term, two low operands
                // meet, or the row / column has no 16-bit form. Bitwise, so nothing branches.
                const uint32_t low_or_wide = (am.mask[q >> 1] & bm.mask[q & 1]) | (wide4 & (1u << q));
                const bool special = (refresh > lb150 + 2) | (xs_limit > g_new) | (low_or_wide != 0);
                f[cell] = special ? f_old : f_new;
                gamma150[cell] = special ? g_old : g_new;
                special4 |= unsigned(special) << q;
            }
            if (!__any_sync(kFull, special4 != 0)) continue;

            // ---- Special cells, one cell position at a time across the warp.
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool mine = ((special4 >> q) & 1) != 0;
                if (!__any_sync(kFull, mine)) continue;
                const int cell = 4 * fr + q;
                const float f_old = f[cell];
                const int g_old = gamma150[cell];
                const int e8 = int((__float_as_uint(f_old) >> 23) & 0xFF);
                const int refresh = e8 + g_old - kScaleBias;
                const int g_new = min(max(g_old, refresh), lb150);
                const uint32_t low_pairs = am.mask[q >> 1] & bm.mask[q & 1];
                // The pair path: exactly one product, of two low operands, can lose bits, and
                // the accumulator sets the window (top > xs', so tau = top - 25).
                const bool pair = mine && low_pairs != 0 && (low_pairs & (low_pairs - 1)) == 0 &&
                                  ((wide4 >> q) & 1) == 0 && refresh <= lb150 + 2 && xs_limit <= g_new &&
                                  refresh >= xs_limit + 2;
                if (__any_sync(kFull, pair)) {
                    const int tau150 = e8 + g_old - kScaleBias - 2; // (top - 25) + 150
                    const int shift_byte = int((shift4 >> (8 * q)) & 0xFF);
                    // The product, from the staged limbs: operand u of the lane's row and column.
                    const int u = (__ffs(low_pairs) - 1) & 31;
                    const int word = (u >> 2) & 3, half = u >> 4;
                    const unsigned char* a_at =
                        (const unsigned char*)at->hi[4 * g4 + word] + 4 * ((q >> 1) + 2 * half) + (u & 3);
                    const unsigned char* b_at =
                        (const unsigned char*)bt->frag[4 * (2 * t4 + (q & 1)) + word][fr] + 4 * half + (u & 3);
                    const int a16 = int((signed char)a_at[0]) * 256 + int(a_at[sizeof(at->hi)]);
                    const int b16 = int((signed char)b_at[0]) * 256 + int(b_at[8]);
                    const int product = a16 * b16;
                    // Its part below 2^tau, in units of the 16-bit products.
                    const int below = tau150 - (shift_byte + 24); // tau - shift
                    const int magnitude = abs(product) & int((1u << min(max(below, 0), 31)) - 1u);
                    const long long sum24 = ((long long)(hh[q] * 256 + mid[q]) << 32) + (long long)ll[q] * 16777216ll -
                                            ((long long)(product < 0 ? -magnitude : magnitude) << 24);
                    const int count = tau150 - shift_byte; // 24 + (tau - shift) >= 0, as shift <= xs' < top
                    const int c_scaled = __float2int_rz(f_old * pow2_biased(127 + g_old - tau150));
                    const float f_new = __int2float_rz(c_scaled + shr64_lo(sum24, count));
                    f[cell] = pair ? f_new : f_old;
                    gamma150[cell] = pair ? tau150 : g_old;
                }
                // The warp path for the rest, one cell at a time.
                const bool wide = ((wide4 >> q) & 1) != 0;
                unsigned owners = __ballot_sync(kFull, mine && !pair && !wide);
                while (owners) {
                    const int owner = __ffs(owners) - 1;
                    owners &= owners - 1;
                    warp_path<false>(at, bt, fr, q >> 1, q & 1, owner, lane, a_lane, b_lane, f[cell], gamma150[cell]);
                }
            }
        }

        // ---- Cells whose row or column has no 16-bit form (their codes are staged in the
        // low-byte plane; above they were all special and left alone). Rare: S again with
        // 24-bit operands, three limbs (signed top, unsigned middle and low; a 16-bit
        // operand's top limb is the sign of its high byte), nine int8 mma; then the usual
        // test, and the warp path for those that fail it. Out here rather than in the
        // fragment loop, where its registers would crowd the fast path's.
        const bool rows_wide = ((am.bounds >> 24) & 0xF) != 0; // the lane's two rows
        const bool col_wide = ((bt->pair[lane >> 3][(lane >> 1) & 3].bounds >> (24 + (lane & 1))) & 1) != 0; // column `lane`
        if (__any_sync(kFull, rows_wide || col_wide)) {
            uint32_t a2[4], a1[4] = {ah.x, ah.y, ah.z, ah.w}, a0[4] = {al.x, al.y, al.z, al.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) a2[i] = sign_bytes(a1[i]);
            if ((am.bounds >> 24) & 1) { // row g: registers 0 and 2
                widen_codes(a0[0], int(am.shift4 & 0xFF), a2[0], a1[0], a0[0]);
                widen_codes(a0[2], int(am.shift4 & 0xFF), a2[2], a1[2], a0[2]);
            }
            if ((am.bounds >> 26) & 1) { // row g + 8: registers 1 and 3
                widen_codes(a0[1], int((am.shift4 >> 16) & 0xFF), a2[1], a1[1], a0[1]);
                widen_codes(a0[3], int((am.shift4 >> 16) & 0xFF), a2[3], a1[3], a0[3]);
            }
#pragma unroll
            for (int fr = 0; fr < kFragments; ++fr) {
                const PairMeta bm = bt->pair[fr][t4];
                const uint32_t wide4 = ((am.bounds | bm.bounds) >> 24) & 0xF;
                if (!__any_sync(kFull, wide4 != 0)) continue;
                const uint4 bf = *(const uint4*)bt->frag[lane][fr];
                uint32_t b2[2] = {sign_bytes(bf.x), sign_bytes(bf.y)}, b1[2] = {bf.x, bf.y}, b0[2] = {bf.z, bf.w};
                { // this lane's B operand column is 8 fr + g4
                    const PairMeta& om = bt->pair[fr][g4 >> 1];
                    if ((om.bounds >> (24 + (g4 & 1))) & 1) {
                        const int sb = int((om.shift4 >> (8 * (g4 & 1))) & 0xFF) - kShiftBias;
                        widen_codes(b0[0], sb, b2[0], b1[0], b0[0]);
                        widen_codes(b0[1], sb, b2[1], b1[1], b0[1]);
                    }
                }
                int x4[4] = {0, 0, 0, 0}, x3[4] = {0, 0, 0, 0}, x2[4] = {0, 0, 0, 0}, x1[4] = {0, 0, 0, 0},
                    x0[4] = {0, 0, 0, 0};
                imma_ss(x4, a2, b2[0], b2[1]);
                imma_su(x3, a2, b1[0], b1[1]);
                imma_us(x3, a1, b2[0], b2[1]);
                imma_su(x2, a2, b0[0], b0[1]);
                imma_uu(x2, a1, b1[0], b1[1]);
                imma_us(x2, a0, b2[0], b2[1]);
                imma_uu(x1, a1, b0[0], b0[1]);
                imma_uu(x1, a0, b1[0], b1[1]);
                imma_uu(x0, a0, b0[0], b0[1]);
                const int lb150 = min(a_lo_min + int(bm.bounds & 0xFF), a_lo_high + int((bm.bounds >> 8) & 0xFF));
                const int xs_limit = int((bm.bounds >> 16) & 0xFF) - a_xp;
                const uint32_t shift4 = am.shift4 + bm.shift4;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int cell = 4 * fr + q;
                    const bool wide = ((wide4 >> q) & 1) != 0;
                    const float f_old = f[cell];
                    const int g_old = gamma150[cell];
                    const int refresh = int((__float_as_uint(f_old) >> 23) & 0xFF) + g_old - kScaleBias;
                    const int g_new = min(max(g_old, refresh), lb150);
                    const long long s = ((long long)x4[q] << 32) + ((long long)x3[q] << 24) + ((long long)x2[q] << 16) +
                                        ((long long)x1[q] << 8) + x0[q];
                    // S times 2^(24 - count), count = 24 - (shift - gamma') as in the fast path.
                    const int count = g_new - int(__byte_perm(shift4, 0, 0x4440 + q));
                    const int s_scaled = count >= 24 ? shr64_lo(s, count - 24) : int(s << min(24 - count, 63));
                    const int c_scaled = __float2int_rz(f_old * pow2_biased(127 + g_old - g_new));
                    const float f_new = __int2float_rz(c_scaled + s_scaled);
                    const bool pass = refresh <= lb150 + 2 && xs_limit <= g_new && (am.mask[q >> 1] & bm.mask[q & 1]) == 0;
                    if (wide && pass) {
                        f[cell] = f_new;
                        gamma150[cell] = g_new;
                    }
                    unsigned owners = __ballot_sync(kFull, wide && !pass);
                    while (owners) {
                        const int owner = __ffs(owners) - 1;
                        owners &= owners - 1;
                        warp_path<true>(at, bt, fr, q >> 1, q & 1, owner, lane, a_lane, b_lane, f[cell], gamma150[cell]);
                    }
                }
            }
        }

        // The next group's operands have arrived, and nobody still reads this group's.
        cp_async_wait_all();
        __syncthreads();
    }


    // A warp owns two adjacent 16x16 lottery tiles. Keep the final words
    // on chip, including on a partial edge or a replay of a small hit range.
    // Staging is finished. Reuse its allocation for the epilogue.
    auto words = reinterpret_cast<uint32_t (*)[16][32]>(stage_mem);
#pragma unroll
    for(int cell = 0; cell < 16; ++cell){
        const int r = g4 + 8 * ((cell >> 1) & 1);
        const int c = 8 * (cell >> 2) + 2 * t4 + (cell & 1);
        float value = f[cell] * pow2_biased(127 + gamma150[cell] - kScaleBias - 18);
        words[warp][r][c] = __float_as_uint(value);
        if(CheckCells && row0+r < p.m && col0+c < p.n)
            reference[size_t(row0+r)*p.n+col0+c] = value;
    }
    __syncwarp();
    const int col = col0 + (lane / 16) * 16;
    const uint64_t tile = uint64_t(row0 / 16) * (p.n / 16) + col / 16;
    if(row0 + 16 > p.m || col + 16 > p.n || tile < p.first || tile >= p.end) return;
    uint32_t fold = 0;
#pragma unroll
    for(int c = 0; c < 16; ++c){
        const uint32_t x = fold * 0x9e3779b1u + words[warp][lane % 16][(lane / 16)*16+c];
        fold = (x << 13) | (x >> 19);
    }
    auto msg = reinterpret_cast<uint8_t (*)[128]>(stage_mem[1]);
    d_b3_store32(msg[warp] + 4*lane, fold);
    __syncwarp(0xffffu << ((lane / 16) * 16));
    if((lane & 15) == 0){
        uint32_t hash[8];
        d_b3_key_words(p.lottery.key, hash);
        d_b3_compress_in_place(hash, msg[warp] + 4*lane, 64, 0,
                               D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
        if(wins(hash, p.lottery.target)){
            const uint32_t slot = atomicAdd(p.found, 1u);
            if(slot < p.capacity){
                p.hits[slot].row = row0;
                p.hits[slot].col = col;
                for(int i=0; i<8; ++i) d_b3_store32(p.hits[slot].hash + 4*i, hash[i]);
            }
        }
    }
}
