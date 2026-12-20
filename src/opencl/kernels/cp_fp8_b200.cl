// Pearl V4 dense scan on OpenCL with exact B200 FP8 emulation.
// Concatenate after cp_ocl_blake3.cl. Build options: -DTILE_H=<h> -DTILE_W=<w>.
//
// B200 group rule (upstream utils.rs matmul_fp8_windowed, width 26): each group
// is the FP32 carry plus 32 exact E4M3 products. The anchor E is the largest
// stored exponent among the carry and the nonzero products; every term is
// truncated toward zero onto the grid 2^(E-25), the truncated terms are summed
// exactly, and the sum is truncated to FP32 (round toward zero).
//
// Inputs: a[m][k], bt[n][k] E4M3 bytes (row-major). One work-group per tile.

#ifndef TILE_H
#define TILE_H 4
#endif
#ifndef TILE_W
#define TILE_W 128
#endif
#define TILE_CELLS (TILE_H * TILE_W)
#define LANE_CELLS (TILE_CELLS / 16)

inline uint f8_shr(uint x, int s) { return s >= 32 ? 0u : x >> s; }
inline int f8_exp(uint x) { return max((int)((x >> 3) & 15u), 1) - 7; }
inline uint f8_sig(uint x) { return (x & 7u) | ((x & 0x78u) ? 8u : 0u); }

// Sum magnitude in units of 2^(anchor-25) -> FP32 bits, truncating.
inline uint f8_pack(uint magnitude, int negative, int anchor) {
    if (!magnitude) return 0u;
    int high = 31 - (int)clz(magnitude);
    int exponent = anchor + high - 25;
    uint sig = high > 25 ? magnitude >> (high - 25) : magnitude << (25 - high);
    if (exponent < -126) {
        sig = f8_shr(sig, -126 - exponent);
        exponent = -126;
    }
    sig >>= 2;
    uint sign = (uint)negative << 31;
    if (!sig) return sign;
    uint exponent_bits = (uint)(exponent + 127 - (sig < 0x800000u));
    return sign | (exponent_bits << 23) | (sig & 0x7fffffu);
}

// One B200 accumulation group of n <= 32 products onto carry.
inline uint f8_group(uint carry, const uchar *a, const uchar *b, int n) {
    uint field = (carry >> 23) & 255u;
    uint csig = (carry & 0x7fffffu) | (field ? 0x800000u : 0u);
    int ce = max((int)field, 1) - 127;
    int anchor = csig ? ce : -150;
    for (int j = 0; j < n; ++j) {
        uint x = a[j], y = b[j];
        if ((x & 127u) && (y & 127u)) anchor = max(anchor, f8_exp(x) + f8_exp(y));
    }
    uint cu = csig ? f8_shr(csig << 2, anchor - ce) : 0u;
    uint pos = (carry >> 31) ? 0u : cu;
    uint neg = (carry >> 31) ? cu : 0u;
    for (int j = 0; j < n; ++j) {
        uint x = a[j], y = b[j];
        uint term = f8_shr((f8_sig(x) * f8_sig(y)) << 19, max(0, anchor - f8_exp(x) - f8_exp(y)));
        if ((x ^ y) & 128u) neg += term; else pos += term;
    }
    return f8_pack(max(pos, neg) - min(pos, neg), neg > pos, anchor);
}

inline uint f8_dot(__global const uchar *a, __global const uchar *b, int k, uint carry) {
    uchar ab[32], bb[32];
    for (int g = 0; g < k; g += 32) {
        int n = min(32, k - g);
        for (int j = 0; j < n; ++j) { ab[j] = a[g + j]; bb[j] = b[g + j]; }
        carry = f8_group(carry, ab, bb, n);
    }
    // With k % 32 == 0 upstream ends with a singleton re-sum of the carry,
    // which turns -0 into +0. A partial last group keeps its signed zero.
    return (carry == 0x80000000u && !(k & 31)) ? 0u : carry;
}

inline int f8_wins(const uint *digest, __global const uchar *target) {
    for (int i = 7; i >= 0; --i) {
        uint bound = d_b3_load32_g(target + 4 * i);
        if (digest[i] != bound) return digest[i] < bound;
    }
    return 1;
}

typedef struct {
    uint row, col;
    uchar hash[32];
} f8_hit;

// Cell values of one tile into local memory, then fold, hash and compare.
static inline void f8_finish_tile(__local uint *cells, __local uint *message,
                           __global const uchar *key, __global const uchar *target,
                           uint row, uint col, __global f8_hit *hits, uint capacity,
                           volatile __global uint *found) {
    const uint lid = get_local_id(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        uint lane = 0u;
        for (int i = 0; i < LANE_CELLS; ++i)
            lane = rotate(lane * 0x9E3779B1u + cells[lid * LANE_CELLS + i], 13u);
        message[lid] = lane;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        uint cv[8], m[16];
        d_b3_key_words_g(key, cv);
        for (int i = 0; i < 16; ++i) m[i] = message[i];
        d_b3_compress_words(cv, m, 64u, 0ul,
                            D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
        if (f8_wins(cv, target)) {
            uint slot = atomic_inc(found);
            if (slot < capacity) {
                hits[slot].row = row;
                hits[slot].col = col;
                for (int i = 0; i < 8; ++i) d_b3_store32_g(hits[slot].hash + 4 * i, cv[i]);
            }
        }
    }
}

// Reference scan: one work-item per cell column strip, scalar B200 replay.
__kernel void fp8_scan_replay(__global const uchar *a, __global const uchar *bt,
                              uint k, uint tile_cols, ulong first_tile,
                              __global const uchar *key, __global const uchar *target,
                              __global f8_hit *hits, uint capacity,
                              volatile __global uint *found) {
    __local uint cells[TILE_CELLS];
    __local uint message[16];
    const ulong tile = first_tile + get_group_id(0);
    const uint row = (uint)(tile / tile_cols) * TILE_H;
    const uint col = (uint)(tile % tile_cols) * TILE_W;
    for (uint c = get_local_id(0); c < TILE_CELLS; c += get_local_size(0)) {
        uint r = c / TILE_W, j = c % TILE_W;
        cells[c] = f8_dot(a + (size_t)(row + r) * k, bt + (size_t)(col + j) * k, (int)k, 0u);
    }
    f8_finish_tile(cells, message, key, target, row, col, hits, capacity, found);
}

// Debug: raw cell values for an m x n block (no fold), for bitwise checks.
__kernel void fp8_cells_replay(__global const uchar *a, __global const uchar *bt,
                               uint k, uint n, __global const uint *carry, uint use_carry,
                               __global uint *out) {
    const uint i = get_global_id(1), j = get_global_id(0);
    if (j >= n) return;
    const size_t c = (size_t)i * n + j;
    out[c] = f8_dot(a + (size_t)i * k, bt + (size_t)j * k, (int)k, use_carry ? carry[c] : 0u);
}

// Tiles of a dense cell buffer (cells[row * n + col], the fixq path of
// cp_fp8_fixq.cl): fold, hash and compare. One work-group per tile.
__kernel void fp8_hash_cells(__global const uint *cells, uint n, uint tile_cols, ulong first_tile,
                             __global const uchar *key, __global const uchar *target,
                             __global f8_hit *hits, uint capacity,
                             volatile __global uint *found) {
    __local uint lc[TILE_CELLS];
    __local uint message[16];
    const ulong tile = first_tile + get_group_id(0);
    const uint row = (uint)(tile / tile_cols) * TILE_H;
    const uint col = (uint)(tile % tile_cols) * TILE_W;
    for (uint c = get_local_id(0); c < TILE_CELLS; c += get_local_size(0))
        lc[c] = cells[(size_t)(row + c / TILE_W) * n + col + c % TILE_W];
    f8_finish_tile(lc, message, key, target, row, col, hits, capacity, found);
}

// Same result as fp8_hash_cells with one work-item per tile (global = tiles,
// any local size): message word i folds tile cells [i * LANE_CELLS, (i + 1) *
// LANE_CELLS) in row-major order, then one keyed compression per work-item.
__kernel void fp8_hash_cells_wi(__global const uint *cells, uint n, uint tile_cols, ulong first_tile, uint count,
                                __global const uchar *key, __global const uchar *target,
                                __global f8_hit *hits, uint capacity,
                                volatile __global uint *found, uint row0) {
    const uint gid = get_global_id(0);
    if (gid >= count) return;
    const ulong tile = first_tile + gid;
    const uint row = (uint)(tile / tile_cols) * TILE_H;
    const uint col = (uint)(tile % tile_cols) * TILE_W;
    uint m[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint lane = 0u;
        #pragma unroll
        for (int j = 0; j < LANE_CELLS; ++j) {
            const int c = i * LANE_CELLS + j;
            lane = rotate(lane * 0x9E3779B1u + cells[(size_t)(row - row0 + c / TILE_W) * n + col + c % TILE_W], 13u);
        }
        m[i] = lane;
    }
    uint cv[8];
    d_b3_key_words_g(key, cv);
    d_b3_compress_words(cv, m, 64u, 0ul, D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
    if (f8_wins(cv, target)) {
        uint slot = atomic_inc(found);
        if (slot < capacity) {
            hits[slot].row = row;
            hits[slot].col = col;
            for (int i = 0; i < 8; ++i) d_b3_store32_g(hits[slot].hash + 4 * i, cv[i]);
        }
    }
}

// row0 (both per-tile kernels): the first matrix row held in `cells` (a row
// band; 0 for the whole matrix). Hits report matrix rows.
// As fp8_hash_cells_wi, for a cell matrix whose columns are stored in a packed
// order: canonical column c lives at column cinv[c].
__kernel void fp8_hash_cells_pc(__global const uint *cells, __global const uint *cinv, uint n, uint tile_cols, ulong first_tile, uint count,
                                __global const uchar *key, __global const uchar *target,
                                __global f8_hit *hits, uint capacity,
                                volatile __global uint *found, uint row0) {
    const uint gid = get_global_id(0);
    if (gid >= count) return;
    const ulong tile = first_tile + gid;
    const uint row = (uint)(tile / tile_cols) * TILE_H;
    const uint col = (uint)(tile % tile_cols) * TILE_W;
    uint pc[TILE_W];
    #pragma unroll
    for (int j = 0; j < TILE_W; ++j) pc[j] = cinv[col + j];
    uint m[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint lane = 0u;
        #pragma unroll
        for (int j = 0; j < LANE_CELLS; ++j) {
            const int c = i * LANE_CELLS + j;
            lane = rotate(lane * 0x9E3779B1u + cells[(size_t)(row - row0 + c / TILE_W) * n + pc[c % TILE_W]], 13u);
        }
        m[i] = lane;
    }
    uint cv[8];
    d_b3_key_words_g(key, cv);
    d_b3_compress_words(cv, m, 64u, 0ul, D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
    if (f8_wins(cv, target)) {
        uint slot = atomic_inc(found);
        if (slot < capacity) {
            hits[slot].row = row;
            hits[slot].col = col;
            for (int i = 0; i < 8; ++i) d_b3_store32_g(hits[slot].hash + 4 * i, cv[i]);
        }
    }
}
