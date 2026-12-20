// Operand packing for cp_fp8_fixq.cl / cp_fp8_fixq_sg8.cl:
// split, pack_a / pack_b with MASK_LEVEL 511, sparse_meta with co-located raw
// bytes, cert words in the miner orientation). Rows are packed in sorted
// order: packed row r is source row perm[r].

// Byte planes of x = V >> 3: x = 256 H + L with H int8 and L uint8; with
// FQ_SIGNED_LIMBS (portable dot4 kernel, every plane product s8 x s8) the same low
// byte read as int8 and H = (x + 128) >> 8 (|x| <= 30720, so |H| <= 120).
#ifdef FQ_SIGNED_LIMBS
#define FQ_HI(x) ((uchar)(((x) + 128) >> 8))
#else
#define FQ_HI(x) ((uchar)((x) >> 8))
#endif

// Signed E4M3 value in units of 2^-9.
inline int fq_decode(uint u) {
    const int field = (int)((u >> 3) & 15u);
    const int mag = (int)(((u & 7u) + (field ? 8u : 0u)) << max(field - 1, 0));
    return (u & 128u) ? -mag : mag;
}

// Per row and word w (K32 groups 32w..32w+31), three masks at sig[(t * rows +
// row) * cw + w]: t=0 the group fails the certificate rule (strong half:
// |V| % 512 != 0 somewhere; weak half: |V| % 8 != 0), t=1 some |V| % 8 != 0,
// t=2 some |V| % 512 != 0 (the greedy order's tiny / low masks).
// strong_first: A (strong in the first half of K), else B. Global (CW, rows).
__kernel void fq_signature(__global const uchar *codes, uint K, uint strong_first, __global uint *sig) {
    const uint w = get_global_id(0), row = get_global_id(1), rows = get_global_size(1);
    const uint G = K / 32u, cw = G / 32u;
    __global const uint *src = (__global const uint *)(codes + (size_t)row * K);
    uint bits = 0u, tiny = 0u, low = 0u;
    for (uint j = 0; j < 32u; ++j) {
        const uint g = w * 32u + j;
        int any = 0;
        for (uint q = 0; q < 8u; ++q) {
            const uint word = src[g * 8u + q];
            for (uint b = 0; b < 4u; ++b) any |= fq_decode((word >> (8u * b)) & 255u);
        }
        const int mask = ((g < G / 2u) == (strong_first != 0u)) ? 511 : 7;
        if (any & mask) bits |= 1u << j;
        if (any & 7) tiny |= 1u << j;
        if (any & 511) low |= 1u << j;
    }
    sig[(size_t)row * cw + w] = bits;
    sig[((size_t)rows + row) * cw + w] = tiny;
    sig[((size_t)2 * rows + row) * cw + w] = low;
}

// certw[tile][w] = groups every row of the `rows`-row tile passes (16 for the
// SIMD16 kernel, 8 for SIMD8). Global (CW, rows / tile).
__kernel void fq_cert(__global const uint *sig, __global const uint *perm, uint cw, uint rows,
                      __global uint *certw) {
    const uint w = get_global_id(0), tile = get_global_id(1);
    uint fail = 0u;
    for (uint r = 0; r < rows; ++r) fail |= sig[(size_t)perm[tile * rows + r] * cw + w];
    certw[(size_t)tile * cw + w] = ~fail;
}

// One work-item per (packed row, K32 group). Global (G, rows).
// A planes [rb][g][2][8 rows][32 k]; B planes [cb][g][2][8 kq][S cols][4 k]
// with S = sg (16 or 8 columns per block).
// meta: A [rb][g][16] = mask of rows 0..7, flag of rows 0..7; B [cb][g][2][S].
// sparse [row][g][16]: 0 tiny (V%8), 1 max ex over nonzero (-1000 none),
// 2..4 nonzero with ex == max-j, 5 V%128, 6 V%512, 7 V%8192, 8..15 raw bytes.
__kernel void fq_pack(__global const uchar *codes, __global const uint *perm, uint K, uint is_b, uint sg,
                      __global uchar *planes, __global uint *meta, __global uint *sparse) {
    const uint g = get_global_id(0), row = get_global_id(1);
    const uint G = K / 32u;
    __global const uint *src = (__global const uint *)(codes + (size_t)perm[row] * K + g * 32u);
    uint raw[8];
    for (uint q = 0; q < 8u; ++q) raw[q] = src[q];
    uint tiny = 0u, nz = 0u, m127 = 0u, m511 = 0u, m8191 = 0u;
    int mx = -1000;
    for (uint k = 0; k < 32u; ++k) {
        const uint u = (raw[k >> 2] >> (8u * (k & 3u))) & 255u;
        const int v = fq_decode(u);
        const uint bit = 1u << k;
        if (v & 7) tiny |= bit;
        if (v & 127) m127 |= bit;
        if (v & 511) m511 |= bit;
        if (v & 8191) m8191 |= bit;
        if (v) { nz |= bit; mx = max(mx, max((int)((u >> 3) & 15u), 1) - 7); }
    }
    uint m0 = 0u, m1 = 0u, m2 = 0u;
    for (uint k = 0; k < 32u; ++k) {
        if (!((nz >> k) & 1u)) continue;
        const uint u = (raw[k >> 2] >> (8u * (k & 3u))) & 255u;
        const int ex = max((int)((u >> 3) & 15u), 1) - 7;
        if (ex == mx) m0 |= 1u << k;
        else if (ex == mx - 1) m1 |= 1u << k;
        else if (ex == mx - 2) m2 |= 1u << k;
    }
    const uint count = popcount(tiny);
    const uint flag = (count > 0u ? 1u : 0u) | (count > 1u ? 2u : 0u) | ((tiny ? ctz(tiny) : 0u) << 3) |
                      ((uint)((nz ? mx : -60) + 64) << 8);
    __global uint *sp = sparse + ((size_t)row * G + g) * 16u;
    sp[0] = tiny; sp[1] = as_uint(mx); sp[2] = m0; sp[3] = m1; sp[4] = m2;
    sp[5] = m127; sp[6] = m511; sp[7] = m8191;
    for (uint q = 0; q < 8u; ++q) sp[8u + q] = raw[q];
    if (!is_b) {
        const uint rb = row / 8u, r = row % 8u;
        __global uchar *p = planes + ((size_t)rb * G + g) * 512u + r * 32u;
        for (uint k = 0; k < 32u; ++k) {
            const int x = fq_decode((raw[k >> 2] >> (8u * (k & 3u))) & 255u) >> 3;
            p[k] = FQ_HI(x);
            p[256u + k] = (uchar)(x & 255);
        }
        __global uint *m = meta + ((size_t)rb * G + g) * 16u;
        m[r] = m511;
        m[8u + r] = flag;
    } else {
        const uint cb = row / sg, cl = row % sg;
        __global uchar *p = planes + ((size_t)cb * G + g) * 64u * sg + cl * 4u;
        for (uint k = 0; k < 32u; ++k) {
            const int x = fq_decode((raw[k >> 2] >> (8u * (k & 3u))) & 255u) >> 3;
            p[(k >> 2) * 4u * sg + (k & 3u)] = FQ_HI(x);
            p[32u * sg + (k >> 2) * 4u * sg + (k & 3u)] = (uchar)(x & 255);
        }
        __global uint *m = meta + ((size_t)cb * G + g) * 2u * sg;
        m[cl] = m511;
        m[sg + cl] = flag;
    }
}
