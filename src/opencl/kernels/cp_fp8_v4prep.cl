// Pearl V4 zero-signal operand preparation on the GPU (OpenCL port of
// src/cuda/cp_fp8_prepare.cuh). Concatenate after cp_ocl_blake3.cl and
// cp_fp8_b200.cl.
//
// Noise lines: upstream sample_line (v4/api/noise.rs). Line i of (side,
// factor) is the keyed BLAKE3 of a 64-byte block {side, factor, i LE32, 0...};
// its 32 output bytes are rank-32 draws d, magnitude 1 + (d & 127), sign
// d & 128, scaled by bf16(8192 / bf16(floor(sqrt(1024 * sum mag^2)))) and
// rounded to BF16, then to E4M3 (round to nearest even, saturating).
//
// Operand cell (r, c) = strip(E4M3(beta * B200dot32(E[r], F[c]))), where the
// strip coin of a cell is taken from the FP32 bits of cell (r, c & ~3).
// Every float step is done in integer arithmetic or is exact, so the result
// does not depend on the device's division, square root or denormal modes.

inline uint v4_bf16_rn_bits(uint b) { return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; }
inline float v4_bf16_rn(float x) { return as_float(v4_bf16_rn_bits(as_uint(x))); }

// FP32 -> E4M3, round to nearest even, |x| >= 448 saturates to 448. Finite input.
inline uint v4_e4m3_satfinite(float x) {
    const uint b = as_uint(x);
    const uint sign = (b >> 24) & 0x80u;
    const uint a = b & 0x7fffffffu;
    if (a >= 0x43e00000u) return sign | 0x7eu;
    if (a < 0x00800000u) return sign;  // FP32 zero or denormal: far below 2^-10
    const int e = (int)(a >> 23) - 127;
    const uint mant = (a & 0x7fffffu) | 0x800000u;  // value = mant * 2^(e-23)
    int ee = max(e, -6);                               // E4M3 quantum 2^(ee-3)
    const int sh = ee - e + 20;
    uint n = 0u;
    if (sh < 32) {
        n = mant >> sh;
        const uint rem = mant & ((1u << sh) - 1u), hf = 1u << (sh - 1);
        if (rem > hf || (rem == hf && (n & 1u))) ++n;
    }
    if (n >= 16u) { n = 8u; ++ee; }
    return sign | (n < 8u ? n : ((uint)(ee + 7) << 3) | (n - 8u));
}

// bf16(8192 / bf16(floor(sqrt(square)))), with correctly rounded division.
inline float v4_line_scale(uint square) {
    uint root = (uint)sqrt((float)square);
    while (root * root > square) --root;
    while ((root + 1u) * (root + 1u) <= square) ++root;
    const uint rb = v4_bf16_rn_bits(as_uint((float)root));  // root >= 181, normal
    const uint mr = ((rb >> 16) & 0x7fu) | 0x80u;            // bf16 value = mr * 2^er
    const int er = (int)((rb >> 23) & 255u) - 127 - 7;
    // 8192 / (mr * 2^er) = (2^31 / mr) * 2^(13 - er - 31), quotient rounded to 24 bits.
    // 2^31 mod mr is never mr / 2 (mr in [128, 255]), so there are no ties.
    uint q = 0x80000000u / mr;
    const uint rem = 0x80000000u - q * mr;
    if (2u * rem > mr) ++q;
    return v4_bf16_rn(ldexp((float)q, 13 - er - 31));
}

__kernel void fp8_v4_noise_lines(__global const uchar *key, uint side, uint factor, uint count,
                                 __global uint *lines) {
    const uint line = get_global_id(0);
    if (line >= count) return;
    uchar block[64];
    for (int i = 0; i < 64; ++i) block[i] = 0;
    block[0] = (uchar)side;
    block[1] = (uchar)factor;
    block[2] = (uchar)line; block[3] = (uchar)(line >> 8);
    block[4] = (uchar)(line >> 16); block[5] = (uchar)(line >> 24);
    uint words[8];
    d_b3_key_words_g(key, words);
    d_b3_compress_in_place(words, block, 64, 0,
                           D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
    uint sum = 0u;
    for (int j = 0; j < 32; ++j) {
        const uint mag = 1u + ((words[j / 4] >> (8 * (j % 4))) & 127u);
        sum += mag * mag;
    }
    const float scale = v4_line_scale(sum * 1024u);
    for (int w = 0; w < 8; ++w) {
        uint packed = 0u;
        for (int j = 0; j < 4; ++j) {
            const uint draw = (words[w] >> (8 * j)) & 255u;
            const float mag = (float)((draw & 127u) + 1u);
            const float entry = v4_bf16_rn((draw & 128u ? -mag : mag) * scale);  // product exact
            packed |= v4_e4m3_satfinite(entry) << (8 * j);
        }
        lines[(size_t)line * 8 + w] = packed;
    }
}

inline uint v4_strip(float x, int coin, uint threshold, uint exponent) {
    const uint code = v4_e4m3_satfinite(x);
    if (coin && (code & 127u) < threshold) return (code & 0x87u) | (exponent << 3) | 1u;
    return code;
}

// One work-item per (row, 4-column group); out is rows x k E4M3 codes.
// Poshalf: A rows add `signal` in the first half of K, B rows (is_b) in the
// second; k/2 is a multiple of 16, so a 4-column group never straddles it.
// Zero signals pass +0 (fma(beta, dot, +0) as on CUDA).
__kernel void fp8_v4_operand(__global const uchar *e, __global const uchar *f, uint rows, uint k,
                             float beta, uint threshold, uint exponent, float signal, uint is_b,
                             __global uint *out) {
    const uint c4 = get_global_id(0), r = get_global_id(1);
    if (r >= rows || c4 * 4 >= k) return;
    uchar ev[32], fv[32];
    for (int i = 0; i < 32; ++i) ev[i] = e[(size_t)r * 32 + i];
    uint packed = 0u;
    int coin = 0;
    const float s = ((c4 * 4 >= k / 2) == (is_b != 0u)) ? signal : 0.0f;
    for (int j = 0; j < 4; ++j) {
        const uint c = c4 * 4 + j;
        for (int i = 0; i < 32; ++i) fv[i] = f[(size_t)c * 32 + i];
        const float dot = as_float(f8_group(0u, ev, fv, 32));
        const float x = fma(beta, dot, s);
        if (j == 0) coin = ((as_uint(x) >> 8) & 127u) < 112u;
        packed |= v4_strip(x, coin, threshold, exponent) << (8 * j);
    }
    out[((size_t)r * k) / 4 + c4] = packed;
}
