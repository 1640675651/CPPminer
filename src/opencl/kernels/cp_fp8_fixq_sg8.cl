// Pearl V4 exact B200 FP8 GEMM for Intel Xe-HPG XMX (Arc A-series, SIMD8):
// eight-lane fixed-scale kernel with split-DPAS A sharing:
// two adjacent eight-lane subgroups each load four of the eight A rows and
// compute neighbouring 8 x 8 output tiles. Flattened to FQ_Q=10 FQ_BCOL
// FQ_COLOC EXACT_POWER GENERAL_PAIR TAGGED_CARRY, TM=TN=1, K=1024 only.
// Standalone program with cp_fp8_fqpack.cl appended; build: -cl-std=CL2.0.
// Launch: global (n, m / 8), local (16, 4) (pairs of column tiles).

#define FQ_Q 10
#define TM 1
#define TN 1

// Fixed-scale exact B200 FP8 GEMM on Arc XMX. SG16 (Xe2).
//
// V = E4M3 value in units 2^-9. A K32 row-group is "flagged" if any V % 8 != 0;
// otherwise U = V/8 fits int16: H = U >> 8 (int8), L = U & 255 (uint8), and
// mask bit k = (V[k] % 256 != 0). For a cell-group with neither side flagged,
// disjoint masks and an integer carry c (units 2^-7, |c| < 2^26):
//   exact group result (units 2^-7) = RZ24((hh<<11) + (mid<<3) + (ll>>5) + c)
// Otherwise the whole subgroup replays the cell-group (B200 rule).
//
// State per cell: int s. |s| < 2^26 -> fast domain. Any other int value is
// an exact integer carry (from a float) that is out of the fast range, except
// INT_MIN which means "off-grid, value (units 2^-7) spilled to out[cell]".

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_ballot : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable

#define SPILL ((int)0x80000000)
#define FQ_R32FN fq_rep32u
#define FQ_BS 1
#define FQ_NOINL inline
#define FQ_NEVER_COND
#define FQ_CNT(i)
#define FQ_RANGE 28
#define FQ_RAW ((float)(1 << FQ_Q))          // state -> raw units
#define FQ_INV (1.0f / (float)(1 << FQ_Q))
#define FQ_OUT (1.0f / (float)(1 << (18 - FQ_Q)))  // state -> value

// Register-fed: xa / yb hold bytes (lane, lane+16) of the row / column.

// ---- Sparse repair, lane-local. Raw units 2^-18.
inline int fq_val(uint u) {
    const uint f = (u >> 3) & 15u;
    const int m = (int)(((u & 7u) | (f ? 8u : 0u)) << max((int)f - 1, 0));
    return (u & 128u) ? -m : m;
}
inline int fq_ex(uint u) { return max((int)((u >> 3) & 15u), 1) - 7; }

// Exact group result in raw units (RZ24 float). c: carry in raw units.
// X = hh*256 + mid, ll: floor-packed limb dots. am/bm: 16 fields (b strided by 16).

#define SEL8(v, m) (((m) & 4) ? (((m) & 2) ? (((m) & 1) ? (v).s7 : (v).s6) : (((m) & 1) ? (v).s5 : (v).s4))                           : (((m) & 2) ? (((m) & 1) ? (v).s3 : (v).s2) : (((m) & 1) ? (v).s1 : (v).s0)))
// Variant: every load issued up front (one latency per repair).
// 32-bit repair (state units 2^10 raw, FQ_Q == 10). Pre: s != SPILL, |s| < 2^27.
// Returns the new state; off-grid results are written to *spill and SPILL returned.

// One possibly off-grid product. All other products are represented by the
// integer limbs and are divisible by 4096 raw units. No exponent-mask loads.
#define FQ_SCALE(v,e) ((v) * as_float((uint)(127+(e))<<23))
// Valid q10 floats have magnitude zero or 2^-10 .. 2^36 (exclusive).
// A large integer produced from float is always even. Reserve large odd
// integers for a compressed float, leaving the common integer update intact.
inline int fq_tag_float(float v) {
    const uint raw=as_uint(v);
    const uint payload=((raw&0x7fffffffu)-(117u<<23))<<1;
    return as_int((raw>>31 ? 0x80000000u : 0x40000000u) | payload | 1u);
}
inline float fq_read_state(int state) {
    const uint u=as_uint(state);
    if ((u&1u) && abs(state)>=(1u<<28)) {
        const uint mag=((u&0x3fffffffu)>>1)+(117u<<23);
        return as_float((u&0x80000000u)|mag);
    }
    return (float)state;
}

// A singleton low-limb residue, in units of 64 raw product counts.
// fq_tag_float is supplied by the standard tagged-carry kernel.

// Unified 32-bit repair. cf: carry in state units (2^10 raw), any value.
FQ_NOINL int fq_rep32u(float cf,
                     __global const int2 *gpairs, __global const int *cuts,
                     int X, int ll,
                     __global const uint *am, __global const uint *bm,
                     __global const uchar *ar, __global const uchar *br, float *spill) {
    int t, fix;
    const uint bad = am[0] | bm[0*FQ_BS];
    const int upper = (int)am[1] + (int)bm[1*FQ_BS] + 18;
    const int top = (int)((as_uint(cf)>>23)&255u)-117;
    int anchor = top;
    if (top < upper) {
        const uint a0 = am[2], a1 = am[3], a2 = am[4];
        const uint b0 = bm[2*FQ_BS], b1 = bm[3*FQ_BS], b2 = bm[4*FQ_BS];
        if (a0 & b0) anchor = upper;
        else if (top < upper - 1 && ((a0 & b1) | (a1 & b0))) anchor = upper - 1;
        else if (top < upper - 2 && ((a0 & b2) | (a1 & b1) | (a2 & b0))) anchor = upper - 2;
        else if (top < upper - 3) {
            int act = -100;
            // Keep this rare search rolled (see cp_fp8_fixq.cl).
            #pragma unroll 1
            for (int k = 0; k < 32; ++k) {
                const uint x = ar[k], y = br[k];
                if ((x & 127u) && (y & 127u)) act = max(act, fq_ex(x) + fq_ex(y) + 18);
            }
            anchor = max(top, act);
        }
    }
    t = max(anchor - 25, 0);
    const uint lv =
                    t <= 6 ? 0u :
                    t <= 10 ? (am[5] & bm[5*FQ_BS]) : t <= 12 ? (am[6] & bm[6*FQ_BS])
                  : t <= 16 ? (am[7] & bm[7*FQ_BS]) : 0xffffffffu;   // words 8..15 hold raw bytes
    uint cand = bad | lv;
    const uint qlow = (1u << t) - 1u;
    fix = 0;
    while (cand) {
        const int k = ctz(cand);
        cand &= cand - 1u;
        const uint pair_id = ((uint)ar[k] << 8) | br[k];
        const int2 pair_val = gpairs[pair_id];
        const int residue_mag = (int)((uint)pair_val.y & qlow);
        fix += pair_val.x + (pair_val.y < 0 ? residue_mag : -residue_mag);
    }
    const int ct = convert_int_rtz(FQ_SCALE(cf, 10 - t));
    const int j = 22 - t;
    const int hi = X >> 8;
    const int lo = ((X & 255) << 14) + (ll << 6) + fix;
    const int tail = (lo >> t) + ct;
    const bool neg = hi + (tail >> j) < 0;
    const uint word = ((uint)hi << j) + (uint)tail;
    const float f = convert_float_rtz(neg ? 0u - word : word);
    const float v = FQ_SCALE(neg ? -f : f, t - 10);
    if (v == trunc(v) && fabs(v) < 0x1p31f) return convert_int_rtz(v);
    return fq_tag_float(v);
}

#define FQ_BYTE(v, k) ((SEL8((v), (k) >> 2) >> (((k) & 3) * 8)) & 255u)

#define ELEM(v, r) ((r) == 0 ? (v).s0 : (r) == 1 ? (v).s1 : (r) == 2 ? (v).s2 : (r) == 3 ? (v).s3 \
                  : (r) == 4 ? (v).s4 : (r) == 5 ? (v).s5 : (r) == 6 ? (v).s6 : (v).s7)
#define SETE(v, r, x) do { switch (r) { case 0: (v).s0 = (x); break; case 1: (v).s1 = (x); break; \
    case 2: (v).s2 = (x); break; case 3: (v).s3 = (x); break; case 4: (v).s4 = (x); break; \
    case 5: (v).s5 = (x); break; case 6: (v).s6 = (x); break; default: (v).s7 = (x); } } while (0)

// In-register repair of one row of a tile (the sparse rule restricted to
// non-flagged rows/cols, on-grid carry, cutoff known to lie in [10, 12]).

// Full in-register repair (q=10 state) for non-flagged rows/cols: exact cutoff from
// the top-exponent masks, candidate U values from the DPAS operand registers.
// Returns true if handled; sets *ns (SPILL -> *spv holds the state-units value).

#define FQ_NPL 2
#define FQ_GLD g

#pragma OPENCL EXTENSION cl_intel_subgroup_split_matrix_multiply_accumulate : enable
// Alchemist XMX. Each lane supplies four A bytes per row and owns one output column.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fixq_sg8(__global const uint *ap, __global const uint *bp,
                       __global const uint *am, __global const uint *bm,
                       __global const uint *arec, __global const uint *brec,
                       __global const uint *acert, __global const uint *bcert,
                       __global const int2 *pairs,
                       __global const uint *aorder, __global const uint *border,
                       uint n, __global float *out) {
    const uint lane = get_sub_group_local_id();
    const uint rt = get_global_id(1);
    const uint ct = get_global_id(0) / 8;
    const uint certified = acert[rt] & bcert[ct];
    const uint groups = 32;
    int8 carry[TM][TN] = {0};

    for (uint g = 0; g < groups; ++g) {
        int4 ah[TM]; int8 bh[TN];
        uint4 al[TM]; uint8 bl[TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            __global const uint *p = ap + ((rt * TM + i) * groups + g) * 128;
            p += (get_sub_group_id() & 1u) * 32u;
            ah[i] = as_int4(intel_sub_group_block_read4(p));
            al[i] = intel_sub_group_block_read4(p + 64);
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            __global const uint *p = bp + ((ct * TN + j) * groups + g) * 128;
            bh[j] = as_int8(intel_sub_group_block_read8(p));
            bl[j] = intel_sub_group_block_read8(p + 64);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int8 high = intel_sub_group_i8_i8_split_matrix_mad_k32(ah[i], bh[j], (int8)0);
                int8 x = as_int8(as_uint8(high) << 8);
                x = intel_sub_group_i8_u8_split_matrix_mad_k32(ah[i], bl[j], x);
                x = intel_sub_group_u8_i8_split_matrix_mad_k32(al[i], bh[j], x);
                const int8 low = intel_sub_group_u8_u8_split_matrix_mad_k32(al[i], bl[j], (int8)0);
                const int8 old = carry[i][j];
                const int8 total = as_int8((as_uint8(x) << 4) + (as_uint8(low) >> 4) + as_uint8(old));
                int8 next = convert_int8(convert_float8_rtz(total));
                uint8 bad = abs(old) >> FQ_RANGE;
                const uint cb = ct * TN + j;
                const uint rb = rt * TM + i;
                if (((certified >> g) & 1u) == 0) {
                    __global const uint *a = am + (rb * groups + g) * 16;
                    __global const uint *b = bm + (cb * groups + g) * 16;
                    const uint2 col = intel_sub_group_block_read2(b);
                    bad |= (vload8(0, a) & (uint8)col.s0) | (vload8(1, a) & 1u) | (col.s1 & 1u);
                }
                if (any(bad != 0u)) {
                    const uint8 marked = as_uint8(bad != 0u) & (uint8)(1,2,4,8,16,32,64,128);
                    uint rows = marked.s0 | marked.s1 | marked.s2 | marked.s3 |
                                marked.s4 | marked.s5 | marked.s6 | marked.s7;
                    __global const uint *b = brec + ((cb * 8 + lane) * groups + g) * 16;
                    while (rows) {
                        const uint r = ctz(rows);
                        rows &= rows - 1u;
                        __global const uint *a = arec + ((rb * 8 + r) * groups + g) * 16;
                        float spill;
                        const int repaired = fq_rep32u(fq_read_state(SEL8(old, r)), pairs, 0,
                                SEL8(x, r), SEL8(low, r), a, b,
                                (__global const uchar *)(a + 8), (__global const uchar *)(b + 8), &spill);
                        next = select(next, (int8)repaired, (int8)(0,1,2,3,4,5,6,7) == (int8)(int)r);
                    }
                }
                carry[i][j] = next;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
#ifdef FQ_PCOL
            const uint col = (ct * TN + j) * 8 + lane;  // packed column order, see cp_fp8_fixq.cl
#else
            const uint col = border[(ct * TN + j) * 8 + lane];
#endif
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint row = aorder[(rt * TM + i) * 8 + r];
                out[(size_t)row * n + col] = fq_read_state(carry[i][j][r]) * FQ_OUT;
            }
        }
    }
}
