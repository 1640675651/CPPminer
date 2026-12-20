// Pearl V4 exact B200 FP8 GEMM for Intel Xe2 XMX (SIMD16): fixed-scale
// four-DPAS kernel with operand certificates, flattened to the miner configuration
// FQ_Q=10 FQ_PERM FQ_SPARSE FQ_BCOL FQ_REP32U EXACT_POWER GENERAL_PAIR
// TAGGED_CARRY FQ_CERT FQ_LANEBR FQ_COLOC, 16x16 subgroup tiles (TM=2 TN=1).
// Standalone program with cp_fp8_fqpack.cl appended; build options:
// -cl-std=CL2.0 -DFQ_CW=<K/1024>.
//
// Host flow (src/opencl/cp_fp8_ocl.cpp): per operand fq_signature -> host sort
// of rows by signature (grouping rows that fail the same K32 groups raises the
// certified share) -> fq_pack + fq_cert in sorted order -> fixq writes every
// cell to its canonical position (pra/pcb) -> fp8_hash_cells (cp_fp8_b200.cl).

#ifndef FQ_Q
#define FQ_Q 10
#endif
#define TM 2
#define TN 1
#ifndef FQ_CW
#define FQ_CW 1
#endif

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

#ifdef FQ_PORTABLE
// Portable dot4 form (AMD and other GPUs without Intel subgroups): -DFQ_PORTABLE
// -DFQ_DP4A -DFQ_SIGNED_LIMBS -DFQ_DOT=<n>. Same packed layout and certificates;
// lane = column within the 16-column block, plain loads instead of block reads and
// shuffles, any work-group shape with a multiple of 16 in x. Signed limbs (fq_pack):
// x = 256 H + L with H and L both int8, so all four plane products are s8 x s8.
// FQ_DOT: 1 __builtin_amdgcn_sudot4 (RDNA3/4), 2 __builtin_amdgcn_sdot4 (GFX9,
// RDNA2), 3 cl_khr_integer_dot_product (CL3.0), 0 scalar multiply-adds.
#ifndef FQ_SIGNED_LIMBS
#error FQ_PORTABLE needs FQ_SIGNED_LIMBS
#endif
#ifndef FQ_DOT
#define FQ_DOT 0
#endif
#if FQ_DOT == 3
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif
static inline int fq_sdot(uint a, uint b, int acc) {
#if FQ_DOT == 1
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, acc, false);
#elif FQ_DOT == 2
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
#elif FQ_DOT == 3
    return dot_acc_sat(as_char4(a), as_char4(b), acc);
#else
    const char4 x = as_char4(a), y = as_char4(b);
    return acc + (int)x.s0 * y.s0 + (int)x.s1 * y.s1 + (int)x.s2 * y.s2 + (int)x.s3 * y.s3;
#endif
}
#else
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifdef FQ_DP4A
// No matrix engine (Intel GPUs without XMX, or XMX disabled): the four byte-plane
// products use 4 x 8-bit dot products.
// Build with -cl-std=CL3.0 -DFQ_DP4A; same packed operands and certificates.
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#else
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#endif
#pragma OPENCL EXTENSION cl_khr_subgroup_ballot : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable
#endif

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
            // Keep this rare search rolled; unrolled it adds ~27 KB of cold
            // code to every inlined repair (kernel 46 -> 19 KB, B580 GEMM -3%).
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
// Global size: (N/16/TN * 16, M/8/TM). One subgroup = TM x TN tiles of 8x16.
#ifndef FQ_PORTABLE
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void fixq(__global const uchar *ap, __global const uchar *bp,
                   __global const uint *am, __global const uint *bm,
                   __global const uint *asm2, __global const uint *bsm2,
                   uint K, uint N, __global float *out,
                   __global const uint *pra, __global const uint *pcb,
                   __global const int2 *table, __global const int *cuts,
                   __global const uint *certw_a, __global const uint *certw_b) {
#ifdef FQ_PORTABLE
    const uint lane = (uint)get_global_id(0) & 15u;
#else
    const uint lane = get_sub_group_local_id();
#endif
    const uint cb0 = (uint)(get_global_id(0) / 16) * TN;
#ifdef FQ_PORTABLE
    // Launched with local Y = 1: a work-group-uniform row block, so the compiler keeps
    // the A rows in scalar registers (AMD: s_load, one SGPR operand per dot).
    const uint rb0 = (uint)(get_group_id(1) + get_global_offset(1)) * TM;
#else
    const uint rb0 = (uint)get_global_id(1) * TM;
#endif
    const uint G = K / 32;
    // One-word operand certificate: bit g set => every product of group g in this
    // subgroup tile passes the mask/flag test; only the strict carry range check remains.
#if defined(FQ_CW) && FQ_CW > 1
    uint cw = 0u;                                   // FQ_CW words per tile, reloaded every 32 groups
#else
    const uint cw = certw_a[rb0 / TM] & certw_b[cb0 / TN];
#endif
    int8 s[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
                s[i][j] = (int8)0;
        }

#define FQ_GSB (g < G / 2u)
    for (uint g = 0; g < G; ++g) {

// Insert at the start of a K32 iteration in the exact q10 kernel.

#define group_a ap
#define group_b bp
        uint amv[TM];
        int8 bh[TN], bl[TN];
        uint2 bmv[TN];
#ifndef FQ_DP4A
        short8 ah[TM], al[TM];
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            __global const ushort *p = (__global const ushort *)(group_a + ((size_t)((rb0 + i) * G + FQ_GLD) * FQ_NPL) * 256);
            ah[i] = as_short8(intel_sub_group_block_read_us8(p));
            al[i] = as_short8(intel_sub_group_block_read_us8(p + 128));
        }
#endif
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            __global const uint *p = (__global const uint *)(group_b + ((size_t)((cb0 + j) * G + FQ_GLD) * FQ_NPL) * 512);
#ifdef FQ_PORTABLE
            // Block-read layout: element e of lane l at p[e * 16 + l].
            p += lane;
            bh[j] = (int8)(p[0], p[16], p[32], p[48], p[64], p[80], p[96], p[112]);
            p += 128;
            bl[j] = (int8)(p[0], p[16], p[32], p[48], p[64], p[80], p[96], p[112]);
#else
            bh[j] = as_int8(intel_sub_group_block_read8(p));
            bl[j] = as_int8(intel_sub_group_block_read8(p + 128));
#endif
        }
#if defined(FQ_CW) && FQ_CW > 1
        if ((g & 31u) == 0u)
            cw = certw_a[(rb0 / TM) * FQ_CW + (g >> 5)] & certw_b[(cb0 / TN) * FQ_CW + (g >> 5)];
#endif
        const bool certg = ((cw >> (g & 31u)) & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            // metadata is loaded lazily below, only for uncertified groups
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int8 x, ll;
#ifdef FQ_DP4A
                {
                    // Each lane owns one output column (its B column is in bh/bl); the 8 A rows
                    // of block i are read as uniform 32-byte rows: one block read per plane
                    // (64 words; word r*8+k sits in element r>>1, lane (r&1)*8+k), then
                    // constant-lane broadcasts feed the dot products.
                    __global const uint *pa = (__global const uint *)(group_a + ((size_t)((rb0 + i) * G + FQ_GLD) * FQ_NPL) * 256);
                    const uint8 ub = as_uint8(bh[j]), vb = as_uint8(bl[j]);
#ifdef FQ_PORTABLE
                    // Uniform A rows: word k of row r at pa[r * 8 + k] (low plane at +64).
#define FQ_D4(r, k, c) { const uint hw = pa[(r) * 8 + (k)], lw = pa[64 + (r) * 8 + (k)]; \
                         hh = fq_sdot(hw, ub.c, hh); hl = fq_sdot(hw, vb.c, hl); \
                         lh = fq_sdot(lw, ub.c, lh); l2 = fq_sdot(lw, vb.c, l2); }
#define FQ_ROW(r, xo, lo) { int hh = 0, hl = 0, lh = 0, l2 = 0; \
                            FQ_D4(r, 0, s0) FQ_D4(r, 1, s1) FQ_D4(r, 2, s2) FQ_D4(r, 3, s3) \
                            FQ_D4(r, 4, s4) FQ_D4(r, 5, s5) FQ_D4(r, 6, s6) FQ_D4(r, 7, s7) \
                            xo = (hh << 8) + hl + lh; lo = l2; }
#else
                    const uint4 ha = intel_sub_group_block_read4(pa), la = intel_sub_group_block_read4(pa + 64);
#define FQ_AW(v, r, k) sub_group_broadcast(((r) >> 1) == 0 ? (v).s0 : ((r) >> 1) == 1 ? (v).s1 : ((r) >> 1) == 2 ? (v).s2 : (v).s3, ((r) & 1) * 8 + (k))
#define FQ_D4(r, k, c) { const uint hw = FQ_AW(ha, r, k), lw = FQ_AW(la, r, k); \
                         hh = dot_acc_sat(as_char4(hw), as_char4(ub.c), hh); hl = dot_acc_sat(as_char4(hw), as_uchar4(vb.c), hl); \
                         lh = dot_acc_sat(as_uchar4(lw), as_char4(ub.c), lh); l2 = dot_acc_sat(as_uchar4(lw), as_uchar4(vb.c), l2); }
#define FQ_ROW(r, xo, lo) { int hh = 0, hl = 0, lh = 0; uint l2 = 0u; \
                            FQ_D4(r, 0, s0) FQ_D4(r, 1, s1) FQ_D4(r, 2, s2) FQ_D4(r, 3, s3) \
                            FQ_D4(r, 4, s4) FQ_D4(r, 5, s5) FQ_D4(r, 6, s6) FQ_D4(r, 7, s7) \
                            xo = (hh << 8) + hl + lh; lo = (int)l2; }
#endif
#ifdef FQ_PORTABLE
                    // Limit the live A operands to 4 rows (64 packed words) at once.
                    x = ll = (int8)0;
                    #pragma unroll 1
                    for (int rr = 0; rr < 8; rr += 4) {
                        int p0, p1, p2, p3, q0, q1, q2, q3;
                        FQ_ROW(rr + 0, p0, q0)
                        FQ_ROW(rr + 1, p1, q1)
                        FQ_ROW(rr + 2, p2, q2)
                        FQ_ROW(rr + 3, p3, q3)
                        x = (int8)(x.s4567, p0, p1, p2, p3);
                        ll = (int8)(ll.s4567, q0, q1, q2, q3);
                    }
#else
                    int x0, x1, x2, x3, x4, x5, x6, x7, l0, l1, l2_, l3, l4, l5, l6, l7;
                    FQ_ROW(0, x0, l0) FQ_ROW(1, x1, l1) FQ_ROW(2, x2, l2_) FQ_ROW(3, x3, l3)
                    FQ_ROW(4, x4, l4) FQ_ROW(5, x5, l5) FQ_ROW(6, x6, l6) FQ_ROW(7, x7, l7)
#undef FQ_AW
                    x = (int8)(x0, x1, x2, x3, x4, x5, x6, x7);
                    ll = (int8)(l0, l1, l2_, l3, l4, l5, l6, l7);
#endif
#undef FQ_ROW
#undef FQ_D4
                }
#else
                x = intel_sub_group_i8_i8_matrix_mad_k32(ah[i], bh[j], (int8)0) << 8;
                x = intel_sub_group_i8_u8_matrix_mad_k32(ah[i], as_uint8(bl[j]), x);
                x = intel_sub_group_u8_i8_matrix_mad_k32(as_ushort8(al[i]), bh[j], x);
                ll = intel_sub_group_u8_u8_matrix_mad_k32(as_ushort8(al[i]), as_uint8(bl[j]), (int8)0);
#endif
                const int8 so =
                    s[i][j];
                const int8 tot = as_int8((as_uint8(x) << (14 - FQ_Q)) + as_uint8(ll >> (FQ_Q - 6)) + as_uint8(so));
#ifdef FQ_PORTABLE
                // Truncating to float and back keeps the leading 24 magnitude bits.
                // The OR caps clz at 8. Unsigned sign restoration covers INT_MIN.
                const uint8 mag24 = abs(tot);
                const uint8 drop = 8u - clz(mag24 | 0x00ffffffu);
                const uint8 kept = mag24 & ((uint8)0xffffffffu << drop);
                const uint8 sign24 = as_uint8(tot >> 31);
                int8 sn = as_int8((kept ^ sign24) - sign24);
#else
                int8 sn = convert_int8(convert_float8_rtz(tot));
#endif
                uint8 bad0 = abs(so) >> FQ_RANGE;   // strict carry check stays on every group
                if (!certg) {
#ifdef FQ_PORTABLE
                    __global const uint *pm = am + ((size_t)(rb0 + i) * G + g) * 16;
                    __global const uint *pb = bm + ((size_t)(cb0 + j) * G + g) * 32 + lane;
                    const uint8 ma = vload8(0, pm), fa_ = vload8(1, pm);
                    const uint2 bv = (uint2)(pb[0], pb[16]);
#else
                    const uint av = intel_sub_group_block_read(am + ((size_t)(rb0 + i) * G + g) * 16);
                    const uint2 bv = intel_sub_group_block_read2(bm + ((size_t)(cb0 + j) * G + g) * 32);
                    const uint8 ma = (uint8)(intel_sub_group_shuffle(av, 0u), intel_sub_group_shuffle(av, 1u),
                                             intel_sub_group_shuffle(av, 2u), intel_sub_group_shuffle(av, 3u),
                                             intel_sub_group_shuffle(av, 4u), intel_sub_group_shuffle(av, 5u),
                                             intel_sub_group_shuffle(av, 6u), intel_sub_group_shuffle(av, 7u));
                    const
                    uint8 fa_ = (uint8)(intel_sub_group_shuffle(av, 8u), intel_sub_group_shuffle(av, 9u),
                                             intel_sub_group_shuffle(av, 10u), intel_sub_group_shuffle(av, 11u),
                                             intel_sub_group_shuffle(av, 12u), intel_sub_group_shuffle(av, 13u),
                                             intel_sub_group_shuffle(av, 14u), intel_sub_group_shuffle(av, 15u));
#endif
                    bad0 |= (ma & (uint8)bv.s0) | (fa_ & (uint8)1u) | (uint8)(bv.s1 & 1u);
                }
                const uint8 bad = bad0;
                const uint ob = bad.s0 | bad.s1 | bad.s2 | bad.s3 | bad.s4 | bad.s5 | bad.s6 | bad.s7;
                // Per-lane branch on the execution mask (repair body is lane-local in this config).
                if (ob != 0u FQ_NEVER_COND) {
                    uint rb = (bad.s0 != 0u) | (bad.s1 != 0u) << 1 | (bad.s2 != 0u) << 2 | (bad.s3 != 0u) << 3 |
                              (bad.s4 != 0u) << 4 | (bad.s5 != 0u) << 5 | (bad.s6 != 0u) << 6 | (bad.s7 != 0u) << 7;
                    const uint col = (cb0 + j) * 16 + lane;
                    while (rb) {
                        const uint r = ctz(rb);
                        rb &= rb - 1u;
                        const uint row = (rb0 + i) * 8 + r;
                        const int sv = SEL8(so, r);
                        int ns;
                        {
                            float spv = 0.0f;
                            const float cf = fq_read_state(sv);
#ifdef FQ_SIGNED_LIMBS
                            // Signed low limbs: the same 256 X + ll, with ll moved into [0, 255].
                            const int xr = SEL8(x, r) + (SEL8(ll, r) >> 8), lr = SEL8(ll, r) & 255;
#else
                            const int xr = SEL8(x, r), lr = SEL8(ll, r);
#endif
                            ns = FQ_R32FN(cf,
                                           table, cuts,
                                           xr, lr,
                                           asm2 + ((size_t)row * G + g) * 16,
                                           bsm2 + ((size_t)col * G + g) * 16,
                                           (__global const uchar *)(asm2 + ((size_t)row * G + g) * 16 + 8),
                                           (__global const uchar *)(bsm2 + ((size_t)col * G + g) * 16 + 8), &spv);
                        }
                        sn = select(sn, (int8)ns, (int8)(0, 1, 2, 3, 4, 5, 6, 7) == (int8)(int)r);
                    }
                }
                    s[i][j] = sn;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const size_t row = (size_t)(rb0 + i) * 8 + r;
                const uint col = (cb0 + j) * 16 + lane;
                const int sv = ELEM(s[i][j], r);
                const float v = fq_read_state(sv) * FQ_OUT;
#ifdef FQ_PCOL
                // Columns stay in B's packed order (coalesced stores); the hash
                // kernel maps canonical columns back through B's inverse order.
                out[(size_t)pra[row] * N + col] = v;
#else
                out[(size_t)pra[row] * N + pcb[col]] = v;
#endif
            }
        }
}
