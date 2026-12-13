// Pearl V4 dense scan, exact B200 FP8 on Intel XMX (DPAS int8).
// Concatenate after cp_ocl_blake3.cl and cp_fp8_b200.cl.
// Build options: -DSG=8|16 -DTILE_H=4|8 -DTILE_W=<multiple of SG>
//
// Units. An E4M3 byte with field f (subnormal: 1) and significand s is
// s * 2^(f-10). A product is m * 2^(fa+fb-20) with m = sa*sb <= 225.
//
// B200 group rule (upstream utils.rs, width 26): anchor E = max stored
// exponent of the FP32 carry and of every nonzero product (fa+fb-14); each
// term is truncated toward zero onto the grid 2^(E-25); the exact sum is
// truncated to FP32. A product is on the grid iff fa+fb >= E-5.
//
// Planes. Per operand row and K32 group, with fmax the largest field and
// d = fmax - f for each nonzero element:
//   H band d in 0..3   q = s << (3-d)        (|q| <= 120)
//   L band d in 4..7   q = s << (7-d)
//   W band d in 8..11  q = s << (11-d)       (B side only)
//   outlier            A: d >= 8, B: d >= 12 (rare; masked, replayed per term)
// V4 operands carry ~1.5 deliberately tiny elements per 32 (upstream
// `downscale`); on B they land in W. The in-band dot:
//   D = 4096*HH + 256*(HL + LH) + 16*(LL + HW) + LW   at 2^(S-38), S = fmaxA+fmaxB
// (six DPAS, pairs with equal scale chained through the DPAS accumulator). A-side outliers are the same positions for every
// lane of the subgroup and are replayed per term without divergence.
//
// Exactness. With Q = S - E + 5, a product of bands (dA, dB) leaves the grid
// iff dA + dB > Q. H/L x H/L needs Q >= 14 (else the group is replayed, rare);
// L x W pairs with dA + dB > Q are found with bin masks and corrected to their
// truncated value. Everything is summed exactly at 2^F, F = min(E-25, S-38),
// then shifted to the grid (exact) and truncated to FP32.

#ifndef FP8_XMX_COMMON
#define FP8_XMX_COMMON
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#ifndef SG
#define SG 16
#endif
// Cooperative exact replay: default where measured faster (B580, SG16:
// 15.1 -> 14.6 ms); the A770 (SG8) keeps the per-lane path until timed.
#if SG == 16 && !defined(FP8_NO_COOP) && !defined(FP8_COOP)
#define FP8_COOP
#endif
#define XM 8            // DPAS rows (M)
#define NO_FIELD (-64)
#define A_PLANES 3       // H, L, W (W only feeds the INT32 path)
#define B_PLANES 3

// Per (row, group). bin[i]: positions with d == i (i < 4).
// A side: x[i] = positions with 4+i <= d <= 7 (cumulative L-band masks).
// B side: x[i] = positions with d == 8+i (W-band bins).
// out: outliers (A: d >= 8, B: d >= 12).
// pad[0..3]: lo, hi, low mask (d >= 7), outliers beyond the W band (d >= 12)
// of the INT32 path (see fp8_xmx_prep).
typedef struct { int fmax; uint bin[4]; uint x[4]; uint out; uint pad[6]; } f8_meta;

// ---------------------------------------------------------------- prep
// One work-item per (row, group). Plane layouts (DPAS operand order):
//   A: [row/8][g][plane][8 rows][32 bytes]
//   B: [row/SG][g][plane][8 kquads][SG cols][4 bytes]
// A also gets imeta: [row/8][g][field][8 rows] uint, fields {fmax, lo, hi, low,
// out12, 0, 0, 0}, read by one subgroup block read per 8-row block.
__kernel void fp8_xmx_prep(__global const uchar *src, uint rows, uint k, uint is_b,
                           __global char *planes, __global f8_meta *meta, __global uint *imeta) {
    const uint row = get_global_id(1), g = get_global_id(0);
    const uint groups = k / 32;
    if (row >= rows || g >= groups) return;
    __global const uchar *p = src + (size_t)row * k + g * 32;
    int fmax = NO_FIELD;
    for (int u = 0; u < 32; ++u)
        if (p[u] & 127u) fmax = max(fmax, max((int)((p[u] >> 3) & 15u), 1));
    f8_meta m;
    m.fmax = fmax;
    for (int i = 0; i < 4; ++i) { m.bin[i] = 0u; m.x[i] = 0u; }
    for (int i = 0; i < 6; ++i) m.pad[i] = 0u;
    m.out = 0u;
    // INT32 fast path bounds: lowest set bit of any element (lo), of any element
    // outside the low mask (hi), and the low mask (d >= 7), in units of 2^0.
    int lo = 1000, hi = 1000;
    uint lowm = 0u, out12 = 0u;
    for (int u = 0; u < 32; ++u) {
        const uint x = p[u];
        const int s = (int)f8_sig(x);
        if (!s) continue;
        const int f = max((int)((x >> 3) & 15u), 1);
        const int lb = f - 10 + (int)ctz((uint)s);
        lo = min(lo, lb);
        if (fmax - f >= 7) lowm |= 1u << u; else hi = min(hi, lb);
        if (fmax - f >= 12) out12 |= 1u << u;
    }
    m.pad[0] = (uint)lo; m.pad[1] = (uint)hi; m.pad[2] = lowm; m.pad[3] = out12;
    const int blk = is_b ? SG : XM, np = is_b ? B_PLANES : A_PLANES;
    const size_t block = (size_t)(row / blk) * groups + g;
    __global char *base = planes + block * (np * 32 * blk);
    const uint lr = row % blk;
    for (int u = 0; u < 32; ++u) {
        const uint x = p[u];
        const int f = max((int)((x >> 3) & 15u), 1);
        const int s = (int)f8_sig(x);
        int qh = 0, ql = 0, qw = 0;
        if (s) {
            const int d = fmax - f;
            const uint bit = 1u << u;
            if (d <= 3) { qh = s << (3 - d); m.bin[d] |= bit; }
            else if (d <= 7) {
                ql = s << (7 - d);
                if (!is_b) for (int i = 0; i <= d - 4; ++i) m.x[i] |= bit;
            } else if (d <= 11) {
                qw = s << (11 - d);
                if (is_b) m.x[d - 8] |= bit;
                else m.out |= bit;  // the exact path still replays A's W band per term
            }
            else m.out |= bit;
            if (x & 128u) { qh = -qh; ql = -ql; qw = -qw; }
        }
        size_t off;
        if (!is_b) off = (size_t)lr * 32 + u;
        else off = ((size_t)(u >> 2) * SG + lr) * 4 + (u & 3);
        base[0 * 32 * blk + off] = (char)qh;
        base[1 * 32 * blk + off] = (char)ql;
        base[2 * 32 * blk + off] = (char)qw;
    }
    meta[(size_t)row * groups + g] = m;
    if (imeta) {
        __global uint *im = imeta + ((size_t)(row / XM) * groups + g) * 64 + row % XM;
        im[0] = (uint)fmax; im[8] = (uint)lo; im[16] = (uint)hi; im[24] = lowm; im[32] = out12;
        im[40] = 0u; im[48] = 0u; im[56] = 0u;
    }
}

// ---------------------------------------------------------------- scan helpers
#if SG == 16
typedef short8 xa_t;
#define XLOAD_A(ptr) as_short8(intel_sub_group_block_read_us8((__global const ushort *)(ptr)))
#else
typedef int8 xa_t;
#define XLOAD_A(ptr) as_int8(intel_sub_group_block_read8((__global const uint *)(ptr)))
#endif
#define XLOAD_B(ptr) as_int8(intel_sub_group_block_read8((__global const uint *)(ptr)))
#define DPAS(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (int8)0)

// imeta of one 8-row block: one block read, then field f of row r by shuffle.
#if SG == 16
typedef uint4 im_t;
#define IM_LOAD(p) intel_sub_group_block_read4((__global const uint *)(p))
#define IM_F(v, c, hi, r) intel_sub_group_shuffle((v).c, (uint)(r) + (hi))
#define IM_FMAX(v, r) IM_F(v, s0, 0u, r)
#define IM_LO(v, r) IM_F(v, s0, 8u, r)
#define IM_HI(v, r) IM_F(v, s1, 0u, r)
#define IM_LOW(v, r) IM_F(v, s1, 8u, r)
#define IM_OUT12(v, r) IM_F(v, s2, 0u, r)
#else
typedef uint8 im_t;
#define IM_LOAD(p) intel_sub_group_block_read8((__global const uint *)(p))
#define IM_FMAX(v, r) intel_sub_group_shuffle((v).s0, (uint)(r))
#define IM_LO(v, r) intel_sub_group_shuffle((v).s1, (uint)(r))
#define IM_HI(v, r) intel_sub_group_shuffle((v).s2, (uint)(r))
#define IM_LOW(v, r) intel_sub_group_shuffle((v).s3, (uint)(r))
#define IM_OUT12(v, r) intel_sub_group_shuffle((v).s4, (uint)(r))
#endif

#if SG == 8 && defined(FP8_UNCHAINED)
// Arc A-series driver 32.0.101.9150 miscombined independent DPAS results held in
// ordinary temporaries; keep them volatile there. The default
// chained form has no independent temporaries and needs no volatile (exact on
// the A770: all tests + 4 x 32768 real cells, 2026-11-26).
#define DOT_TEMP volatile
#else
#define DOT_TEMP
#endif

// Largest field sum among nonzero pairs from the top 4 bins per side, or -1000.
inline int f8_pair_max(int S, uint4 a, uint4 b) {
    if (a.s0 & b.s0) return S;
    if ((a.s0 & b.s1) | (a.s1 & b.s0)) return S - 1;
    if ((a.s0 & b.s2) | (a.s1 & b.s1) | (a.s2 & b.s0)) return S - 2;
    if ((a.s0 & b.s3) | (a.s1 & b.s2) | (a.s2 & b.s1) | (a.s3 & b.s0)) return S - 3;
    return -1000;
}

// Truncated product on the grid of anchor E, in grid units (signed).
inline long f8_term(uint x, uint y, int E) {
    const uint m = f8_sig(x) * f8_sig(y);
    const int sh = f8_exp(x) + f8_exp(y) + 19 - E;
    const long t = sh >= 0 ? ((long)m << sh) : (long)f8_shr(m, -sh);
    return ((x ^ y) & 128u) ? -t : t;
}

// Exact product in units of 2^F (F at or below the product's LSB), signed.
inline long f8_exact(uint x, uint y, int F) {
    const long t = (long)(f8_sig(x) * f8_sig(y)) << (max((int)((x >> 3) & 15u), 1) +
                                                     max((int)((y >> 3) & 15u), 1) - 20 - F);
    return ((x ^ y) & 128u) ? -t : t;
}

// Product truncated toward zero onto the grid 2^F, signed int, in units of
// 2^F; the caller guarantees |product| < 2^(F+31).
inline int f8_int_term(uint x, uint y, int F) {
    const int m = (int)(f8_sig(x) * f8_sig(y));
    const int sh = max((int)((x >> 3) & 15u), 1) + max((int)((y >> 3) & 15u), 1) - 20 - F;
    const int t = sh >= 0 ? m << sh : (sh > -32 ? m >> -sh : 0);
    return ((x ^ y) & 128u) ? -t : t;
}

// Exact sum in units of 2^F -> FP32 bits, truncating (RZ24); normal results only.
inline uint f8_pack_int(int total, int F) {
    if (!total) return 0u;
    const uint mag = total < 0 ? (uint)(-total) : (uint)total;
    const int hb = 31 - (int)clz(mag);
    const uint sig = hb >= 23 ? mag >> (hb - 23) : mag << (23 - hb);
    return (total < 0 ? 0x80000000u : 0u) | ((uint)(hb + F + 127) << 23) | (sig & 0x7fffffu);
}

// One B200 group of one cell, computed by the whole subgroup (CUDA's warp
// path): lane l takes products u = l, l + SG, ...; the anchor and the two
// signed sums are subgroup reductions. Same arithmetic as f8_group_direct
// (the reference replay), so it is exact for every cell and needs no replay.
inline uint f8_group_coop(uint carry, __global const uchar *a, __global const uchar *b, uint lane) {
#ifdef FP8_COOP_STUB
    return carry + a[lane] + b[lane];  // timing only
#endif
    const uint cf = (carry >> 23) & 255u;
    const uint csig = (carry & 0x7fffffu) | (cf ? 0x800000u : 0u);
    const int ce = max((int)cf, 1) - 127;
    int pe = -150;
    #pragma unroll
    for (int i = 0; i < 32 / SG; ++i) {
        const uint x = a[lane + i * SG], y = b[lane + i * SG];
        if ((x & 127u) && (y & 127u)) pe = max(pe, f8_exp(x) + f8_exp(y));
    }
    const int anc = max(csig ? ce : -150, sub_group_reduce_max(pe));
    uint pos = 0u, neg = 0u;
    #pragma unroll
    for (int i = 0; i < 32 / SG; ++i) {
        const uint x = a[lane + i * SG], y = b[lane + i * SG];
        const uint t = f8_shr((f8_sig(x) * f8_sig(y)) << 19, max(0, anc - f8_exp(x) - f8_exp(y)));
        if ((x ^ y) & 128u) neg += t; else pos += t;
    }
    pos = sub_group_reduce_add(pos);
    neg = sub_group_reduce_add(neg);
    const uint cu = csig ? f8_shr(csig << 2, anc - ce) : 0u;
    if (carry >> 31) neg += cu; else pos += cu;
    return f8_pack(max(pos, neg) - min(pos, neg), neg > pos, anc);
}

// Register-fed form: xa / yb hold this lane's 32/SG operand bytes (byte i is
// product u = lane * (32/SG) + i) of the row and of the owner's column.
inline uint f8_group_coop_r(uint carry, uint xa, uint yb) {
    const uint cf = (carry >> 23) & 255u;
    const uint csig = (carry & 0x7fffffu) | (cf ? 0x800000u : 0u);
    const int ce = max((int)cf, 1) - 127;
    int pe = -150;
    #pragma unroll
    for (int i = 0; i < 32 / SG; ++i) {
        const uint x = (xa >> (8 * i)) & 255u, y = (yb >> (8 * i)) & 255u;
        if ((x & 127u) && (y & 127u)) pe = max(pe, f8_exp(x) + f8_exp(y));
    }
    const int anc = max(csig ? ce : -150, sub_group_reduce_max(pe));
    uint pos = 0u, neg = 0u;
    #pragma unroll
    for (int i = 0; i < 32 / SG; ++i) {
        const uint x = (xa >> (8 * i)) & 255u, y = (yb >> (8 * i)) & 255u;
        const uint t = f8_shr((f8_sig(x) * f8_sig(y)) << 19, max(0, anc - f8_exp(x) - f8_exp(y)));
        if ((x ^ y) & 128u) neg += t; else pos += t;
    }
    pos = sub_group_reduce_add(pos);
    neg = sub_group_reduce_add(neg);
    const uint cu = csig ? f8_shr(csig << 2, anc - ce) : 0u;
    if (carry >> 31) neg += cu; else pos += cu;
    return f8_pack(max(pos, neg) - min(pos, neg), neg > pos, anc);
}

// One B200 group (32 products) onto carry, reading global memory directly
// (no private arrays, which would move the kernel's state to scratch memory).
inline uint f8_group_direct(uint carry, __global const uchar *a, __global const uchar *b) {
    const uint cf = (carry >> 23) & 255u;
    const uint csig = (carry & 0x7fffffu) | (cf ? 0x800000u : 0u);
    const int ce = max((int)cf, 1) - 127;
    int anc = csig ? ce : -150;
    for (int u = 0; u < 32; ++u) {
        const uint x = a[u], y = b[u];
        if ((x & 127u) && (y & 127u)) anc = max(anc, f8_exp(x) + f8_exp(y));
    }
    const uint cu = csig ? f8_shr(csig << 2, anc - ce) : 0u;
    uint pos = (carry >> 31) ? 0u : cu, neg = (carry >> 31) ? cu : 0u;
    for (int u = 0; u < 32; ++u) {
        const uint x = a[u], y = b[u];
        const uint t = f8_shr((f8_sig(x) * f8_sig(y)) << 19, max(0, anc - f8_exp(x) - f8_exp(y)));
        if ((x ^ y) & 128u) neg += t; else pos += t;
    }
    return f8_pack(max(pos, neg) - min(pos, neg), neg > pos, anc);
}

// Byte u of this lane's B row-group (bv holds its 32 raw bytes).
#define F8_BW(u) (((((u) & 16) ? (((u) & 8) ? (((u) & 4) ? bv.s7 : bv.s6) : (((u) & 4) ? bv.s5 : bv.s4)) : (((u) & 8) ? (((u) & 4) ? bv.s3 : bv.s2) : (((u) & 4) ? bv.s1 : bv.s0))) >> (((u) & 3) * 8)) & 255u)

inline int f8_pick8(int8 v, int i) {
    return i < 4 ? (i < 2 ? (i ? v.s1 : v.s0) : (i == 3 ? v.s3 : v.s2))
                 : (i < 6 ? (i == 5 ? v.s5 : v.s4) : (i == 7 ? v.s7 : v.s6));
}

// The exact banded group update of one cell (the fallback of the INT32 path).
// Sets *dirty, leaving the carry, when the group must be replayed per term.
inline uint f8_exact_group(uint c, int dot, __global const f8_meta *ma, __global const uchar *aq,
                           const uint8 bv, int mb_fmax, uint4 mb_bin, uint4 mb_x, uint mb_out,
                           bool *dirty) {
    const int ma_fmax = ma->fmax;
    const uint cf = (c >> 23) & 255u;
    const uint csig = (c & 0x7fffffu) | (cf ? 0x800000u : 0u);
    const int ce = max((int)cf, 1) - 127;
    int E = csig ? ce : -150;
    const int S = ma_fmax + mb_fmax;
    const bool any = ma_fmax != NO_FIELD && mb_fmax != NO_FIELD;
    if (any && (!csig || S - 14 > ce)) {
        int pm = f8_pair_max(S, vload4(0, (__global const uint *)ma + 1), mb_bin);
        if (pm == -1000) {
            pm = NO_FIELD * 2;  // exact scan of all nonzero pairs (rare)
            for (int u = 0; u < 32; ++u) {
                const uint x = aq[u], y = F8_BW(u);
                if ((x & 127u) && (y & 127u))
                    pm = max(pm, max((int)((x >> 3) & 15u), 1) + max((int)((y >> 3) & 15u), 1));
            }
        }
        if (pm > NO_FIELD) E = max(E, pm - 14);
    }
    const int Q = S - E + 5;
    uint c_out;
    if (any && Q < 14) {
        // The carry dominates the band by more than 5 binades.
        // Rare: replay this group for this row after the row loop (one
        // non-unrolled copy of that code, no private arrays).
        *dirty = true;
        c_out = c;
    } else {
        // Exact sum at 2^F, F = min(grid, bulk scale).
        const int G = E - 25, Fb = S - 38;
        const int F = any ? min(G, Fb) : G;
        const int sG = G - F;
        long total = 0;
        if (csig) {
            const long cu = (long)f8_shr(csig << 2, E - ce) << sG;
            total = (c >> 31) ? -cu : cu;
        }
        if (any) {
            if (dot) total += (long)dot << (Fb - F);
#ifndef FP8_NO_CORR
            // A outliers: same positions in every lane; replay against all of B.
            const uint ma_out = ma->out;
            uint mask = ma_out;
            while (mask) {
                const int u = 31 - (int)clz(mask & (0u - mask));
                mask &= mask - 1u;
                const uint x = aq[u], y = F8_BW(u);
                if ((x & 127u) && (y & 127u)) total += f8_term(x, y, E) << sG;
            }
            // B outliers below W (rare) against in-band A.
            mask = mb_out & ~ma_out;
            while (mask) {
                const int u = 31 - (int)clz(mask & (0u - mask));
                mask &= mask - 1u;
                const uint x = aq[u], y = F8_BW(u);
                if (x & 127u) total += f8_term(x, y, E) << sG;
            }
            // L x W products off the grid (dA + dB > Q): exact -> truncated.
            if (Q < 18) {
                uint cand = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {          // dB = 8 + i
                    const int t = Q - 8 - i + 1 - 4;    // need dA >= Q-dB+1, x[] starts at 4
                    const uint mbx = i == 0 ? mb_x.s0 : i == 1 ? mb_x.s1 : i == 2 ? mb_x.s2 : mb_x.s3;
                    if (t <= 3) cand |= mbx & ma->x[max(t, 0)];
                }
                while (cand) {
                    const int u = 31 - (int)clz(cand & (0u - cand));
                    cand &= cand - 1u;
                    const uint x = aq[u], y = F8_BW(u);
                    total += (f8_term(x, y, E) << sG) - f8_exact(x, y, F);
                }
            }
#endif
        }
        const ulong mag = total < 0 ? (ulong)(-total) : (ulong)total;
        c_out = f8_pack((uint)(mag >> sG), total < 0, E);
    }
    return c_out;
}


#endif  // FP8_XMX_COMMON

// ---------------------------------------------------------------- scan
// Work-group: NRB blocks of XM rows x TILE_W cols, TILE_W/SG subgroups of
// XR x SG cells. Each group's B planes, meta and bytes are loaded once and
// reused by all NRB row blocks (B traffic, not math, bounds the kernel).
// The host concatenates this file once per NRB with its own XSCAN_NAME.
#ifndef NRB
#define NRB 1
#endif
#ifndef XSCAN_NAME
#define XSCAN_NAME fp8_scan_xmx
#endif
#undef XR
#define XR (XM * NRB)
#define F8_GET(i) case i: c = carry[i]; break;
#define F8_SET(i) case i: carry[i] = c; break;
#undef F8_CASES
#if NRB == 1
#define F8_CASES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#elif NRB == 2
#define F8_CASES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#elif NRB == 4
#define F8_CASES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)     X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)
#else
#error "NRB must be 1, 2 or 4"
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void XSCAN_NAME(__global const uchar *a, __global const uchar *bt,
                           __global const char *a_planes, __global const char *b_planes,
                           __global const f8_meta *a_meta, __global const f8_meta *b_meta,
                           uint k, uint tile_cols, uint rb0, ulong first_tile, ulong last_tile,
                           __global const uchar *key, __global const uchar *target,
                           __global f8_hit *hits, uint capacity,
                           volatile __global uint *found, __global uint *dbg_cells,
                           __global const uint *a_imeta) {
    __local uint cells[XR * TILE_W];
    __local uint message[16];
#ifdef FP8_ASLM
    __local uchar a_slm[(TILE_W / SG) * XM * 32];
    __local uchar *a_s = a_slm + get_sub_group_id() * (XM * 32);
#endif
    const uint groups = k / 32;
    const uint lane = get_sub_group_local_id();
    const uint sgid = get_sub_group_id();
    const uint tiles_per_wg = XR / TILE_H;
    const ulong wg = get_group_id(0);
#ifdef FP8_ROW_MAJOR_WG
    const uint row0 = (uint)(rb0 + wg / tile_cols) * XR;
    const uint colt = (uint)(wg % tile_cols);
#else
    // Column-major work-group order: consecutive work-groups share one tile
    // column of B (kept in L2) and walk down the row blocks of this launch.
    const uint nrbl = (uint)(get_num_groups(0) / tile_cols);
    const uint row0 = (uint)(rb0 + wg % nrbl) * XR;
    const uint colt = (uint)(wg / nrbl);
#endif
    const uint col0 = colt * TILE_W + sgid * SG;
    const uint j = col0 + lane;

    __global const char *ap = a_planes + (size_t)(row0 / XM) * groups * (A_PLANES * 32 * XM);
    __global const char *bp = b_planes + (size_t)(col0 / SG) * groups * (B_PLANES * 32 * SG);
    __global const f8_meta *am = a_meta + (size_t)row0 * groups;
    __global const f8_meta *bm = b_meta + (size_t)j * groups;
    __global const uchar *araw = a + (size_t)row0 * k;
    __global const uchar *braw = bt + (size_t)j * k;

    uint carry[XR];
    #pragma unroll
    for (int r = 0; r < XR; ++r) carry[r] = 0u;


    for (uint g = 0; g < groups; ++g) {
        __global const char *bg = bp + (size_t)g * (B_PLANES * 32 * SG);
        const int8 bx0 = XLOAD_B(bg), bx1 = XLOAD_B(bg + 32 * SG), bx2 = XLOAD_B(bg + 64 * SG);
        uint gdirty = 0u;
        __global const f8_meta *mb = bm + g;
        // This lane's B meta in registers: {fmax, bin0..3, w8..w11, out}.
        const uint16 mbv = vload16(0, (__global const uint *)mb);
        const int mb_fmax = as_int(mbv.s0);
        const uint4 mb_bin = mbv.s1234, mb_x = mbv.s5678;
        const uint mb_out = mbv.s9;
        const uint4 mb_ext = (uint4)(mbv.sa, mbv.sb, mbv.sc, 0u);  // lo, hi, low
        __global const uchar *bq = braw + g * 32;
        const uint8 bv = vload8(0, (__global const uint *)bq);
        #pragma unroll
        for (int blk = 0; blk < NRB; ++blk) {
        __global const char *ag = ap + ((size_t)blk * groups + g) * (A_PLANES * 32 * XM);
        // Six DPAS, chained through the accumulator where the scales match:
        //   D = 4096 HH + 256 (HL + LH) + 16 (LL + HW) + LW, exact in int32 (< 2^31).
        const xa_t aH = XLOAD_A(ag), aL = XLOAD_A(ag + 32 * XM), aW = XLOAD_A(ag + 64 * XM);
        const im_t iv = IM_LOAD(a_imeta + ((size_t)(row0 / XM + blk) * groups + g) * 64);
#ifdef FP8_AREG
        // The block's raw A rows in registers, 32/SG bytes per lane each; byte u
        // of row r is F8_AX(u) (a shuffle, no memory round trip in the loops).
#if SG == 16
#define F8_ROWB(R) ((uint)intel_sub_group_block_read_us((__global const ushort *)(araw + (size_t)(R) * k + g * 32)))
#define F8_AXR(xa, u) ((intel_sub_group_shuffle((xa), (uint)(u) >> 1) >> (((u) & 1) * 8)) & 255u)
#else
#define F8_ROWB(R) intel_sub_group_block_read((__global const uint *)(araw + (size_t)(R) * k + g * 32))
#define F8_AXR(xa, u) ((intel_sub_group_shuffle((xa), (uint)(u) >> 2) >> (((u) & 3) * 8)) & 255u)
#endif
        const uint ar0 = F8_ROWB(blk * XM + 0), ar1 = F8_ROWB(blk * XM + 1), ar2 = F8_ROWB(blk * XM + 2),
                   ar3 = F8_ROWB(blk * XM + 3), ar4 = F8_ROWB(blk * XM + 4), ar5 = F8_ROWB(blk * XM + 5),
                   ar6 = F8_ROWB(blk * XM + 6), ar7 = F8_ROWB(blk * XM + 7);
#undef F8_ROWB
#define F8_ROWX(r) ((r) == 0 ? ar0 : (r) == 1 ? ar1 : (r) == 2 ? ar2 : (r) == 3 ? ar3 : (r) == 4 ? ar4 : (r) == 5 ? ar5 : (r) == 6 ? ar6 : ar7)
#ifdef FP8_ASLM
        // Each subgroup stages its block's A rows in its own SLM slice (no
        // work-group barrier); the mask loops read bytes from there.
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#if SG == 16
        { __local ushort *d = (__local ushort *)a_s;
          d[0 * 16 + lane] = (ushort)ar0; d[1 * 16 + lane] = (ushort)ar1; d[2 * 16 + lane] = (ushort)ar2; d[3 * 16 + lane] = (ushort)ar3;
          d[4 * 16 + lane] = (ushort)ar4; d[5 * 16 + lane] = (ushort)ar5; d[6 * 16 + lane] = (ushort)ar6; d[7 * 16 + lane] = (ushort)ar7; }
#else
        { __local uint *d = (__local uint *)a_s;
          d[0 * 8 + lane] = ar0; d[1 * 8 + lane] = ar1; d[2 * 8 + lane] = ar2; d[3 * 8 + lane] = ar3;
          d[4 * 8 + lane] = ar4; d[5 * 8 + lane] = ar5; d[6 * 8 + lane] = ar6; d[7 * 8 + lane] = ar7; }
#endif
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#define F8_AQ(u) ((uint)a_s[r * 32 + (u)])
#else
#define F8_AQ(u) F8_AXR(F8_ROWX(r), u)
#endif
#else
#define F8_AQ(u) aq[u]
#endif
#ifndef FP8_UNCHAINED
        // Horner form through one accumulator per cell: identical int32 bits
        // (wrapping arithmetic), 2 live accumulators instead of 7.
        DOT_TEMP int8 acc = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx0, (int8)0) * 16;
        acc = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx0, acc);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx1, acc) * 16;
        acc = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx1, acc);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx2, acc) * 16;
        acc = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx2, acc);
        const int8 dv = acc;
        const int dots[XM] = {dv.s0, dv.s1, dv.s2, dv.s3, dv.s4, dv.s5, dv.s6, dv.s7};
#ifndef FP8_NO_INT
        DOT_TEMP int8 acw = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx0, (int8)0) * 16;
        acw = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx1, acw) * 16;
        acw = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx2, acw);
        const int8 dw = acw;
        const int dots2[XM] = {dw.s0, dw.s1, dw.s2, dw.s3, dw.s4, dw.s5, dw.s6, dw.s7};
#endif
#else
        DOT_TEMP int8 t1 = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx0, (int8)0);
        DOT_TEMP int8 t2 = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx0, (int8)0);
        t2 = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx1, t2);
        DOT_TEMP int8 t3 = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx1, (int8)0);
        t3 = intel_sub_group_i8_i8_matrix_mad_k32(aH, bx2, t3);
        DOT_TEMP int8 t4 = intel_sub_group_i8_i8_matrix_mad_k32(aL, bx2, (int8)0);
        const int8 t1v = t1, t2v = t2, t3v = t3, t4v = t4;
        const int8 dv = ((t1v * 16 + t2v) * 16 + t3v) * 16 + t4v;
        const int dots[XM] = {dv.s0, dv.s1, dv.s2, dv.s3, dv.s4, dv.s5, dv.s6, dv.s7};
#ifndef FP8_NO_INT
        // A's W band: D2 = 256 WH + 16 WL + WW at 2^(S-42), exact in int32.
        DOT_TEMP int8 t5 = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx0, (int8)0);
        DOT_TEMP int8 t6 = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx1, (int8)0);
        DOT_TEMP int8 t7 = intel_sub_group_i8_i8_matrix_mad_k32(aW, bx2, (int8)0);
        const int8 t5v = t5, t6v = t6, t7v = t7;
        const int8 dw = (t5v * 16 + t6v) * 16 + t7v;
        const int dots2[XM] = {dw.s0, dw.s1, dw.s2, dw.s3, dw.s4, dw.s5, dw.s6, dw.s7};
#endif
#endif  // FP8_UNCHAINED
        uint ldirty = 0u;  // rows of this block left to the exact path, per lane
#ifdef FP8_DPAS_ONLY
        #pragma unroll
        for (int r = 0; r < XM; ++r) carry[blk * XM + r] += (uint)dots[r];
        continue;
#endif
        #pragma unroll
        for (int r = 0; r < XM; ++r) {
            const int R = blk * XM + r;
            __global const f8_meta *ma = am + (size_t)R * groups + g;
            const int ma_fmax = (int)IM_FMAX(iv, r);
            __global const uchar *aq = araw + (size_t)R * k + g * 32;
            const uint c = carry[R];
            const uint cf = (c >> 23) & 255u;
            const uint csig = (c & 0x7fffffu) | (cf ? 0x800000u : 0u);
            const int ce = max((int)cf, 1) - 127;
            int E = csig ? ce : -150;
            const int S = ma_fmax + mb_fmax;
            const bool any = ma_fmax != NO_FIELD && mb_fmax != NO_FIELD;
#ifndef FP8_NO_INT
            // INT32 path. All terms are summed in int32 at a scale T on (or above)
            // the B200 grid 2^(E-25), and RZ24 is applied once.
            //  - fast guard: nw = min(lowest carry bit, lowest product bit
            //    bound), no product of two low elements, top - 25 <= nw and
            //    S - 38 <= nw. Every term is already on the grid; T = nw.
            //  - anchored: upper = S - 14 <= top - 1, so E = top and T = top - 25;
            //    with lb >= T only products of two low elements can leave the
            //    grid, and those are truncated one by one.
            // Both bounds keep |sum| < 2^31.
            if (!any) continue;  // no products: the carry is unchanged
            {
                const uint4 ax = (uint4)(IM_LO(iv, r), IM_HI(iv, r), IM_LOW(iv, r), IM_OUT12(iv, r));
                const int top = csig ? ce : -1000;
                const int lsbc = csig ? ce - 23 + (int)ctz(csig) : 1000;
                const int lb = min(as_int(ax.s0) + as_int(mb_ext.s1), as_int(ax.s1) + as_int(mb_ext.s0));
                const int nw = min(lsbc, lb);
                const uint lowpair = ax.s2 & mb_ext.s2;
                const bool fast = !lowpair && top - 25 <= nw && S - 38 <= nw;
#ifdef FP8_COOP_ALL
                const bool anch = false;  // every non-fast cell takes the cooperative replay
#else
                const bool anch = S - 14 <= top - 1 && lb >= top - 25;
#endif
                if ((fast || anch) && (cf || !csig)) {
                    const int T = fast ? nw : top - 25;
                    int tot = 0, dsum = dots[r], dsum2 = dots2[r];
                    // Low pairs inside the DPAS bands: exact out of D / D2, truncated in.
                    uint mask = lowpair & ~ax.s3 & ~mb_out;
#ifdef FP8_ABL_NOLOW
                    mask = 0u;
#endif
                    while (mask) {
                        const int u = 31 - (int)clz(mask & (0u - mask));
                        mask &= mask - 1u;
                        const uint x = F8_AQ(u), y = F8_BW(u);
                        if (ma_fmax - max((int)((x >> 3) & 15u), 1) >= 8) dsum2 -= f8_int_term(x, y, S - 42);
                        else dsum -= f8_int_term(x, y, S - 38);
                        tot += f8_int_term(x, y, T);
                    }
                    tot += (dsum >> min(T - (S - 38), 31)) + (dsum2 >> min(T - (S - 42), 31));
                    if (csig) {
                        const int cs = ce - 23 - T;
                        const int cv = cs >= 0 ? (int)(csig << cs) : (int)(csig >> -cs);
                        tot += (c >> 31) ? -cv : cv;
                    }
                    mask = ax.s3;  // A outliers beyond W (same positions in every lane)
#ifdef FP8_ABL_NOAOUT
                    mask = 0u;
#endif
                    while (mask) {
                        const int u = 31 - (int)clz(mask & (0u - mask));
                        mask &= mask - 1u;
                        const uint x = F8_AQ(u), y = F8_BW(u);
                        if (y & 127u) tot += f8_int_term(x, y, T);
                    }
                    mask = mb_out & ~ax.s3;  // B outliers against A's bands
#ifdef FP8_ABL_NOBOUT
                    mask = 0u;
#endif
                    while (mask) {
                        const int u = 31 - (int)clz(mask & (0u - mask));
                        mask &= mask - 1u;
                        const uint x = F8_AQ(u), y = F8_BW(u);
                        if (x & 127u) tot += f8_int_term(x, y, T);
                    }
                    carry[R] = f8_pack_int(tot, T);
                    continue;
                }
            }
#endif
#ifndef FP8_NO_INT
            // Deferred: each lane later walks only its own exact rows.
            ldirty |= 1u << r;
            continue;
#else
            bool dirty = false;
            const uint c_out = f8_exact_group(c, dots[r], ma, aq, bv, mb_fmax, mb_bin, mb_x, mb_out, &dirty);
            if (dirty) gdirty |= 1u << R;
            carry[R] = c_out;
#endif
        }
#if defined(FP8_COOP) && !defined(FP8_NO_INT)
#ifdef FP8_COUNT
        { const uint n = sub_group_reduce_add((uint)popcount(ldirty)); if (lane == 0 && n) atomic_add(found, n); }
#endif
#ifdef FP8_SKIP_EXACT
        ldirty = 0u;  // timing only: drops the special cells (wrong results)
#endif
#ifdef FP8_NEVER
        if (k != 12345u) ldirty = 0u;  // timing only: code kept, never run
#endif
        if (sub_group_any(ldirty != 0u)) {
#ifdef FP8_COOP_GLOBAL
            #pragma unroll
            for (int r = 0; r < XM; ++r) {
                const int R = blk * XM + r;
                uint lanes = sub_group_reduce_add(((ldirty >> r) & 1u) << lane);
                while (lanes) {
                    const uint owner = ctz(lanes);
                    lanes &= lanes - 1u;
                    const uint c = f8_group_coop(intel_sub_group_shuffle(carry[R], owner),
                                                 araw + (size_t)R * k + g * 32,
                                                 bt + (size_t)(col0 + owner) * k + g * 32, lane);
                    if (lane == owner) carry[R] = c;
                }
            }
#else
            // The block's A rows, 32/SG bytes per lane each, loaded up front
            // (independent loads, one round trip instead of one per cell).
#ifndef FP8_AREG
#if SG == 16
#define F8_ROWB(R) ((uint)intel_sub_group_block_read_us((__global const ushort *)(araw + (size_t)(R) * k + g * 32)))
#else
#define F8_ROWB(R) intel_sub_group_block_read((__global const uint *)(araw + (size_t)(R) * k + g * 32))
#endif
            const uint ar0 = F8_ROWB(blk * XM + 0), ar1 = F8_ROWB(blk * XM + 1), ar2 = F8_ROWB(blk * XM + 2),
                       ar3 = F8_ROWB(blk * XM + 3), ar4 = F8_ROWB(blk * XM + 4), ar5 = F8_ROWB(blk * XM + 5),
                       ar6 = F8_ROWB(blk * XM + 6), ar7 = F8_ROWB(blk * XM + 7);
#undef F8_ROWB
#endif
            #pragma unroll
            for (int r = 0; r < XM; ++r) {
                const int R = blk * XM + r;
                const uint xa = r == 0 ? ar0 : r == 1 ? ar1 : r == 2 ? ar2 : r == 3 ? ar3
                              : r == 4 ? ar4 : r == 5 ? ar5 : r == 6 ? ar6 : ar7;
                uint lanes = sub_group_reduce_add(((ldirty >> r) & 1u) << lane);
                while (lanes) {
                    const uint owner = ctz(lanes);
                    lanes &= lanes - 1u;
                    // The owner's column bytes for this lane: word lane*(32/SG)/4 of its bv.
                    const uint w0 = intel_sub_group_shuffle(bv.s0, owner), w1 = intel_sub_group_shuffle(bv.s1, owner),
                               w2 = intel_sub_group_shuffle(bv.s2, owner), w3 = intel_sub_group_shuffle(bv.s3, owner),
                               w4 = intel_sub_group_shuffle(bv.s4, owner), w5 = intel_sub_group_shuffle(bv.s5, owner),
                               w6 = intel_sub_group_shuffle(bv.s6, owner), w7 = intel_sub_group_shuffle(bv.s7, owner);
#if SG == 16
                    const uint wi = lane >> 1;
#else
                    const uint wi = lane;
#endif
                    uint yb = wi == 0 ? w0 : wi == 1 ? w1 : wi == 2 ? w2 : wi == 3 ? w3
                            : wi == 4 ? w4 : wi == 5 ? w5 : wi == 6 ? w6 : w7;
#if SG == 16
                    yb = (yb >> (16 * (lane & 1u))) & 0xffffu;
#endif
                    const uint c = f8_group_coop_r(intel_sub_group_shuffle(carry[R], owner), xa, yb);
                    if (lane == owner) carry[R] = c;
                }
            }
#endif
        }
#elif !defined(FP8_NO_INT)
        while (ldirty) {
            const int r = 31 - (int)clz(ldirty & (0u - ldirty));
            ldirty &= ldirty - 1u;
            const int R = blk * XM + r;
            uint c;
            switch (R) {
            F8_CASES(F8_GET)
            }
            bool dirty = false;
            c = f8_exact_group(c, f8_pick8(dv, r), am + (size_t)R * groups + g, araw + (size_t)R * k + g * 32,
                               bv, mb_fmax, mb_bin, mb_x, mb_out, &dirty);
            if (dirty) gdirty |= 1u << R;
            switch (R) {
            F8_CASES(F8_SET)
            }
        }
#endif
#undef F8_AQ
#ifdef FP8_AREG
#undef F8_AXR
#undef F8_ROWX
#endif
        }  // blk
        if (gdirty) {
            #pragma unroll 1
            for (int R = 0; R < XR; ++R) {
                if (!(gdirty & (1u << R))) continue;
                uint c;
                switch (R) {
                F8_CASES(F8_GET)
                }
                c = f8_group_direct(c, araw + (size_t)R * k + g * 32, bq);
                switch (R) {
                F8_CASES(F8_SET)
                }
            }
        }
    }
    // Upstream's final singleton re-sum (k % 32 == 0) turns -0 into +0.
    #pragma unroll
    for (int r = 0; r < XR; ++r) {
        const uint v = carry[r] == 0x80000000u ? 0u : carry[r];
        cells[r * TILE_W + sgid * SG + lane] = v;
    }
    if (dbg_cells) {
        #pragma unroll
        for (int r = 0; r < XR; ++r)
            dbg_cells[(size_t)(row0 + r) * (tile_cols * TILE_W) + j] = cells[r * TILE_W + sgid * SG + lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Fold and hash each TILE_H x TILE_W lottery tile in this work-group.
    const uint lid = get_local_id(0);
    for (uint t = 0; t < tiles_per_wg; ++t) {
        const ulong tile = (ulong)(row0 / TILE_H + t) * tile_cols + colt;
        if (lid < 16) {
            uint lanev = 0u;
            __local const uint *tc = cells + t * TILE_H * TILE_W;
            for (int i = 0; i < LANE_CELLS; ++i)
                lanev = rotate(lanev * 0x9E3779B1u + tc[lid * LANE_CELLS + i], 13u);
            message[lid] = lanev;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0 && tile >= first_tile && tile < last_tile) {
            uint cv[8], mw[16];
            d_b3_key_words_g(key, cv);
            for (int i = 0; i < 16; ++i) mw[i] = message[i];
            d_b3_compress_words(cv, mw, 64u, 0ul,
                                D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
            if (f8_wins(cv, target)) {
                uint slot = atomic_inc(found);
                if (slot < capacity) {
                    hits[slot].row = (row0 / TILE_H + t) * TILE_H;
                    hits[slot].col = colt * TILE_W;
                    for (int i = 0; i < 8; ++i) d_b3_store32_g(hits[slot].hash + 4 * i, cv[i]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
