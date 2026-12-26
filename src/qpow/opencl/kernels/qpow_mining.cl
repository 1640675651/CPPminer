/* Quantus QPoW: Poseidon2 over Goldilocks (p = 2^64 - 2^32 + 1, width 12), one nonce per
 * work-item.
 *
 * A launch covers consecutive positions t of one nonce line (qpow/nonce_line.hpp), along which
 * only lanes 0 and 4 change after the first linear layer. The host folds the midstate, the line
 * base, that layer and the other ten S-boxes of the first round into 14 constants; the kernel
 * runs two S-boxes, then the rest of both permutations. After the last S-box layer only the
 * first output element is computed: it
 * holds the first 8 hash bytes. A nonce whose first 8 bytes are <= the target's becomes a
 * candidate; the host re-hashes every candidate with the reference code before reporting it.
 *
 * Field elements are any 64-bit value (not necessarily < p); all arithmetic is mod p.
 *
 * Build options:
 *   -DQV_MUL=1|2|3   64x64 -> 128 product: 1 = ulong mul + mul_hi, 2 = four 32x32 products
 *                    with explicit carries, 3 = carry-free chain of 32x32 + 64 multiply-adds
 *                    (maps to one mad_u64_u32 each on AMD GCN5+/RDNA)
 *   -DQV_RED=1|2|3   128 -> 64 reduction: 1 = single carry fold (exact except a ~2^-64 corner),
 *                    2 = signed form with shift-derived borrows (exact; best on Intel Xe-HPG),
 *                    3 = form 1 in gfx12 inline assembly around one carry-out multiply-add
 *                    (AMD RDNA4, with -DQV_GFX12 from the host; elsewhere it builds as form 1)
 *   -DQV_EXT22=0|1   linear layers in lazy 96-bit sums, or in carry-free 22-bit limbs (default;
 *                    0 on gfx12)
 *   -DQV_OVF=0|1     carry detection by compare or by __builtin_add_overflow (default 1 where
 *                    the compiler has the builtin: +3-4% on Intel and NVIDIA, same on AMD)
 *   -DQV_WRED_FAST=0|1  exact lazy-sum reduction, or skip its ~t/2^32 carry fold (default 1)
 *   -DQV_NPW=N       hash N consecutive nonces per work-item in lockstep (default 1; the host
 *                    passes 2 on gfx12, reads N from CP_QPOW_OCL_OPTS and launches 1/N of the
 *                    work-items)
 *   -DQV_GFX10       gfx10 (AMD RDNA1/2) inline-assembly multiply, square and multiply-add blocks
 *                    (measured on an RX 6700 XT, gfx1031: 129.1 vs 81.2 MH/s). The blocks
 *                    replace the product and its reduction, so QV_MUL, QV_RED and
 *                    QV_GFMA_CHAIN no longer matter; QV_EXT22 then defaults to 0. Wave32 only.
 *                    The host probes it as variant mul=4 on gfx10* devices. Not for gfx11: its
 *                    v_mad_u64_u32 must not have a destination that overlaps a source
 *   -DQV_TEST        also build the field-op test kernel
 */

#ifndef QV_MUL
#define QV_MUL 3
#endif

#define EPS 0xFFFFFFFFUL

/* r = a + b, returns the carry out of bit 63. With -DQV_OVF=1 through the compiler's
 * add-with-overflow builtin (lets the backend reuse the add's own carry), else by compare. */
#ifndef QV_OVF
#if defined(__has_builtin)
#if defined(__AMDGCN__) && __has_builtin(__builtin_addc)
/* gfx1201: 11% fewer VALU instructions in qpow_scan than form 1 (no 64-bit compares) */
#define QV_OVF 2
#elif __has_builtin(__builtin_add_overflow)
#define QV_OVF 1
#endif
#endif
#endif
#ifndef QV_OVF
#define QV_OVF 0
#endif
#if QV_OVF == 2
/* Two chained 32-bit add-with-carry: AMDGPU maps them onto v_add_co_u32 + v_add_co_ci_u32 and can
 * feed the final carry straight into the next add, where the 64-bit uaddo was expanded to the add
 * plus a 64-bit compare and a cndmask. */
uint addc64(ulong* r, ulong a, ulong b)
{
    uint c0, c1;
    const uint lo = __builtin_addc((uint)a, (uint)b, 0u, &c0);
    const uint hi = __builtin_addc((uint)(a >> 32), (uint)(b >> 32), c0, &c1);
    *r = ((ulong)hi << 32) | lo;
    return c1;
}
#define ADDC(r, a, b) addc64(&(r), (ulong)(a), (ulong)(b))
#elif QV_OVF
#define ADDC(r, a, b) ((uint)__builtin_add_overflow((ulong)(a), (ulong)(b), &(r)))
#else
#define ADDC(r, a, b) ((r) = (ulong)(a) + (ulong)(b), (uint)((r) < (ulong)(b)))
#endif

/* ------------------------------------------------------------------ constants */

__constant ulong RC_INITIAL[4][12] = {
    {0xc002e770975b1607UL, 0xbca51a8dfe14593aUL, 0x72938dfbe774f7f9UL, 0xe4f2fe29e03234acUL,
     0xd5e0ba2f541b6449UL, 0xec33b868f3cc46c1UL, 0x486dcb55419d475aUL, 0x6c1cb2a358cc24f1UL,
     0xe3f30d509a1436bbUL, 0xd9a64f068dca7c29UL, 0xe59b3f57aabba1aeUL, 0x2a3dd4505b478fdcUL},
    {0xada1f8dc7676ed25UL, 0x2711aa8b5509d516UL, 0x4ae6acd0c9c92897UL, 0x56eb3d6b5256d67aUL,
     0x1f7a9d55923bf51eUL, 0x3600427d397a7f68UL, 0xe5076df75b72c3d0UL, 0xfcd59aa12c6090adUL,
     0xcd895e8c68b57a9eUL, 0x41df7ef9d730ae3eUL, 0xee3e2b889abe977dUL, 0xd29bb7edbeb9c405UL},
    {0x7d5c08eef608e382UL, 0x89ae889caaf0802cUL, 0xb35a8e976d2af617UL, 0xdb14234eafaf5173UL,
     0x78f04462d48b1c98UL, 0x265293b0e47ce88aUL, 0x999a649b69b9d32fUL, 0x64b0a186698e01d3UL,
     0xee0b22d0dfae8bb8UL, 0x4fd53e50ca04a7eeUL, 0x5762bfe181f25047UL, 0xf51593e2beb5e3bdUL},
    {0x1e5e2b5760e32477UL, 0x622462a1f9aaaeedUL, 0xaa284b3ecdb222aeUL, 0x63c8e72f542bf3fcUL,
     0x3ba588cacb43b5e0UL, 0x23eda6f3c99150ddUL, 0xaad3bea4baac9a5aUL, 0xe9da8d699b94184aUL,
     0xcdb13f4cd93e024cUL, 0x902cbd0956f655e3UL, 0x5b4e40ffc759532fUL, 0xde795c20a2357af7UL}};

__constant ulong RC_TERMINAL[4][12] = {
    {0x7b72c539e0ea4c6eUL, 0x144573dae2ce9976UL, 0x802028b68f35fc88UL, 0x6d36c5022c4fe7c2UL,
     0xa205d0ffa9b9def3UL, 0xf6e7e38b1ea6ba2fUL, 0x34f7909ae5258d64UL, 0xb0464d9d77b97fcaUL,
     0x64ddb9d5de7e00a6UL, 0x0ed0d75c27975d97UL, 0x1cbb36f11127338bUL, 0x6673e505cfd0b6baUL},
    {0x605f902830872e01UL, 0x3fd5eb927e95fe4fUL, 0xe81025b5a24c69cdUL, 0xf7d0ce75de23f74eUL,
     0xf39942b6a8585089UL, 0x6d808a08f7b71df6UL, 0xf8806b6588f49a8bUL, 0x57df2d8c2a32107aUL,
     0x16e7c2074d654a2dUL, 0x213de241fcf33835UL, 0xb0f2b8905a0976f6UL, 0xd8e3cf2bbd355417UL},
    {0xe498691679d9330fUL, 0x763b45d2a3821b28UL, 0x0908bf65eb0a1f0dUL, 0x7691eb2d194b24f4UL,
     0x0e43551233ae13b2UL, 0x93c393dbfc2fe76fUL, 0x98f607485d48cdeaUL, 0xe3d95f30309819c0UL,
     0x1ef581a93eaf6acfUL, 0x0b24c1b7a030fca4UL, 0x624370be5670b327UL, 0x5f1e28615a11e486UL},
    {0xfe04051f909e042bUL, 0x7257e5b147fd3803UL, 0xe6ae134bb82f2e78UL, 0x5711fd5cf4784511UL,
     0xf83a42660c08c0bcUL, 0x2cd8c96d9a3ce855UL, 0x7d2ffb1bb0e17271UL, 0x85ae1528caea3811UL,
     0x52a345d5c7adb0b8UL, 0x504c4c51f3faee94UL, 0xbce34a649cfccaf9UL, 0xe0a3389266fb6dc9UL}};

/* RC_INTERNAL[r + 1] for internal round r (the last one adds nothing). */
__constant ulong RC_INTERNAL_NEXT[22] = {
    0xd1d2bf082f60d4f0UL, 0x69a377a79f9ad206UL, 0xa9d06906a3858e24UL, 0x295275001eede5b5UL,
    0x5874e441117bd746UL, 0x8a084bbba8ed86ccUL, 0x3defd7645cde6425UL, 0x3998cfe6871cc137UL,
    0x3e52ef8bca48314aUL, 0x964a209f85dc9eccUL, 0x3fcc9ee82cc4577eUL, 0x8e79b4a5d0096d6dUL,
    0x8492362ad2392556UL, 0xee72f470262574d6UL, 0x1e0e18496da2444aUL, 0x0f3a74bf215eaac6UL,
    0x1b061b76a1c0ded3UL, 0x192c42d86803d7a6UL, 0xf6d49ff997ae0260UL, 0x3ec372e7a0fa3786UL,
    0x5538cdf4f23445d3UL, 0x0UL};

/* Rows added after a linear layer that has no full-round constants of its own: RC_INTERNAL[0]
 * on lane 0 before the internal rounds, and the second absorb's +1/+1 between permutations. */
__constant ulong ROW_RCI0[12] = {0x97f7798a784ad863UL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
__constant ulong ROW_ONES[12] = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

__constant ulong MDS_DIAG[12] = {
    0xc3b6c08e23ba9300UL, 0xd84b5de94a324fb6UL, 0x0d0c371c5b35b84fUL, 0x7964f570e7188037UL,
    0x5daf18bbd996604bUL, 0x6743bc47b9595257UL, 0x5528b9362c59bb70UL, 0xac45e25b7127b68bUL,
    0xa2077d7dfbb606b5UL, 0xf3faac6faee378aeUL, 0x0c6388b51545e883UL, 0xd27dbb6944917b60UL};

/* ------------------------------------------------------------------ field arithmetic */

/* a*b as 128 bits */
void mul128(ulong a, ulong b, ulong* lo, ulong* hi)
{
#if QV_MUL == 1
    *lo = a * b;
    *hi = mul_hi(a, b);
#elif QV_MUL == 2
    uint a0 = (uint)a, a1 = (uint)(a >> 32), b0 = (uint)b, b1 = (uint)(b >> 32);
    ulong p = (ulong)a0 * b0, q = (ulong)a1 * b1;
    ulong m1 = (ulong)a0 * b1, m2 = (ulong)a1 * b0;
    ulong m, l;
    uint mc = ADDC(m, m1, m2);
    uint lc = ADDC(l, p, m << 32);
    *lo = l;
    *hi = q + (m >> 32) + ((ulong)mc << 32) + lc;
#else
    /* Every step fits 64 bits: (2^32 - 1)^2 + 2 * (2^32 - 1) = 2^64 - 1. */
    uint a0 = (uint)a, a1 = (uint)(a >> 32), b0 = (uint)b, b1 = (uint)(b >> 32);
    ulong p0 = (ulong)a0 * b0;
    ulong m = (ulong)a1 * b0 + (p0 >> 32);
    ulong m2 = (ulong)a0 * b1 + (uint)m;
    *hi = (ulong)a1 * b1 + (m >> 32) + (m2 >> 32);
    *lo = (p0 & EPS) | (m2 << 32);
#endif
}

/* a^2 as 128 bits from three 32x32 products */
void sqr128(ulong a, ulong* lo, ulong* hi)
{
#if QV_MUL == 1
    *lo = a * a;
    *hi = mul_hi(a, a);
#else
    uint a0 = (uint)a, a1 = (uint)(a >> 32);
    ulong p = (ulong)a0 * a0, q = (ulong)a1 * a1, t = (ulong)a0 * a1;
    /* p + 2t * 2^32 + q * 2^64 */
    ulong l;
    uint lc = ADDC(l, p, t << 33);
    *lo = l;
    *hi = q + (t >> 31) + lc;
#endif
}

/* 128 -> 64 bits mod p. V = lo + r2*2^64 + r3*2^96 = lo + r2*EPS - r3. t = lo + r2*EPS with
 * carry c; on a carry 2^64 = EPS turns -r3 into EPS - r3 = c*2^32 - (r3 + c), which cannot
 * overflow. Exact except when r2 == 0 and lo < r3 without a carry (probability ~2^-64 for
 * hash data); a miss there only affects the candidate filter, and candidates are re-hashed on
 * the host. Needs r3 <= 2^32 - 2: true for any product, and for a*b + w with b below the
 * internal diagonal's 0xF3FB... */
#ifndef QV_RED
#define QV_RED 1
#endif
/* QV_GFX12: set by the host for gfx12xx devices (ROCm OpenCL defines no per-target macro). */
#if QV_RED == 3 && defined(QV_GFX12)
#define QV_RED_ASM 1
/* Single gfx12 instructions. A carry is an SGPR lane mask; each reader of one first waits for
 * outstanding VALU SGPR writes (s_wait_alu va_sdst(0)), as the compiler does for its own carries.
 * On an R9700 a 32-bit carry op issues in ~1.7 cycles, a 64-bit shift in ~1.75, v_cndmask and
 * other 32-bit ops in 1 and v_mad_co_u64_u32 in ~3.6 (wave32, 16 waves per SIMD). */
ulong qv_mad_eps_co(uint a, ulong c, uint* co) /* a * 0xFFFFFFFF + c, carry mask out */
{
    ulong r;
    uint k;
    __asm__("v_mad_co_u64_u32 %0, %1, %2, -1, %3" : "=v"(r), "=s"(k) : "v"(a), "v"(c));
    *co = k;
    return r;
}
uint qv_add_ci(uint a, uint b, uint ci) /* a + b + carry */
{
    uint r;
    __asm__("s_wait_alu 0xf1ff\n\tv_add_co_ci_u32_e64 %0, null, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "s"(ci));
    return r;
}
uint qv_sel_ci(uint ci, uint x) /* carry ? x : 0 */
{
    uint r;
    __asm__("s_wait_alu 0xf1ff\n\tv_cndmask_b32_e64 %0, 0, %1, %2" : "=v"(r) : "v"(x), "s"(ci));
    return r;
}
uint qv_sub_co(uint a, uint b, uint* co)
{
    uint r, k;
    __asm__("v_sub_co_u32 %0, %1, %2, %3" : "=v"(r), "=s"(k) : "v"(a), "v"(b));
    *co = k;
    return r;
}
uint qv_sub_ci(uint a, uint b, uint ci) /* a - b - borrow */
{
    uint r;
    __asm__("s_wait_alu 0xf1ff\n\tv_sub_co_ci_u32_e64 %0, null, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "s"(ci));
    return r;
}
#endif

ulong red128(ulong lo, ulong hi)
{
    const uint r2 = (uint)hi, r3 = (uint)(hi >> 32);
#if defined(QV_RED_ASM)
    /* Form 1 with {c, t} = r2 * EPS + lo from one multiply-add (the compiler builds r2 * EPS with
     * one and adds lo with two more carry ops), then V = t + c*2^32 - (r3 + c) = t - w with
     * w = {r3 + c, c ? 2^32 - 1 : 0} as 64 bits. ~20% fewer cycles per gmul on an R9700. */
    uint c, b;
    const ulong t = qv_mad_eps_co(r2, lo, &c);
    const uint wl = qv_add_ci(r3, 0u, c);
    const uint wh = qv_sel_ci(c, 0xFFFFFFFFu);
    const uint rl = qv_sub_co((uint)t, wl, &b);
    const uint rh = qv_sub_ci((uint)(t >> 32), wh, b);
    return ((ulong)rh << 32) | rl;
#elif QV_RED == 2
    /* Signed form, exact: V = (l0 - r2 - r3) + (l1 + r2) * 2^32 lies in (-2^33, 2^65). The
     * borrows and carries come from arithmetic shifts, so no carry-out test is needed; the
     * top word v2 in {-1, 0, 1} folds back as v2 * EPS without a second overflow. */
    const long d0 = (long)(uint)lo - (long)r2 - (long)r3;
    const long d1 = (long)(uint)(lo >> 32) + (long)r2 + (d0 >> 32);
    const long v2 = d1 >> 32;
    const ulong z = ((ulong)(uint)d1 << 32) | (uint)d0;
    return z + ((ulong)v2 << 32) - (ulong)v2;
#else
    ulong t;
    const uint c = ADDC(t, lo, ((ulong)r2 << 32) - r2);
    return t + ((ulong)c << 32) - (ulong)(r3 + c);
#endif
}

#if defined(QV_GFX10)
/* gfx10 (RDNA1/2) blocks, scratch registers v90..v99, carries in vcc, s20, s21.
 * Timing facts measured on an RX 6700 XT (gfx1031): v_mad_u64_u32 takes 4 lane-cycles and every
 * other instruction here 1. The carry-out and the high word of a v_mad_u64_u32 reach a later
 * instruction about 4 cycles late, unless that instruction is a v_mad_u64_u32 accumulating in
 * place (dst == addend). A 64-bit addend whose high register was written by the previous
 * instruction costs ~2.6 cycles. Add/sub carry chains have no such delay.
 * Product, words x0..x3 of a*b:
 *   K = a0*b1; K += a1*b0 (in place, carry cK)       weight 2^32, cK weight 2^96
 *   P = a0*b0; H = a1*b1                             nothing waits for these two
 *   x0 = P0; x1 = K0 + P1; x2 = H0 + K1 + c; x3 = H1 + c' + cK
 * Reduction, V = (x0 - x2 - x3) + (x1 + x2) * 2^32 mod p, from add/sub chains only:
 *   S = x2 + H1 + c' (carry c1); T = x1 - c1; Y0 = x0 - S - cK (borrow b); T -= b;
 *   Y1 = T + x2 (carry k); result = {Y0 - k, Y1 + k}   (2^64 = 2^32 - 1 mod p)
 * The three ignored borrows/carries (T below 0, Y0 below 0 after k) each need a zero word, about
 * 2^-32 per multiplication: the same order as QV_WRED_FAST's misses; candidates are re-hashed
 * on the host. */
#define QV_CLOB "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "vcc", "s20", "s21"
#define QV_RED3(o0, o1) \
    "v_add_co_u32 v95, vcc_lo, v93, v91\n\t" \
    "v_add_co_ci_u32_e32 v96, vcc_lo, v98, v94, vcc_lo\n\t" \
    "v_add_co_ci_u32_e32 v91, vcc_lo, v96, v99, vcc_lo\n\t" \
    "v_subrev_co_ci_u32_e32 v95, vcc_lo, 0, v95, vcc_lo\n\t" \
    "v_sub_co_ci_u32_e64 v90, vcc_lo, v90, v91, s20\n\t" \
    "v_subrev_co_ci_u32_e32 v95, vcc_lo, 0, v95, vcc_lo\n\t" \
    "v_add_co_u32 v95, vcc_lo, v95, v96\n\t" \
    "v_sub_co_ci_u32_e64 " o0 ", null, v90, 0, vcc_lo\n\t" \
    "v_add_co_ci_u32_e64 " o1 ", null, v95, 0, vcc_lo"
ulong gmul(ulong a, ulong b)
{
    uint r0, r1;
    __asm__("v_mad_u64_u32 v[93:94], null, %2, %5, 0\n\t"
            "v_mad_u64_u32 v[93:94], s20, %3, %4, v[93:94]\n\t"
            "v_mad_u64_u32 v[90:91], null, %2, %4, 0\n\t"
            "v_mad_u64_u32 v[98:99], null, %3, %5, 0\n\t"
            QV_RED3("%0", "%1")
            : "=v"(r0), "=v"(r1)
            : "v"((uint)a), "v"((uint)(a >> 32)), "v"((uint)b), "v"((uint)(b >> 32))
            : QV_CLOB);
    return ((ulong)r1 << 32) | r0;
}
/* Square: one cross product, doubled by an add pair (2 cycles instead of a second multiply). */
ulong gsqr(ulong a)
{
    uint r0, r1;
    __asm__("v_mad_u64_u32 v[93:94], null, %2, %3, 0\n\t"
            "v_mad_u64_u32 v[90:91], null, %2, %2, 0\n\t"
            "v_add_co_u32_e64 v93, s20, v93, v93\n\t"
            "v_add_co_ci_u32_e64 v94, s20, v94, v94, s20\n\t"
            "v_mad_u64_u32 v[98:99], null, %3, %3, 0\n\t"
            QV_RED3("%0", "%1")
            : "=v"(r0), "=v"(r1)
            : "v"((uint)a), "v"((uint)(a >> 32))
            : QV_CLOB);
    return ((ulong)r1 << 32) | r0;
}
#else
ulong gmul(ulong a, ulong b) { ulong l, h; mul128(a, b, &l, &h); return red128(l, h); }
/* QV_SQR_MUL=1: square through the four-product chain instead (R9700 with QV_RED=3: 1% slower). */
#ifndef QV_SQR_MUL
#define QV_SQR_MUL 0
#endif
#if QV_SQR_MUL
ulong gsqr(ulong a) { return gmul(a, a); }
#else
ulong gsqr(ulong a) { ulong l, h; sqr128(a, &l, &h); return red128(l, h); }
#endif
#endif /* QV_GFX10 */

/* Lazy sum for the linear layers: value = v + t * 2^64. */
typedef struct { ulong v; uint t; } W;

W w2(ulong a, ulong b) { W r; r.t = ADDC(r.v, a, b); return r; }
W wadd(W a, W b) { W r; r.t = a.t + b.t + ADDC(r.v, a.v, b.v); return r; }
W wadd64(W a, ulong b) { W r; r.t = a.t + ADDC(r.v, a.v, b); return r; }

/* v + t*EPS with small t: one carry at most, after which the sum is < 2^37, so +EPS is safe.
 * QV_WRED_FAST (default) skips that fold: the carry fires with probability about t / 2^32 per
 * call, i.e. a couple of hashes in a million come out wrong, which only matters if one of them
 * was a share; every candidate is re-hashed on the host. */
#ifndef QV_WRED_FAST
#define QV_WRED_FAST 1
#endif
ulong wred(W a)
{
#if QV_WRED_FAST
    return a.v + ((ulong)a.t << 32) - a.t;
#else
    ulong s;
    uint c = ADDC(s, a.v, ((ulong)a.t << 32) - a.t);
    return s + (c ? EPS : 0UL);
#endif
}

ulong gadd(ulong a, ulong b) { return wred(w2(a, b)); }

ulong canon(ulong a) { return a >= 0xFFFFFFFF00000001UL ? a - 0xFFFFFFFF00000001UL : a; }

/* a*b + w with w a lazy sum, reduced once.
 * QV_GFMA_CHAIN=1 (with QV_MUL=3): w rides in the 32x32+64 multiply-add chain instead of a
 * separate 128-bit add. Bounds, with every 32-bit word <= 2^32-1:
 *   p0 = a0*b0 + w.lo                               < 2^64
 *   m  = a1*b0 + (p0>>32 + w.hi)  <= (2^32-1)^2 + 2(2^32-1) = 2^64-1
 *   m2 = a0*b1 + (uint)m                            < 2^64
 *   hi = a1*b1 + m>>32 + m2>>32 + t                 (a*b + w < 2^128 for the diagonal b)
 * so every step maps onto one v_mad_u64_u32 with its 64-bit addend and no carry-out tests. */
#ifndef QV_GFMA_CHAIN
#define QV_GFMA_CHAIN 1
#endif
ulong gfma_w(ulong a, ulong b, W w)
{
#if defined(QV_GFX10)
    /* a*b + w with w = w0 + w1 * 2^32 + w.t * 2^64: w0 is P's addend and {w1, w.t} is K's first
     * addend, so neither can overflow: P = a0*b0 + w0 < 2^64, and K = a0*b1 + w1 + w.t * 2^32
     * < 2^64 while b1 <= 2^32 - w.t - 2 (the largest diagonal high word is 0xf3faac6f). The
     * compiler builds the two pairs once for the lanes that share w. P sits between the two K
     * multiplies, so the second one accumulates onto a finished result. */
    uint r0, r1;
    const ulong wp = (ulong)(uint)w.v;
    const ulong wk = (w.v >> 32) | ((ulong)w.t << 32);
    __asm__("v_mad_u64_u32 v[93:94], null, %2, %5, %7\n\t"
            "v_mad_u64_u32 v[90:91], null, %2, %4, %6\n\t"
            "v_mad_u64_u32 v[93:94], s20, %3, %4, v[93:94]\n\t"
            "v_mad_u64_u32 v[98:99], null, %3, %5, 0\n\t"
            QV_RED3("%0", "%1")
            : "=v"(r0), "=v"(r1)
            : "v"((uint)a), "v"((uint)(a >> 32)), "v"((uint)b), "v"((uint)(b >> 32)), "v"(wp), "v"(wk)
            : QV_CLOB);
    return ((ulong)r1 << 32) | r0;
#elif QV_GFMA_CHAIN && QV_MUL == 3
    const uint a0 = (uint)a, a1 = (uint)(a >> 32), b0 = (uint)b, b1 = (uint)(b >> 32);
    const ulong p0 = (ulong)a0 * b0 + (uint)w.v;
    const ulong m = (ulong)a1 * b0 + ((p0 >> 32) + (w.v >> 32));
    const ulong m2 = (ulong)a0 * b1 + (uint)m;
    const ulong hi = (ulong)a1 * b1 + ((m >> 32) + (m2 >> 32) + (ulong)w.t);
    const ulong lo = (p0 & EPS) | (m2 << 32);
    return red128(lo, hi);
#else
    ulong lo, hi;
    mul128(a, b, &lo, &hi);
    ulong l2;
    hi += (ulong)w.t + ADDC(l2, lo, w.v);
    return red128(l2, hi);
#endif
}

ulong sbox(ulong x)
{
    ulong x2 = gsqr(x);
    ulong x3 = gmul(x2, x);
    ulong x4 = gsqr(x2);
    return gmul(x3, x4);
}


#if defined(QV_GFX10)
/* v7 blocks (generated by make_v7.py from qv7.py; verified on integers by test_qv7.py).
 * Chained multiply-adds: every product takes the previous product's high word as its addend, so the four
 * words w0..w3 of the 128-bit value come straight out of the chain, and one carry (weight 2^96 = -1)
 * goes into the fold as a borrow:
 *   square:   x0^2 | x0*(2*x1) + high, the carry of 2*x1 entering as cndmask(x0) in the addend | x1^2 + high
 *   multiply: a0*b0 | a1*b0 + high | a0*b1 + that (carry) | a1*b1 + high
 *   fold:     r0 = w0 - w2 - carry (borrow bA); r1 = w1 + w2 (carry c); r0 -= w3 + c (borrow bC);
 *             r1 += c; r1 -= bA; r1 -= bC          (2^64 = 2^32 - 1 and 2^96 = -1 mod p)
 * A chained block alone waits about 3 cycles at every link on gfx1031. The same instructions emitted
 * stage by stage over two or more independent lanes run at 4 cycles per multiply-add and 1 per other
 * instruction (measured in test loops: about 20 / 23 cycles per square / multiply against 24.3 / 26.4 for the blocks above).
 * Scratch: 17 VGPRs per lane from v48 and 4 SGPRs per lane from s20 (never s32..s34, the stack, frame and
 * base pointers, and nothing from v128 up); two words per lane hold zero.
 * The fold misses only when a word is exactly zero (about 2^-32 per multiplication).
 * Every instruction here is a vector instruction; none writes the scalar condition flag. */
/* x_i = x_i^7 for 2 lanes: 28 multiply-adds + 60 other instructions, emitted stage by stage. */
void sbox2(ulong* x0, ulong* x1)
{
    uint o0_0, o0_1, o1_0, o1_1;
    __asm__(
            "v_mov_b32_e32 v55, 0\n\t"
            "v_mov_b32_e32 v60, 0\n\t"
            "v_mov_b32_e32 v72, 0\n\t"
            "v_mov_b32_e32 v77, 0\n\t"
            "v_add_co_u32_e64 v51, s20, %5, %5\n\t"
            "v_add_co_u32_e64 v68, s24, %7, %7\n\t"
            "v_mad_u64_u32 v[48:49], null, %4, %4, 0\n\t"
            "v_mad_u64_u32 v[65:66], null, %6, %6, 0\n\t"
            "v_cndmask_b32_e64 v50, 0, %4, s20\n\t"
            "v_cndmask_b32_e64 v67, 0, %6, s24\n\t"
            "v_mad_u64_u32 v[53:54], s21, %4, v51, v[49:50]\n\t"
            "v_mad_u64_u32 v[70:71], s25, %6, v68, v[66:67]\n\t"
            "v_mad_u64_u32 v[56:57], null, %5, %5, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, %7, %7, v[71:72]\n\t"
            "v_sub_co_ci_u32_e64 v61, s20, v48, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v78, s24, v65, v73, s25\n\t"
            "v_add_co_u32_e64 v62, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v79, s26, v70, v73\n\t"
            "v_sub_co_ci_u32_e64 v61, s23, v61, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v78, s27, v78, v74, s26\n\t"
            "v_add_co_ci_u32_e64 v62, s22, v62, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v79, s26, v79, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 v62, s20, v62, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v79, s24, v79, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v62, s23, v62, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v79, s27, v79, 0, s27\n\t"
            "v_add_co_u32_e64 v51, s20, v62, v62\n\t"
            "v_add_co_u32_e64 v68, s24, v79, v79\n\t"
            "v_mad_u64_u32 v[48:49], null, v61, v61, 0\n\t"
            "v_mad_u64_u32 v[65:66], null, v78, v78, 0\n\t"
            "v_cndmask_b32_e64 v50, 0, v61, s20\n\t"
            "v_cndmask_b32_e64 v67, 0, v78, s24\n\t"
            "v_mad_u64_u32 v[53:54], s21, v61, v51, v[49:50]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v78, v68, v[66:67]\n\t"
            "v_mad_u64_u32 v[56:57], null, v62, v62, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v79, v79, v[71:72]\n\t"
            "v_sub_co_ci_u32_e64 v63, s20, v48, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v80, s24, v65, v73, s25\n\t"
            "v_add_co_u32_e64 v64, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v81, s26, v70, v73\n\t"
            "v_sub_co_ci_u32_e64 v63, s23, v63, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v80, s27, v80, v74, s26\n\t"
            "v_add_co_ci_u32_e64 v64, s22, v64, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v81, s26, v81, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 v64, s20, v64, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v81, s24, v81, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v64, s23, v64, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v81, s27, v81, 0, s27\n\t"
            "v_mad_u64_u32 v[58:59], null, v61, %4, 0\n\t"
            "v_mad_u64_u32 v[75:76], null, v78, %6, 0\n\t"
            "v_mad_u64_u32 v[51:52], null, v62, %4, v[59:60]\n\t"
            "v_mad_u64_u32 v[68:69], null, v79, %6, v[76:77]\n\t"
            "v_mad_u64_u32 v[53:54], s21, v61, %5, v[51:52]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v78, %7, v[68:69]\n\t"
            "v_mad_u64_u32 v[56:57], null, v62, %5, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v79, %7, v[71:72]\n\t"
            "v_sub_co_ci_u32_e64 v61, s20, v58, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v78, s24, v75, v73, s25\n\t"
            "v_add_co_u32_e64 v62, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v79, s26, v70, v73\n\t"
            "v_sub_co_ci_u32_e64 v61, s23, v61, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v78, s27, v78, v74, s26\n\t"
            "v_add_co_ci_u32_e64 v62, s22, v62, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v79, s26, v79, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 v62, s20, v62, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v79, s24, v79, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v62, s23, v62, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v79, s27, v79, 0, s27\n\t"
            "v_mad_u64_u32 v[58:59], null, v63, v61, 0\n\t"
            "v_mad_u64_u32 v[75:76], null, v80, v78, 0\n\t"
            "v_mad_u64_u32 v[51:52], null, v64, v61, v[59:60]\n\t"
            "v_mad_u64_u32 v[68:69], null, v81, v78, v[76:77]\n\t"
            "v_mad_u64_u32 v[53:54], s21, v63, v62, v[51:52]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v80, v79, v[68:69]\n\t"
            "v_mad_u64_u32 v[56:57], null, v64, v62, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v81, v79, v[71:72]\n\t"
            "v_sub_co_ci_u32_e64 %0, s20, v58, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %2, s24, v75, v73, s25\n\t"
            "v_add_co_u32_e64 %1, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %3, s26, v70, v73\n\t"
            "v_sub_co_ci_u32_e64 %0, s23, %0, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %2, s27, %2, v74, s26\n\t"
            "v_add_co_ci_u32_e64 %1, s22, %1, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %3, s26, %3, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %1, s20, %1, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %3, s24, %3, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %1, s23, %1, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %3, s27, %3, 0, s27"
            : "=&v"(o0_0), "=&v"(o0_1), "=&v"(o1_0), "=&v"(o1_1)
            : "v"((uint)*x0), "v"((uint)(*x0 >> 32)), "v"((uint)*x1), "v"((uint)(*x1 >> 32))
            : "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27");
    *x0 = ((ulong)o0_1 << 32) | o0_0; *x1 = ((ulong)o1_1 << 32) | o1_0;
}

/* x_i = x_i^7 for 4 lanes: 56 multiply-adds + 120 other instructions, emitted stage by stage. */
void sbox4(ulong* x0, ulong* x1, ulong* x2, ulong* x3)
{
    uint o0_0, o0_1, o1_0, o1_1, o2_0, o2_1, o3_0, o3_1;
    __asm__(
            "v_mov_b32_e32 v55, 0\n\t"
            "v_mov_b32_e32 v60, 0\n\t"
            "v_mov_b32_e32 v72, 0\n\t"
            "v_mov_b32_e32 v77, 0\n\t"
            "v_mov_b32_e32 v89, 0\n\t"
            "v_mov_b32_e32 v94, 0\n\t"
            "v_mov_b32_e32 v106, 0\n\t"
            "v_mov_b32_e32 v111, 0\n\t"
            "v_add_co_u32_e64 v51, s20, %9, %9\n\t"
            "v_add_co_u32_e64 v68, s24, %11, %11\n\t"
            "v_add_co_u32_e64 v85, s28, %13, %13\n\t"
            "v_add_co_u32_e64 v102, s35, %15, %15\n\t"
            "v_mad_u64_u32 v[48:49], null, %8, %8, 0\n\t"
            "v_mad_u64_u32 v[65:66], null, %10, %10, 0\n\t"
            "v_mad_u64_u32 v[82:83], null, %12, %12, 0\n\t"
            "v_mad_u64_u32 v[99:100], null, %14, %14, 0\n\t"
            "v_cndmask_b32_e64 v50, 0, %8, s20\n\t"
            "v_cndmask_b32_e64 v67, 0, %10, s24\n\t"
            "v_cndmask_b32_e64 v84, 0, %12, s28\n\t"
            "v_cndmask_b32_e64 v101, 0, %14, s35\n\t"
            "v_mad_u64_u32 v[53:54], s21, %8, v51, v[49:50]\n\t"
            "v_mad_u64_u32 v[70:71], s25, %10, v68, v[66:67]\n\t"
            "v_mad_u64_u32 v[87:88], s29, %12, v85, v[83:84]\n\t"
            "v_mad_u64_u32 v[104:105], s36, %14, v102, v[100:101]\n\t"
            "v_mad_u64_u32 v[56:57], null, %9, %9, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, %11, %11, v[71:72]\n\t"
            "v_mad_u64_u32 v[90:91], null, %13, %13, v[88:89]\n\t"
            "v_mad_u64_u32 v[107:108], null, %15, %15, v[105:106]\n\t"
            "v_sub_co_ci_u32_e64 v61, s20, v48, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v78, s24, v65, v73, s25\n\t"
            "v_sub_co_ci_u32_e64 v95, s28, v82, v90, s29\n\t"
            "v_sub_co_ci_u32_e64 v112, s35, v99, v107, s36\n\t"
            "v_add_co_u32_e64 v62, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v79, s26, v70, v73\n\t"
            "v_add_co_u32_e64 v96, s30, v87, v90\n\t"
            "v_add_co_u32_e64 v113, s37, v104, v107\n\t"
            "v_sub_co_ci_u32_e64 v61, s23, v61, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v78, s27, v78, v74, s26\n\t"
            "v_sub_co_ci_u32_e64 v95, s31, v95, v91, s30\n\t"
            "v_sub_co_ci_u32_e64 v112, s38, v112, v108, s37\n\t"
            "v_add_co_ci_u32_e64 v62, s22, v62, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v79, s26, v79, 0, s26\n\t"
            "v_add_co_ci_u32_e64 v96, s30, v96, 0, s30\n\t"
            "v_add_co_ci_u32_e64 v113, s37, v113, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 v62, s20, v62, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v79, s24, v79, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v96, s28, v96, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 v113, s35, v113, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 v62, s23, v62, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v79, s27, v79, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 v96, s31, v96, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v113, s38, v113, 0, s38\n\t"
            "v_add_co_u32_e64 v51, s20, v62, v62\n\t"
            "v_add_co_u32_e64 v68, s24, v79, v79\n\t"
            "v_add_co_u32_e64 v85, s28, v96, v96\n\t"
            "v_add_co_u32_e64 v102, s35, v113, v113\n\t"
            "v_mad_u64_u32 v[48:49], null, v61, v61, 0\n\t"
            "v_mad_u64_u32 v[65:66], null, v78, v78, 0\n\t"
            "v_mad_u64_u32 v[82:83], null, v95, v95, 0\n\t"
            "v_mad_u64_u32 v[99:100], null, v112, v112, 0\n\t"
            "v_cndmask_b32_e64 v50, 0, v61, s20\n\t"
            "v_cndmask_b32_e64 v67, 0, v78, s24\n\t"
            "v_cndmask_b32_e64 v84, 0, v95, s28\n\t"
            "v_cndmask_b32_e64 v101, 0, v112, s35\n\t"
            "v_mad_u64_u32 v[53:54], s21, v61, v51, v[49:50]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v78, v68, v[66:67]\n\t"
            "v_mad_u64_u32 v[87:88], s29, v95, v85, v[83:84]\n\t"
            "v_mad_u64_u32 v[104:105], s36, v112, v102, v[100:101]\n\t"
            "v_mad_u64_u32 v[56:57], null, v62, v62, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v79, v79, v[71:72]\n\t"
            "v_mad_u64_u32 v[90:91], null, v96, v96, v[88:89]\n\t"
            "v_mad_u64_u32 v[107:108], null, v113, v113, v[105:106]\n\t"
            "v_sub_co_ci_u32_e64 v63, s20, v48, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v80, s24, v65, v73, s25\n\t"
            "v_sub_co_ci_u32_e64 v97, s28, v82, v90, s29\n\t"
            "v_sub_co_ci_u32_e64 v114, s35, v99, v107, s36\n\t"
            "v_add_co_u32_e64 v64, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v81, s26, v70, v73\n\t"
            "v_add_co_u32_e64 v98, s30, v87, v90\n\t"
            "v_add_co_u32_e64 v115, s37, v104, v107\n\t"
            "v_sub_co_ci_u32_e64 v63, s23, v63, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v80, s27, v80, v74, s26\n\t"
            "v_sub_co_ci_u32_e64 v97, s31, v97, v91, s30\n\t"
            "v_sub_co_ci_u32_e64 v114, s38, v114, v108, s37\n\t"
            "v_add_co_ci_u32_e64 v64, s22, v64, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v81, s26, v81, 0, s26\n\t"
            "v_add_co_ci_u32_e64 v98, s30, v98, 0, s30\n\t"
            "v_add_co_ci_u32_e64 v115, s37, v115, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 v64, s20, v64, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v81, s24, v81, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v98, s28, v98, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 v115, s35, v115, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 v64, s23, v64, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v81, s27, v81, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 v98, s31, v98, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v115, s38, v115, 0, s38\n\t"
            "v_mad_u64_u32 v[58:59], null, v61, %8, 0\n\t"
            "v_mad_u64_u32 v[75:76], null, v78, %10, 0\n\t"
            "v_mad_u64_u32 v[92:93], null, v95, %12, 0\n\t"
            "v_mad_u64_u32 v[109:110], null, v112, %14, 0\n\t"
            "v_mad_u64_u32 v[51:52], null, v62, %8, v[59:60]\n\t"
            "v_mad_u64_u32 v[68:69], null, v79, %10, v[76:77]\n\t"
            "v_mad_u64_u32 v[85:86], null, v96, %12, v[93:94]\n\t"
            "v_mad_u64_u32 v[102:103], null, v113, %14, v[110:111]\n\t"
            "v_mad_u64_u32 v[53:54], s21, v61, %9, v[51:52]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v78, %11, v[68:69]\n\t"
            "v_mad_u64_u32 v[87:88], s29, v95, %13, v[85:86]\n\t"
            "v_mad_u64_u32 v[104:105], s36, v112, %15, v[102:103]\n\t"
            "v_mad_u64_u32 v[56:57], null, v62, %9, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v79, %11, v[71:72]\n\t"
            "v_mad_u64_u32 v[90:91], null, v96, %13, v[88:89]\n\t"
            "v_mad_u64_u32 v[107:108], null, v113, %15, v[105:106]\n\t"
            "v_sub_co_ci_u32_e64 v61, s20, v58, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 v78, s24, v75, v73, s25\n\t"
            "v_sub_co_ci_u32_e64 v95, s28, v92, v90, s29\n\t"
            "v_sub_co_ci_u32_e64 v112, s35, v109, v107, s36\n\t"
            "v_add_co_u32_e64 v62, s22, v53, v56\n\t"
            "v_add_co_u32_e64 v79, s26, v70, v73\n\t"
            "v_add_co_u32_e64 v96, s30, v87, v90\n\t"
            "v_add_co_u32_e64 v113, s37, v104, v107\n\t"
            "v_sub_co_ci_u32_e64 v61, s23, v61, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 v78, s27, v78, v74, s26\n\t"
            "v_sub_co_ci_u32_e64 v95, s31, v95, v91, s30\n\t"
            "v_sub_co_ci_u32_e64 v112, s38, v112, v108, s37\n\t"
            "v_add_co_ci_u32_e64 v62, s22, v62, 0, s22\n\t"
            "v_add_co_ci_u32_e64 v79, s26, v79, 0, s26\n\t"
            "v_add_co_ci_u32_e64 v96, s30, v96, 0, s30\n\t"
            "v_add_co_ci_u32_e64 v113, s37, v113, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 v62, s20, v62, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 v79, s24, v79, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v96, s28, v96, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 v113, s35, v113, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 v62, s23, v62, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 v79, s27, v79, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 v96, s31, v96, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v113, s38, v113, 0, s38\n\t"
            "v_mad_u64_u32 v[58:59], null, v63, v61, 0\n\t"
            "v_mad_u64_u32 v[75:76], null, v80, v78, 0\n\t"
            "v_mad_u64_u32 v[92:93], null, v97, v95, 0\n\t"
            "v_mad_u64_u32 v[109:110], null, v114, v112, 0\n\t"
            "v_mad_u64_u32 v[51:52], null, v64, v61, v[59:60]\n\t"
            "v_mad_u64_u32 v[68:69], null, v81, v78, v[76:77]\n\t"
            "v_mad_u64_u32 v[85:86], null, v98, v95, v[93:94]\n\t"
            "v_mad_u64_u32 v[102:103], null, v115, v112, v[110:111]\n\t"
            "v_mad_u64_u32 v[53:54], s21, v63, v62, v[51:52]\n\t"
            "v_mad_u64_u32 v[70:71], s25, v80, v79, v[68:69]\n\t"
            "v_mad_u64_u32 v[87:88], s29, v97, v96, v[85:86]\n\t"
            "v_mad_u64_u32 v[104:105], s36, v114, v113, v[102:103]\n\t"
            "v_mad_u64_u32 v[56:57], null, v64, v62, v[54:55]\n\t"
            "v_mad_u64_u32 v[73:74], null, v81, v79, v[71:72]\n\t"
            "v_mad_u64_u32 v[90:91], null, v98, v96, v[88:89]\n\t"
            "v_mad_u64_u32 v[107:108], null, v115, v113, v[105:106]\n\t"
            "v_sub_co_ci_u32_e64 %0, s20, v58, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %2, s24, v75, v73, s25\n\t"
            "v_sub_co_ci_u32_e64 %4, s28, v92, v90, s29\n\t"
            "v_sub_co_ci_u32_e64 %6, s35, v109, v107, s36\n\t"
            "v_add_co_u32_e64 %1, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %3, s26, v70, v73\n\t"
            "v_add_co_u32_e64 %5, s30, v87, v90\n\t"
            "v_add_co_u32_e64 %7, s37, v104, v107\n\t"
            "v_sub_co_ci_u32_e64 %0, s23, %0, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %2, s27, %2, v74, s26\n\t"
            "v_sub_co_ci_u32_e64 %4, s31, %4, v91, s30\n\t"
            "v_sub_co_ci_u32_e64 %6, s38, %6, v108, s37\n\t"
            "v_add_co_ci_u32_e64 %1, s22, %1, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %3, s26, %3, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %5, s30, %5, 0, s30\n\t"
            "v_add_co_ci_u32_e64 %7, s37, %7, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %1, s20, %1, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %3, s24, %3, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %5, s28, %5, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %7, s35, %7, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %1, s23, %1, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %3, s27, %3, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %5, s31, %5, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 %7, s38, %7, 0, s38"
            : "=&v"(o0_0), "=&v"(o0_1), "=&v"(o1_0), "=&v"(o1_1), "=&v"(o2_0), "=&v"(o2_1), "=&v"(o3_0), "=&v"(o3_1)
            : "v"((uint)*x0), "v"((uint)(*x0 >> 32)), "v"((uint)*x1), "v"((uint)(*x1 >> 32)), "v"((uint)*x2), "v"((uint)(*x2 >> 32)), "v"((uint)*x3), "v"((uint)(*x3 >> 32))
            : "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", "v112", "v113", "v114", "v115", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s35", "s36", "s37", "s38");
    *x0 = ((ulong)o0_1 << 32) | o0_0; *x1 = ((ulong)o1_1 << 32) | o1_0; *x2 = ((ulong)o2_1 << 32) | o2_0; *x3 = ((ulong)o3_1 << 32) | o3_0;
}
#endif /* QV_GFX10 */

/* ------------------------------------------------------------------ permutation */

#ifndef QV_EXT22
#if defined(QV_GFX12) || defined(QV_GFX10)
#define QV_EXT22 0 /* R9700 with QV_RED=3 and QV_NPW=2: 211.3 vs 210.0 MH/s; RX 6700 XT with QV_GFX10: 113.6 vs 109.8 */
#else
#define QV_EXT22 1
#endif
#endif

#if QV_EXT22
/* Linear layers in three carry-free limbs, x = a + b*2^22 + c*2^44 (22/22/20 bits). The
 * coefficients of a layer row sum to at most 28, so a limb stays below 2^27 and plain 32-bit
 * adds never overflow; carries are resolved once per output in l3red. Pays off where 64-bit
 * adds and carry-outs are emulated (Intel Xe-HPG). */
typedef struct { uint a, b, c; } L3;

L3 l3(ulong x)
{
    const uint lo = (uint)x, hi = (uint)(x >> 32);
    L3 r;
    r.a = lo & 0x3FFFFFu;
    r.b = (lo >> 22) | ((hi & 0xFFFu) << 10);
    r.c = hi >> 12;
    return r;
}
L3 l3add(L3 x, L3 y) { L3 r; r.a = x.a + y.a; r.b = x.b + y.b; r.c = x.c + y.c; return r; }

/* limbs + add, reduced to 64 bits */
ulong l3red(L3 y, ulong add)
{
    const ulong v0 = (ulong)y.a + ((ulong)y.b << 22);            /* < 2^50 */
    W w;
    w.t = (y.c >> 20) + ADDC(w.v, v0, (ulong)(y.c & 0xFFFFFu) << 44);
    return wred(wadd64(w, add));
}

void mat4l(L3 x0, L3 x1, L3 x2, L3 x3, L3* y0, L3* y1, L3* y2, L3* y3)
{
    L3 t01 = l3add(x0, x1), t23 = l3add(x2, x3);
    L3 t0123 = l3add(t01, t23);
    L3 t01123 = l3add(t0123, x1);
    L3 t01233 = l3add(t0123, x3);
    *y3 = l3add(t01233, l3add(x0, x0));
    *y1 = l3add(t01123, l3add(x2, x2));
    *y0 = l3add(t01123, t01);
    *y2 = l3add(t01233, t23);
}

/* s = M_ext * s + add, M_ext = circ(2*M4, M4, M4) */
void ext_add(ulong* s, __constant const ulong* add)
{
    L3 x[12], y[12];
    #pragma unroll
    for (int i = 0; i < 12; i++) x[i] = l3(s[i]);
    #pragma unroll
    for (int k = 0; k < 3; k++)
        mat4l(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3], &y[4 * k], &y[4 * k + 1], &y[4 * k + 2], &y[4 * k + 3]);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const L3 sum = l3add(l3add(y[j], y[4 + j]), y[8 + j]);
        #pragma unroll
        for (int k = 0; k < 3; k++) s[4 * k + j] = l3red(l3add(y[4 * k + j], sum), add[4 * k + j]);
    }
}

/* out0 = 2*y00 + y10 + y20 with y_k0 = 2*x0 + 3*x1 + x2 + x3 of chunk k */
ulong out0_of(const ulong* s)
{
    L3 acc = {0, 0, 0};
    const uint coef[12] = {4, 6, 2, 2, 2, 3, 1, 1, 2, 3, 1, 1};
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        const L3 x = l3(s[i]);
        acc.a += coef[i] * x.a; acc.b += coef[i] * x.b; acc.c += coef[i] * x.c;
    }
    return canon(l3red(acc, 0));
}
#else
void mat4(ulong x0, ulong x1, ulong x2, ulong x3, W* y0, W* y1, W* y2, W* y3)
{
    W t01 = w2(x0, x1), t23 = w2(x2, x3);
    W t0123 = wadd(t01, t23);
    W t01123 = wadd64(t0123, x1);
    W t01233 = wadd64(t0123, x3);
    *y3 = wadd(t01233, w2(x0, x0));
    *y1 = wadd(t01123, w2(x2, x2));
    *y0 = wadd(t01123, t01);
    *y2 = wadd(t01233, t23);
}

/* s = M_ext * s + add, M_ext = circ(2*M4, M4, M4) */
void ext_add(ulong* s, __constant const ulong* add)
{
    W y[12];
    #pragma unroll
    for (int k = 0; k < 3; k++)
        mat4(s[4 * k], s[4 * k + 1], s[4 * k + 2], s[4 * k + 3], &y[4 * k], &y[4 * k + 1], &y[4 * k + 2], &y[4 * k + 3]);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        W sum = wadd(wadd(y[j], y[4 + j]), y[8 + j]);
        #pragma unroll
        for (int k = 0; k < 3; k++) s[4 * k + j] = wred(wadd64(wadd(y[4 * k + j], sum), add[4 * k + j]));
    }
}

/* out0 = 2*y00 + y10 + y20 with y_k0 = 2*x0 + 3*x1 + x2 + x3 of chunk k */
ulong out0_of(const ulong* s)
{
    W acc = w2(s[0], s[0]);
    acc = wadd64(acc, s[0]); acc = wadd64(acc, s[0]);
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int m = k == 0 ? 2 : 1;
        for (int rep = 0; rep < m; rep++) {
            acc = wadd64(acc, s[4 * k + 1]); acc = wadd64(acc, s[4 * k + 1]); acc = wadd64(acc, s[4 * k + 1]);
            acc = wadd64(acc, s[4 * k + 2]); acc = wadd64(acc, s[4 * k + 3]);
        }
        if (k > 0) { acc = wadd64(acc, s[4 * k]); acc = wadd64(acc, s[4 * k]); }
    }
    return canon(wred(acc));
}
#endif

/* What is added after the linear layer that follows full round g of the two permutations;
 * g == 15 is the second permutation's first linear layer (RC_INITIAL[0]). */
__constant const ulong* post_row(int g)
{
    if (g == 15) return RC_INITIAL[0];
    const int gg = g & 7;
    if (gg <= 2) return RC_INITIAL[gg + 1];
    if (gg == 3) return ROW_RCI0;
    if (gg <= 6) return RC_TERMINAL[gg - 3];
    return ROW_ONES;
}

/* 22 internal rounds: s[0] arrives with RC_INTERNAL[0] added, leaves with RC_TERMINAL[0].
 * The row sum stays a lazy value and enters each diagonal product before its reduction. */

#if defined(QV_GFX10)
/* v8 internal rounds (generated by make_v8.py from qv8.py; verified on integers by test_qv8.py).
 * Constant multiplication in three products (phi = 2^32, 1 - phi + phi^2 = 0 mod p):
 *   form 1: x*D = (x0+x1)*d0 + x0*d1*phi + x1*(d0+d1)*phi^2      (d0+d1 < 2^32, d0 < 2^31)
 *   form 3: x*D = x0*(d0+d1) + x1*d0*phi + (x0+x1)*d1*phi^2      (d0+d1 < 2^32, d1 < 2^31)
 * The carry of x0+x1 enters as cndmask(d) in an addend's high word. Four diagonal constants fit as they
 * are (lanes 0, 2, 6, 10); for the other eight p - D fits, so those lanes are multiplied by p - D and
 * their stored sign alternates: a "P" round adds -S and leaves them negated, an "N" round adds +S and
 * leaves them positive (22 rounds = 11 pairs). The row sum is S = G + B in a P round and G - B in an N
 * round (G = S-box output + lanes 2, 6, 10; B = the eight stored values) and enters the products as
 * S = a + b*phi^2: a is the first product's addend, b the second product's high addend word;
 * -S = (0 - a) + (~b)*phi^2. Lanes: 0: D form 1; 1: p-D form 3; 2: D form 1; 3: p-D form 1; 4: p-D form 1; 5: p-D form 1; 6: D form 1; 7: p-D form 3; 8: p-D form 1; 9: p-D form 1; 10: D form 1; 11: p-D form 3.
 * Schedule: two lanes at a time, instruction by instruction, and the next round's S-box as a third
 * stream, so no instruction waits on a multiply-add (a block of one lane alone waits ~3 cycles per link).
 * RC_AB[r] = RC_INTERNAL[r + 1] as two words ra + rb*phi^2 (ra | rb << 32). */
__constant ulong RC_AB[22] = {0xd1d2bf09013393f9UL, 0x69a377a8093e49aeUL, 0xa9d069074d55f72bUL, 0x2952750048405ab5UL, 0x5874e44169f0bb87UL, 0x8a084bbc32f5d288UL, 0x3defd7649ace3b89UL, 0x3998cfe6c0b5911dUL, 0x3e52ef8c089b20d6UL, 0x964a20a01c26bf6cUL, 0x3fcc9ee86c90f666UL, 0x8e79b4a65e832213UL, 0x8492362b56cb5b81UL, 0xee72f47114986947UL, 0x1e0e18498bb05c93UL, 0x0f3a74bf30991f85UL, 0x1b061b76bcc6fa49UL, 0x192c42d881301a7eUL, 0xf6d49ffa8e82a25aUL, 0x3ec372e7dfbdaa6dUL, 0x5538cdf5476d13c8UL, 0x0000000000000000UL};
/* One internal round, alternating lanes arrive positive and leave negated; ends with the next S-box on lane 0:
 * 50 multiply-adds + 178 other instructions. */
void iround_p(ulong* s, ulong rc)
{
    uint l0_0 = (uint)s[0], l0_1 = (uint)(s[0] >> 32), l1_0 = (uint)s[1], l1_1 = (uint)(s[1] >> 32), l2_0 = (uint)s[2], l2_1 = (uint)(s[2] >> 32);
    uint l3_0 = (uint)s[3], l3_1 = (uint)(s[3] >> 32), l4_0 = (uint)s[4], l4_1 = (uint)(s[4] >> 32), l5_0 = (uint)s[5], l5_1 = (uint)(s[5] >> 32);
    uint l6_0 = (uint)s[6], l6_1 = (uint)(s[6] >> 32), l7_0 = (uint)s[7], l7_1 = (uint)(s[7] >> 32), l8_0 = (uint)s[8], l8_1 = (uint)(s[8] >> 32);
    uint l9_0 = (uint)s[9], l9_1 = (uint)(s[9] >> 32), l10_0 = (uint)s[10], l10_1 = (uint)(s[10] >> 32), l11_0 = (uint)s[11], l11_1 = (uint)(s[11] >> 32);
    __asm__(
            "v_mov_b32_e32 v55, 0\n\t"
            "v_mov_b32_e32 v66, 0\n\t"
            "v_mov_b32_e32 v71, 0\n\t"
            "v_add_co_u32_e64 v98, s39, %0, %2\n\t"
            "v_add_co_ci_u32_e64 v99, s39, %1, %3, s39\n\t"
            "v_cndmask_b32_e64 v100, 0, 1, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %4\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %5, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %6\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %7, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %8\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %9, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %10\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %11, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %12\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %13, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %14\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %15, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %16\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %17, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %18\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %19, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %20\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %21, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %22\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %23, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_nc_u32_e64 v104, v99, v100\n\t"
            "v_add_co_u32_e64 v59, s39, v98, v99\n\t"
            "v_add_co_ci_u32_e64 v63, s40, v104, 0, s39\n\t"
            "v_add_co_ci_u32_e64 v59, s40, v59, 0, s39\n\t"
            "v_add_co_u32_e64 v48, s39, v59, %24\n\t"
            "v_add_co_ci_u32_e64 v52, s40, v63, %25, s39\n\t"
            "v_add_co_ci_u32_e64 v48, s41, v48, 0, s39\n\t"
            "v_sub_co_ci_u32_e64 v48, s41, v48, 0, s40\n\t"
            "v_sub_nc_u32_e64 v70, 0, v59\n\t"
            "v_not_b32_e32 v74, v63\n\t"
            "v_add_co_u32_e64 v58, s20, %0, %1\n\t"
            "v_add_co_u32_e64 v69, s24, %4, %5\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x23ba9300, s20\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x5b35b84f, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x23ba9300, v[48:49]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x5b35b84f, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %0, 0xc3b6c08e, v[51:52]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %4, 0xd0c371c, v[62:63]\n\t"
            "v_mad_u64_u32 v[56:57], null, %1, 0xe771538e, v[54:55]\n\t"
            "v_mad_u64_u32 v[67:68], null, %5, 0x6841ef6b, v[65:66]\n\t"
            "v_sub_co_ci_u32_e64 %0, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %4, s24, v61, v67, s25\n\t"
            "v_add_co_u32_e64 %1, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %5, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 %0, s23, %0, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %4, s27, %4, v68, s26\n\t"
            "v_add_co_ci_u32_e64 %1, s22, %1, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %5, s26, %5, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %1, s20, %1, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %5, s24, %5, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %1, s23, %1, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %5, s27, %5, 0, s27\n\t"
            "v_mov_b32_e32 v48, v59\n\t"
            "v_mov_b32_e32 v88, 0\n\t"
            "v_mov_b32_e32 v52, v63\n\t"
            "v_add_co_u32_e64 v58, s20, %12, %13\n\t"
            "v_mov_b32_e32 v93, 0\n\t"
            "v_add_co_u32_e64 v69, s24, %20, %21\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x2c59bb70, s20\n\t"
            "v_add_co_u32_e64 v84, s35, %1, %1\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x1545e883, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x2c59bb70, v[48:49]\n\t"
            "v_mad_u64_u32 v[81:82], null, %0, %0, 0\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x1545e883, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %12, 0x5528b936, v[51:52]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %20, 0xc6388b5, v[62:63]\n\t"
            "v_cndmask_b32_e64 v83, 0, %0, s35\n\t"
            "v_mad_u64_u32 v[56:57], null, %13, 0x818274a6, v[54:55]\n\t"
            "v_mad_u64_u32 v[67:68], null, %21, 0x21a97138, v[65:66]\n\t"
            "v_mad_u64_u32 v[86:87], s36, %0, v84, v[82:83]\n\t"
            "v_sub_co_ci_u32_e64 %12, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %20, s24, v61, v67, s25\n\t"
            "v_mad_u64_u32 v[89:90], null, %1, %1, v[87:88]\n\t"
            "v_add_co_u32_e64 %13, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %21, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 v94, s35, v81, v89, s36\n\t"
            "v_sub_co_ci_u32_e64 %12, s23, %12, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %20, s27, %20, v68, s26\n\t"
            "v_add_co_u32_e64 v95, s37, v86, v89\n\t"
            "v_add_co_ci_u32_e64 %13, s22, %13, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %21, s26, %21, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 v94, s38, v94, v90, s37\n\t"
            "v_sub_co_ci_u32_e64 %13, s20, %13, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %21, s24, %21, 0, s24\n\t"
            "v_add_co_ci_u32_e64 v95, s37, v95, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %13, s23, %13, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %21, s27, %21, 0, s27\n\t"
            "v_mov_b32_e32 v48, v70\n\t"
            "v_sub_co_ci_u32_e64 v95, s35, v95, 0, s35\n\t"
            "v_mov_b32_e32 v52, v74\n\t"
            "v_mov_b32_e32 v59, v70\n\t"
            "v_sub_co_ci_u32_e64 v95, s38, v95, 0, s38\n\t"
            "v_mov_b32_e32 v63, v74\n\t"
            "v_add_co_u32_e64 v58, s20, %6, %7\n\t"
            "v_add_co_u32_e64 v84, s35, v95, v95\n\t"
            "v_add_co_u32_e64 v80, s28, %2, %3\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x18e77fca, s20\n\t"
            "v_mad_u64_u32 v[81:82], null, v94, v94, 0\n\t"
            "v_mad_u64_u32 v[72:73], null, %2, 0xdd825260, v[70:71]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x18e77fca, v[48:49]\n\t"
            "v_cndmask_b32_e64 v83, 0, v94, s35\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x27b4a215, s28\n\t"
            "v_mad_u64_u32 v[53:54], s21, %6, 0x869b0a8e, v[51:52]\n\t"
            "v_mad_u64_u32 v[86:87], s36, v94, v84, v[82:83]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %3, 0xb5cdb04b, v[73:74]\n\t"
            "v_mad_u64_u32 v[56:57], null, %7, 0x9f828a58, v[54:55]\n\t"
            "v_mad_u64_u32 v[89:90], null, v95, v95, v[87:88]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x27b4a215, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %6, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %2, s28, v72, v78, s29\n\t"
            "v_sub_co_ci_u32_e64 v96, s35, v81, v89, s36\n\t"
            "v_add_co_u32_e64 %7, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %3, s30, v75, v78\n\t"
            "v_add_co_u32_e64 v97, s37, v86, v89\n\t"
            "v_sub_co_ci_u32_e64 %6, s23, %6, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %2, s31, %2, v79, s30\n\t"
            "v_sub_co_ci_u32_e64 v96, s38, v96, v90, s37\n\t"
            "v_add_co_ci_u32_e64 %7, s22, %7, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %3, s30, %3, 0, s30\n\t"
            "v_add_co_ci_u32_e64 v97, s37, v97, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %7, s20, %7, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %3, s28, %3, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 v97, s35, v97, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %7, s23, %7, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %3, s31, %3, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v97, s38, v97, 0, s38\n\t"
            "v_add_co_u32_e64 v69, s24, %8, %9\n\t"
            "v_add_co_u32_e64 v80, s28, %14, %15\n\t"
            "v_mad_u64_u32 v[91:92], null, v94, %0, 0\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x26699fb6, s24\n\t"
            "v_mad_u64_u32 v[72:73], null, %14, 0xe2926719, v[70:71]\n\t"
            "v_mad_u64_u32 v[84:85], null, v95, %0, v[92:93]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x26699fb6, v[59:60]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x53ba1da3, s28\n\t"
            "v_mad_u64_u32 v[64:65], s25, %8, 0xa250e743, v[62:63]\n\t"
            "v_mad_u64_u32 v[86:87], s36, v94, %1, v[84:85]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %15, 0x8ed84976, v[73:74]\n\t"
            "v_mad_u64_u32 v[67:68], null, %9, 0xc8ba86f9, v[65:66]\n\t"
            "v_mad_u64_u32 v[89:90], null, v95, %1, v[87:88]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x53ba1da3, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %8, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 v94, s35, v91, v89, s36\n\t"
            "v_sub_co_ci_u32_e64 %14, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %9, s26, v64, v67\n\t"
            "v_add_co_u32_e64 v95, s37, v86, v89\n\t"
            "v_add_co_u32_e64 %15, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %8, s27, %8, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 v94, s38, v94, v90, s37\n\t"
            "v_sub_co_ci_u32_e64 %14, s31, %14, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %9, s26, %9, 0, s26\n\t"
            "v_add_co_ci_u32_e64 v95, s37, v95, 0, s37\n\t"
            "v_add_co_ci_u32_e64 %15, s30, %15, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %9, s24, %9, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 v95, s35, v95, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %15, s28, %15, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %9, s27, %9, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %15, s31, %15, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v95, s38, v95, 0, s38\n\t"
            "v_add_co_u32_e64 v58, s20, %10, %11\n\t"
            "v_add_co_u32_e64 v80, s28, %22, %23\n\t"
            "v_mad_u64_u32 v[91:92], null, v96, v94, 0\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x46a6adaa, s20\n\t"
            "v_mad_u64_u32 v[72:73], null, %22, 0xe8f0c936, v[70:71]\n\t"
            "v_mad_u64_u32 v[84:85], null, v97, v94, v[92:93]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x46a6adaa, v[48:49]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x2d824495, s28\n\t"
            "v_mad_u64_u32 v[86:87], s36, v96, v95, v[84:85]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %10, 0x98bc43b7, v[51:52]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %23, 0xbb6e84a1, v[73:74]\n\t"
            "v_mad_u64_u32 v[89:90], null, v97, v95, v[87:88]\n\t"
            "v_mad_u64_u32 v[56:57], null, %11, 0xdf62f161, v[54:55]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x2d824495, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %0, s35, v91, v89, s36\n\t"
            "v_sub_co_ci_u32_e64 %10, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %22, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %1, s37, v86, v89\n\t"
            "v_add_co_u32_e64 %11, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %23, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %10, s23, %10, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %0, s38, %0, v90, s37\n\t"
            "v_sub_co_ci_u32_e64 %22, s31, %22, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %11, s22, %11, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %1, s37, %1, 0, s37\n\t"
            "v_add_co_ci_u32_e64 %23, s30, %23, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %11, s20, %11, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %1, s35, %1, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %23, s28, %23, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %11, s23, %11, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %1, s38, %1, 0, s38\n\t"
            "v_sub_co_ci_u32_e64 %23, s31, %23, 0, s31\n\t"
            "v_add_co_u32_e64 v69, s24, %16, %17\n\t"
            "v_add_co_u32_e64 v58, s20, %18, %19\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x449f94c, s24\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x511c8753, s20\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x449f94c, v[59:60]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x511c8753, v[48:49]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %16, 0x5df88281, v[62:63]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %18, 0xc05538f, v[51:52]\n\t"
            "v_mad_u64_u32 v[67:68], null, %17, 0x62427bcd, v[65:66]\n\t"
            "v_mad_u64_u32 v[56:57], null, %19, 0x5d21dae2, v[54:55]\n\t"
            "v_sub_co_ci_u32_e64 %16, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 %18, s20, v50, v56, s21\n\t"
            "v_add_co_u32_e64 %17, s26, v64, v67\n\t"
            "v_add_co_u32_e64 %19, s22, v53, v56\n\t"
            "v_sub_co_ci_u32_e64 %16, s27, %16, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 %18, s23, %18, v57, s22\n\t"
            "v_add_co_ci_u32_e64 %17, s26, %17, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %19, s22, %19, 0, s22\n\t"
            "v_sub_co_ci_u32_e64 %17, s24, %17, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %19, s20, %19, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %17, s27, %17, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %19, s23, %19, 0, s23"
            : "+v"(l0_0), "+v"(l0_1), "+v"(l1_0), "+v"(l1_1), "+v"(l2_0), "+v"(l2_1), "+v"(l3_0), "+v"(l3_1), "+v"(l4_0), "+v"(l4_1), "+v"(l5_0), "+v"(l5_1), "+v"(l6_0), "+v"(l6_1), "+v"(l7_0), "+v"(l7_1), "+v"(l8_0), "+v"(l8_1), "+v"(l9_0), "+v"(l9_1), "+v"(l10_0), "+v"(l10_1), "+v"(l11_0), "+v"(l11_1)
            : "v"((uint)rc), "v"((uint)(rc >> 32))
            : "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s35", "s36", "s37", "s38", "s39", "s40", "s41");
    s[0] = ((ulong)l0_1 << 32) | l0_0; s[1] = ((ulong)l1_1 << 32) | l1_0; s[2] = ((ulong)l2_1 << 32) | l2_0;
    s[3] = ((ulong)l3_1 << 32) | l3_0; s[4] = ((ulong)l4_1 << 32) | l4_0; s[5] = ((ulong)l5_1 << 32) | l5_0;
    s[6] = ((ulong)l6_1 << 32) | l6_0; s[7] = ((ulong)l7_1 << 32) | l7_0; s[8] = ((ulong)l8_1 << 32) | l8_0;
    s[9] = ((ulong)l9_1 << 32) | l9_0; s[10] = ((ulong)l10_1 << 32) | l10_0; s[11] = ((ulong)l11_1 << 32) | l11_0;
}

/* One internal round, alternating lanes arrive negated and leave positive; ends with the next S-box on lane 0:
 * 50 multiply-adds + 174 other instructions. */
void iround_n(ulong* s, ulong rc)
{
    uint l0_0 = (uint)s[0], l0_1 = (uint)(s[0] >> 32), l1_0 = (uint)s[1], l1_1 = (uint)(s[1] >> 32), l2_0 = (uint)s[2], l2_1 = (uint)(s[2] >> 32);
    uint l3_0 = (uint)s[3], l3_1 = (uint)(s[3] >> 32), l4_0 = (uint)s[4], l4_1 = (uint)(s[4] >> 32), l5_0 = (uint)s[5], l5_1 = (uint)(s[5] >> 32);
    uint l6_0 = (uint)s[6], l6_1 = (uint)(s[6] >> 32), l7_0 = (uint)s[7], l7_1 = (uint)(s[7] >> 32), l8_0 = (uint)s[8], l8_1 = (uint)(s[8] >> 32);
    uint l9_0 = (uint)s[9], l9_1 = (uint)(s[9] >> 32), l10_0 = (uint)s[10], l10_1 = (uint)(s[10] >> 32), l11_0 = (uint)s[11], l11_1 = (uint)(s[11] >> 32);
    __asm__(
            "v_mov_b32_e32 v55, 0\n\t"
            "v_mov_b32_e32 v66, 0\n\t"
            "v_mov_b32_e32 v71, 0\n\t"
            "v_add_co_u32_e64 v98, s39, %0, %4\n\t"
            "v_add_co_ci_u32_e64 v99, s39, %1, %5, s39\n\t"
            "v_cndmask_b32_e64 v100, 0, 1, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %12\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %13, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %20\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %21, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, %2, %6\n\t"
            "v_add_co_ci_u32_e64 v102, s39, %3, %7, s39\n\t"
            "v_cndmask_b32_e64 v103, 0, 1, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %8\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %9, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %10\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %11, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %14\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %15, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %16\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %17, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %18\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %19, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %22\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %23, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_sub_co_u32_e64 v98, s39, v98, v101\n\t"
            "v_sub_co_ci_u32_e64 v99, s39, v99, v102, s39\n\t"
            "v_sub_co_ci_u32_e64 v100, s40, v100, v103, s39\n\t"
            "v_add_nc_u32_e64 v104, v99, v100\n\t"
            "v_add_co_u32_e64 v59, s39, v98, v99\n\t"
            "v_add_co_ci_u32_e64 v63, s40, v104, 0, s39\n\t"
            "v_add_co_ci_u32_e64 v59, s40, v59, 0, s39\n\t"
            "v_add_co_u32_e64 v48, s39, v59, %24\n\t"
            "v_add_co_ci_u32_e64 v52, s40, v63, %25, s39\n\t"
            "v_add_co_ci_u32_e64 v48, s41, v48, 0, s39\n\t"
            "v_sub_co_ci_u32_e64 v48, s41, v48, 0, s40\n\t"
            "v_mov_b32_e32 v70, v59\n\t"
            "v_mov_b32_e32 v74, v63\n\t"
            "v_add_co_u32_e64 v58, s20, %0, %1\n\t"
            "v_add_co_u32_e64 v69, s24, %4, %5\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x23ba9300, s20\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x5b35b84f, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x23ba9300, v[48:49]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x5b35b84f, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %0, 0xc3b6c08e, v[51:52]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %4, 0xd0c371c, v[62:63]\n\t"
            "v_mad_u64_u32 v[56:57], null, %1, 0xe771538e, v[54:55]\n\t"
            "v_mad_u64_u32 v[67:68], null, %5, 0x6841ef6b, v[65:66]\n\t"
            "v_sub_co_ci_u32_e64 %0, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %4, s24, v61, v67, s25\n\t"
            "v_add_co_u32_e64 %1, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %5, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 %0, s23, %0, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %4, s27, %4, v68, s26\n\t"
            "v_add_co_ci_u32_e64 %1, s22, %1, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %5, s26, %5, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %1, s20, %1, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %5, s24, %5, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %1, s23, %1, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %5, s27, %5, 0, s27\n\t"
            "v_mov_b32_e32 v48, v59\n\t"
            "v_mov_b32_e32 v88, 0\n\t"
            "v_mov_b32_e32 v52, v63\n\t"
            "v_add_co_u32_e64 v58, s20, %12, %13\n\t"
            "v_mov_b32_e32 v93, 0\n\t"
            "v_add_co_u32_e64 v69, s24, %20, %21\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x2c59bb70, s20\n\t"
            "v_add_co_u32_e64 v84, s35, %1, %1\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x1545e883, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x2c59bb70, v[48:49]\n\t"
            "v_mad_u64_u32 v[81:82], null, %0, %0, 0\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x1545e883, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %12, 0x5528b936, v[51:52]\n\t"
            "v_cndmask_b32_e64 v83, 0, %0, s35\n\t"
            "v_mad_u64_u32 v[64:65], s25, %20, 0xc6388b5, v[62:63]\n\t"
            "v_mad_u64_u32 v[56:57], null, %13, 0x818274a6, v[54:55]\n\t"
            "v_mad_u64_u32 v[86:87], s36, %0, v84, v[82:83]\n\t"
            "v_mad_u64_u32 v[67:68], null, %21, 0x21a97138, v[65:66]\n\t"
            "v_sub_co_ci_u32_e64 %12, s20, v50, v56, s21\n\t"
            "v_mad_u64_u32 v[89:90], null, %1, %1, v[87:88]\n\t"
            "v_sub_co_ci_u32_e64 %20, s24, v61, v67, s25\n\t"
            "v_add_co_u32_e64 %13, s22, v53, v56\n\t"
            "v_sub_co_ci_u32_e64 v94, s35, v81, v89, s36\n\t"
            "v_add_co_u32_e64 %21, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 %12, s23, %12, v57, s22\n\t"
            "v_add_co_u32_e64 v95, s37, v86, v89\n\t"
            "v_sub_co_ci_u32_e64 %20, s27, %20, v68, s26\n\t"
            "v_add_co_ci_u32_e64 %13, s22, %13, 0, s22\n\t"
            "v_sub_co_ci_u32_e64 v94, s38, v94, v90, s37\n\t"
            "v_add_co_ci_u32_e64 %21, s26, %21, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %13, s20, %13, 0, s20\n\t"
            "v_add_co_ci_u32_e64 v95, s37, v95, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %21, s24, %21, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %13, s23, %13, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %21, s27, %21, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 v95, s35, v95, 0, s35\n\t"
            "v_add_co_u32_e64 v58, s20, %6, %7\n\t"
            "v_add_co_u32_e64 v80, s28, %2, %3\n\t"
            "v_sub_co_ci_u32_e64 v95, s38, v95, 0, s38\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x18e77fca, s20\n\t"
            "v_mad_u64_u32 v[72:73], null, %2, 0xdd825260, v[70:71]\n\t"
            "v_add_co_u32_e64 v84, s35, v95, v95\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x18e77fca, v[48:49]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x27b4a215, s28\n\t"
            "v_mad_u64_u32 v[81:82], null, v94, v94, 0\n\t"
            "v_mad_u64_u32 v[53:54], s21, %6, 0x869b0a8e, v[51:52]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %3, 0xb5cdb04b, v[73:74]\n\t"
            "v_cndmask_b32_e64 v83, 0, v94, s35\n\t"
            "v_mad_u64_u32 v[56:57], null, %7, 0x9f828a58, v[54:55]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x27b4a215, v[76:77]\n\t"
            "v_mad_u64_u32 v[86:87], s36, v94, v84, v[82:83]\n\t"
            "v_sub_co_ci_u32_e64 %6, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %2, s28, v72, v78, s29\n\t"
            "v_mad_u64_u32 v[89:90], null, v95, v95, v[87:88]\n\t"
            "v_add_co_u32_e64 %7, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %3, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 v96, s35, v81, v89, s36\n\t"
            "v_sub_co_ci_u32_e64 %6, s23, %6, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %2, s31, %2, v79, s30\n\t"
            "v_add_co_u32_e64 v97, s37, v86, v89\n\t"
            "v_add_co_ci_u32_e64 %7, s22, %7, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %3, s30, %3, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 v96, s38, v96, v90, s37\n\t"
            "v_sub_co_ci_u32_e64 %7, s20, %7, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %3, s28, %3, 0, s28\n\t"
            "v_add_co_ci_u32_e64 v97, s37, v97, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %7, s23, %7, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %3, s31, %3, 0, s31\n\t"
            "v_sub_co_ci_u32_e64 v97, s35, v97, 0, s35\n\t"
            "v_add_co_u32_e64 v69, s24, %8, %9\n\t"
            "v_add_co_u32_e64 v80, s28, %14, %15\n\t"
            "v_sub_co_ci_u32_e64 v97, s38, v97, 0, s38\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x26699fb6, s24\n\t"
            "v_mad_u64_u32 v[72:73], null, %14, 0xe2926719, v[70:71]\n\t"
            "v_mad_u64_u32 v[91:92], null, v94, %0, 0\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x26699fb6, v[59:60]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x53ba1da3, s28\n\t"
            "v_mad_u64_u32 v[84:85], null, v95, %0, v[92:93]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %8, 0xa250e743, v[62:63]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %15, 0x8ed84976, v[73:74]\n\t"
            "v_mad_u64_u32 v[86:87], s36, v94, %1, v[84:85]\n\t"
            "v_mad_u64_u32 v[67:68], null, %9, 0xc8ba86f9, v[65:66]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x53ba1da3, v[76:77]\n\t"
            "v_mad_u64_u32 v[89:90], null, v95, %1, v[87:88]\n\t"
            "v_sub_co_ci_u32_e64 %8, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 %14, s28, v72, v78, s29\n\t"
            "v_sub_co_ci_u32_e64 v94, s35, v91, v89, s36\n\t"
            "v_add_co_u32_e64 %9, s26, v64, v67\n\t"
            "v_add_co_u32_e64 %15, s30, v75, v78\n\t"
            "v_add_co_u32_e64 v95, s37, v86, v89\n\t"
            "v_sub_co_ci_u32_e64 %8, s27, %8, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 %14, s31, %14, v79, s30\n\t"
            "v_sub_co_ci_u32_e64 v94, s38, v94, v90, s37\n\t"
            "v_add_co_ci_u32_e64 %9, s26, %9, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %15, s30, %15, 0, s30\n\t"
            "v_add_co_ci_u32_e64 v95, s37, v95, 0, s37\n\t"
            "v_sub_co_ci_u32_e64 %9, s24, %9, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %15, s28, %15, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 v95, s35, v95, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %9, s27, %9, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %15, s31, %15, 0, s31\n\t"
            "v_add_co_u32_e64 v58, s20, %10, %11\n\t"
            "v_sub_co_ci_u32_e64 v95, s38, v95, 0, s38\n\t"
            "v_add_co_u32_e64 v80, s28, %22, %23\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x46a6adaa, s20\n\t"
            "v_mad_u64_u32 v[91:92], null, v96, v94, 0\n\t"
            "v_mad_u64_u32 v[72:73], null, %22, 0xe8f0c936, v[70:71]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x46a6adaa, v[48:49]\n\t"
            "v_mad_u64_u32 v[84:85], null, v97, v94, v[92:93]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x2d824495, s28\n\t"
            "v_mad_u64_u32 v[53:54], s21, %10, 0x98bc43b7, v[51:52]\n\t"
            "v_mad_u64_u32 v[86:87], s36, v96, v95, v[84:85]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %23, 0xbb6e84a1, v[73:74]\n\t"
            "v_mad_u64_u32 v[56:57], null, %11, 0xdf62f161, v[54:55]\n\t"
            "v_mad_u64_u32 v[89:90], null, v97, v95, v[87:88]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x2d824495, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %10, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %0, s35, v91, v89, s36\n\t"
            "v_sub_co_ci_u32_e64 %22, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %11, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %1, s37, v86, v89\n\t"
            "v_add_co_u32_e64 %23, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %10, s23, %10, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %0, s38, %0, v90, s37\n\t"
            "v_sub_co_ci_u32_e64 %22, s31, %22, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %11, s22, %11, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %1, s37, %1, 0, s37\n\t"
            "v_add_co_ci_u32_e64 %23, s30, %23, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %11, s20, %11, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %1, s35, %1, 0, s35\n\t"
            "v_sub_co_ci_u32_e64 %23, s28, %23, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %11, s23, %11, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %1, s38, %1, 0, s38\n\t"
            "v_sub_co_ci_u32_e64 %23, s31, %23, 0, s31\n\t"
            "v_add_co_u32_e64 v69, s24, %16, %17\n\t"
            "v_add_co_u32_e64 v58, s20, %18, %19\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x449f94c, s24\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x511c8753, s20\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x449f94c, v[59:60]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x511c8753, v[48:49]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %16, 0x5df88281, v[62:63]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %18, 0xc05538f, v[51:52]\n\t"
            "v_mad_u64_u32 v[67:68], null, %17, 0x62427bcd, v[65:66]\n\t"
            "v_mad_u64_u32 v[56:57], null, %19, 0x5d21dae2, v[54:55]\n\t"
            "v_sub_co_ci_u32_e64 %16, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 %18, s20, v50, v56, s21\n\t"
            "v_add_co_u32_e64 %17, s26, v64, v67\n\t"
            "v_add_co_u32_e64 %19, s22, v53, v56\n\t"
            "v_sub_co_ci_u32_e64 %16, s27, %16, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 %18, s23, %18, v57, s22\n\t"
            "v_add_co_ci_u32_e64 %17, s26, %17, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %19, s22, %19, 0, s22\n\t"
            "v_sub_co_ci_u32_e64 %17, s24, %17, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %19, s20, %19, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %17, s27, %17, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %19, s23, %19, 0, s23"
            : "+v"(l0_0), "+v"(l0_1), "+v"(l1_0), "+v"(l1_1), "+v"(l2_0), "+v"(l2_1), "+v"(l3_0), "+v"(l3_1), "+v"(l4_0), "+v"(l4_1), "+v"(l5_0), "+v"(l5_1), "+v"(l6_0), "+v"(l6_1), "+v"(l7_0), "+v"(l7_1), "+v"(l8_0), "+v"(l8_1), "+v"(l9_0), "+v"(l9_1), "+v"(l10_0), "+v"(l10_1), "+v"(l11_0), "+v"(l11_1)
            : "v"((uint)rc), "v"((uint)(rc >> 32))
            : "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s35", "s36", "s37", "s38", "s39", "s40", "s41");
    s[0] = ((ulong)l0_1 << 32) | l0_0; s[1] = ((ulong)l1_1 << 32) | l1_0; s[2] = ((ulong)l2_1 << 32) | l2_0;
    s[3] = ((ulong)l3_1 << 32) | l3_0; s[4] = ((ulong)l4_1 << 32) | l4_0; s[5] = ((ulong)l5_1 << 32) | l5_0;
    s[6] = ((ulong)l6_1 << 32) | l6_0; s[7] = ((ulong)l7_1 << 32) | l7_0; s[8] = ((ulong)l8_1 << 32) | l8_0;
    s[9] = ((ulong)l9_1 << 32) | l9_0; s[10] = ((ulong)l10_1 << 32) | l10_0; s[11] = ((ulong)l11_1 << 32) | l11_0;
}

/* One internal round, alternating lanes arrive negated and leave positive (last round):
 * 36 multiply-adds + 140 other instructions. */
void iround_last(ulong* s)
{
    uint l0_0 = (uint)s[0], l0_1 = (uint)(s[0] >> 32), l1_0 = (uint)s[1], l1_1 = (uint)(s[1] >> 32), l2_0 = (uint)s[2], l2_1 = (uint)(s[2] >> 32);
    uint l3_0 = (uint)s[3], l3_1 = (uint)(s[3] >> 32), l4_0 = (uint)s[4], l4_1 = (uint)(s[4] >> 32), l5_0 = (uint)s[5], l5_1 = (uint)(s[5] >> 32);
    uint l6_0 = (uint)s[6], l6_1 = (uint)(s[6] >> 32), l7_0 = (uint)s[7], l7_1 = (uint)(s[7] >> 32), l8_0 = (uint)s[8], l8_1 = (uint)(s[8] >> 32);
    uint l9_0 = (uint)s[9], l9_1 = (uint)(s[9] >> 32), l10_0 = (uint)s[10], l10_1 = (uint)(s[10] >> 32), l11_0 = (uint)s[11], l11_1 = (uint)(s[11] >> 32);
    __asm__(
            "v_mov_b32_e32 v55, 0\n\t"
            "v_mov_b32_e32 v66, 0\n\t"
            "v_mov_b32_e32 v71, 0\n\t"
            "v_add_co_u32_e64 v98, s39, %0, %4\n\t"
            "v_add_co_ci_u32_e64 v99, s39, %1, %5, s39\n\t"
            "v_cndmask_b32_e64 v100, 0, 1, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %12\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %13, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v98, s39, v98, %20\n\t"
            "v_add_co_ci_u32_e64 v99, s39, v99, %21, s39\n\t"
            "v_add_co_ci_u32_e64 v100, s40, v100, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, %2, %6\n\t"
            "v_add_co_ci_u32_e64 v102, s39, %3, %7, s39\n\t"
            "v_cndmask_b32_e64 v103, 0, 1, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %8\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %9, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %10\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %11, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %14\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %15, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %16\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %17, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %18\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %19, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_add_co_u32_e64 v101, s39, v101, %22\n\t"
            "v_add_co_ci_u32_e64 v102, s39, v102, %23, s39\n\t"
            "v_add_co_ci_u32_e64 v103, s40, v103, 0, s39\n\t"
            "v_sub_co_u32_e64 v98, s39, v98, v101\n\t"
            "v_sub_co_ci_u32_e64 v99, s39, v99, v102, s39\n\t"
            "v_sub_co_ci_u32_e64 v100, s40, v100, v103, s39\n\t"
            "v_add_nc_u32_e64 v104, v99, v100\n\t"
            "v_add_co_u32_e64 v59, s39, v98, v99\n\t"
            "v_add_co_ci_u32_e64 v63, s40, v104, 0, s39\n\t"
            "v_add_co_ci_u32_e64 v59, s40, v59, 0, s39\n\t"
            "v_mov_b32_e32 v48, v59\n\t"
            "v_mov_b32_e32 v52, v63\n\t"
            "v_mov_b32_e32 v70, v59\n\t"
            "v_mov_b32_e32 v74, v63\n\t"
            "v_add_co_u32_e64 v58, s20, %0, %1\n\t"
            "v_add_co_u32_e64 v69, s24, %4, %5\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x23ba9300, s20\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x5b35b84f, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x23ba9300, v[48:49]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x5b35b84f, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %0, 0xc3b6c08e, v[51:52]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %4, 0xd0c371c, v[62:63]\n\t"
            "v_mad_u64_u32 v[56:57], null, %1, 0xe771538e, v[54:55]\n\t"
            "v_mad_u64_u32 v[67:68], null, %5, 0x6841ef6b, v[65:66]\n\t"
            "v_sub_co_ci_u32_e64 %0, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %4, s24, v61, v67, s25\n\t"
            "v_add_co_u32_e64 %1, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %5, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 %0, s23, %0, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %4, s27, %4, v68, s26\n\t"
            "v_add_co_ci_u32_e64 %1, s22, %1, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %5, s26, %5, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %1, s20, %1, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %5, s24, %5, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %1, s23, %1, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %5, s27, %5, 0, s27\n\t"
            "v_add_co_u32_e64 v58, s20, %12, %13\n\t"
            "v_add_co_u32_e64 v69, s24, %20, %21\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x2c59bb70, s20\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x1545e883, s24\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x2c59bb70, v[48:49]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x1545e883, v[59:60]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %12, 0x5528b936, v[51:52]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %20, 0xc6388b5, v[62:63]\n\t"
            "v_mad_u64_u32 v[56:57], null, %13, 0x818274a6, v[54:55]\n\t"
            "v_mad_u64_u32 v[67:68], null, %21, 0x21a97138, v[65:66]\n\t"
            "v_sub_co_ci_u32_e64 %12, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %20, s24, v61, v67, s25\n\t"
            "v_add_co_u32_e64 %13, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %21, s26, v64, v67\n\t"
            "v_sub_co_ci_u32_e64 %12, s23, %12, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %20, s27, %20, v68, s26\n\t"
            "v_add_co_ci_u32_e64 %13, s22, %13, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %21, s26, %21, 0, s26\n\t"
            "v_sub_co_ci_u32_e64 %13, s20, %13, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %21, s24, %21, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %13, s23, %13, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %21, s27, %21, 0, s27\n\t"
            "v_add_co_u32_e64 v58, s20, %6, %7\n\t"
            "v_add_co_u32_e64 v80, s28, %2, %3\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x18e77fca, s20\n\t"
            "v_mad_u64_u32 v[72:73], null, %2, 0xdd825260, v[70:71]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x18e77fca, v[48:49]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x27b4a215, s28\n\t"
            "v_mad_u64_u32 v[53:54], s21, %6, 0x869b0a8e, v[51:52]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %3, 0xb5cdb04b, v[73:74]\n\t"
            "v_mad_u64_u32 v[56:57], null, %7, 0x9f828a58, v[54:55]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x27b4a215, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %6, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %2, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %7, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %3, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %6, s23, %6, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %2, s31, %2, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %7, s22, %7, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %3, s30, %3, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %7, s20, %7, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %3, s28, %3, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %7, s23, %7, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %3, s31, %3, 0, s31\n\t"
            "v_add_co_u32_e64 v69, s24, %8, %9\n\t"
            "v_add_co_u32_e64 v80, s28, %14, %15\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x26699fb6, s24\n\t"
            "v_mad_u64_u32 v[72:73], null, %14, 0xe2926719, v[70:71]\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x26699fb6, v[59:60]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x53ba1da3, s28\n\t"
            "v_mad_u64_u32 v[64:65], s25, %8, 0xa250e743, v[62:63]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %15, 0x8ed84976, v[73:74]\n\t"
            "v_mad_u64_u32 v[67:68], null, %9, 0xc8ba86f9, v[65:66]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x53ba1da3, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %8, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 %14, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %9, s26, v64, v67\n\t"
            "v_add_co_u32_e64 %15, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %8, s27, %8, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 %14, s31, %14, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %9, s26, %9, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %15, s30, %15, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %9, s24, %9, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %15, s28, %15, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %9, s27, %9, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %15, s31, %15, 0, s31\n\t"
            "v_add_co_u32_e64 v58, s20, %10, %11\n\t"
            "v_add_co_u32_e64 v80, s28, %22, %23\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x46a6adaa, s20\n\t"
            "v_mad_u64_u32 v[72:73], null, %22, 0xe8f0c936, v[70:71]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x46a6adaa, v[48:49]\n\t"
            "v_cndmask_b32_e64 v77, 0, 0x2d824495, s28\n\t"
            "v_mad_u64_u32 v[53:54], s21, %10, 0x98bc43b7, v[51:52]\n\t"
            "v_mad_u64_u32 v[75:76], s29, %23, 0xbb6e84a1, v[73:74]\n\t"
            "v_mad_u64_u32 v[56:57], null, %11, 0xdf62f161, v[54:55]\n\t"
            "v_mad_u64_u32 v[78:79], null, v80, 0x2d824495, v[76:77]\n\t"
            "v_sub_co_ci_u32_e64 %10, s20, v50, v56, s21\n\t"
            "v_sub_co_ci_u32_e64 %22, s28, v72, v78, s29\n\t"
            "v_add_co_u32_e64 %11, s22, v53, v56\n\t"
            "v_add_co_u32_e64 %23, s30, v75, v78\n\t"
            "v_sub_co_ci_u32_e64 %10, s23, %10, v57, s22\n\t"
            "v_sub_co_ci_u32_e64 %22, s31, %22, v79, s30\n\t"
            "v_add_co_ci_u32_e64 %11, s22, %11, 0, s22\n\t"
            "v_add_co_ci_u32_e64 %23, s30, %23, 0, s30\n\t"
            "v_sub_co_ci_u32_e64 %11, s20, %11, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %23, s28, %23, 0, s28\n\t"
            "v_sub_co_ci_u32_e64 %11, s23, %11, 0, s23\n\t"
            "v_sub_co_ci_u32_e64 %23, s31, %23, 0, s31\n\t"
            "v_add_co_u32_e64 v69, s24, %16, %17\n\t"
            "v_add_co_u32_e64 v58, s20, %18, %19\n\t"
            "v_cndmask_b32_e64 v60, 0, 0x449f94c, s24\n\t"
            "v_cndmask_b32_e64 v49, 0, 0x511c8753, s20\n\t"
            "v_mad_u64_u32 v[61:62], null, v69, 0x449f94c, v[59:60]\n\t"
            "v_mad_u64_u32 v[50:51], null, v58, 0x511c8753, v[48:49]\n\t"
            "v_mad_u64_u32 v[64:65], s25, %16, 0x5df88281, v[62:63]\n\t"
            "v_mad_u64_u32 v[53:54], s21, %18, 0xc05538f, v[51:52]\n\t"
            "v_mad_u64_u32 v[67:68], null, %17, 0x62427bcd, v[65:66]\n\t"
            "v_mad_u64_u32 v[56:57], null, %19, 0x5d21dae2, v[54:55]\n\t"
            "v_sub_co_ci_u32_e64 %16, s24, v61, v67, s25\n\t"
            "v_sub_co_ci_u32_e64 %18, s20, v50, v56, s21\n\t"
            "v_add_co_u32_e64 %17, s26, v64, v67\n\t"
            "v_add_co_u32_e64 %19, s22, v53, v56\n\t"
            "v_sub_co_ci_u32_e64 %16, s27, %16, v68, s26\n\t"
            "v_sub_co_ci_u32_e64 %18, s23, %18, v57, s22\n\t"
            "v_add_co_ci_u32_e64 %17, s26, %17, 0, s26\n\t"
            "v_add_co_ci_u32_e64 %19, s22, %19, 0, s22\n\t"
            "v_sub_co_ci_u32_e64 %17, s24, %17, 0, s24\n\t"
            "v_sub_co_ci_u32_e64 %19, s20, %19, 0, s20\n\t"
            "v_sub_co_ci_u32_e64 %17, s27, %17, 0, s27\n\t"
            "v_sub_co_ci_u32_e64 %19, s23, %19, 0, s23"
            : "+v"(l0_0), "+v"(l0_1), "+v"(l1_0), "+v"(l1_1), "+v"(l2_0), "+v"(l2_1), "+v"(l3_0), "+v"(l3_1), "+v"(l4_0), "+v"(l4_1), "+v"(l5_0), "+v"(l5_1), "+v"(l6_0), "+v"(l6_1), "+v"(l7_0), "+v"(l7_1), "+v"(l8_0), "+v"(l8_1), "+v"(l9_0), "+v"(l9_1), "+v"(l10_0), "+v"(l10_1), "+v"(l11_0), "+v"(l11_1)
            :
            : "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s35", "s36", "s37", "s38", "s39", "s40", "s41");
    s[0] = ((ulong)l0_1 << 32) | l0_0; s[1] = ((ulong)l1_1 << 32) | l1_0; s[2] = ((ulong)l2_1 << 32) | l2_0;
    s[3] = ((ulong)l3_1 << 32) | l3_0; s[4] = ((ulong)l4_1 << 32) | l4_0; s[5] = ((ulong)l5_1 << 32) | l5_0;
    s[6] = ((ulong)l6_1 << 32) | l6_0; s[7] = ((ulong)l7_1 << 32) | l7_0; s[8] = ((ulong)l8_1 << 32) | l8_0;
    s[9] = ((ulong)l9_1 << 32) | l9_0; s[10] = ((ulong)l10_1 << 32) | l10_0; s[11] = ((ulong)l11_1 << 32) | l11_0;
}
void internal22(ulong* s)
{
    s[0] = sbox(s[0]);
#pragma unroll 1
    for (int r = 0; r < 20; r += 2) {
        iround_p(s, RC_AB[r]);
        iround_n(s, RC_AB[r + 1]);
    }
    iround_p(s, RC_AB[20]);
    iround_last(s);
    #pragma unroll
    for (int i = 0; i < 12; i++) s[i] = gadd(s[i], RC_TERMINAL[0][i]);
}
#else
void internal22(ulong* s)
{
#pragma unroll 1
    for (int r = 0; r < 22; r++) {
        W rest = w2(s[1], s[2]);
        #pragma unroll
        for (int i = 3; i < 12; i++) rest = wadd64(rest, s[i]);
        s[0] = sbox(s[0]);
        W sg = wadd64(rest, s[0]);
        s[0] = gfma_w(s[0], MDS_DIAG[0], wadd64(sg, RC_INTERNAL_NEXT[r]));
        #pragma unroll
        for (int i = 1; i < 12; i++) s[i] = gfma_w(s[i], MDS_DIAG[i], sg);
    }
    #pragma unroll
    for (int i = 0; i < 12; i++) s[i] = gadd(s[i], RC_TERMINAL[0][i]);
}
#endif /* QV_GFX10 */

/* Canonical first element of the second permutation's output for nonce-line position t
 * (qpow/nonce_line.hpp). pk[0], pk[1] are lanes 0 and 4 after the first linear layer at t = 0,
 * pk[2..13] the state entering round 1 without them. Only lanes 0 (-35t) and 4 (+35t) depend on
 * t; columns 0 and 4 of M_ext are m0 * (2,1,1) and m0 * (1,2,1) over the blocks, m0 = (2,1,1,3). */
ulong hash_out0(__constant const ulong* pk, uint t)
{
    ulong s[12];
    {
        const ulong d = 35ul * t;
#if defined(QV_GFX10)
        ulong f = gadd(pk[0], 0xFFFFFFFF00000001ul - d), g = gadd(pk[1], d);
        sbox2(&f, &g);
#else
        const ulong f = sbox(gadd(pk[0], 0xFFFFFFFF00000001ul - d));
        const ulong g = sbox(gadd(pk[1], d));
#endif
        const W c2 = w2(f, g);
        W c[3];
        c[0] = wadd64(c2, f);
        c[1] = wadd64(c2, g);
        c[2] = c2;
        const int m0[4] = {2, 1, 1, 3};
        #pragma unroll
        for (int k = 0; k < 3; k++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                W v = c[k];
                if (m0[j] >= 2) v = wadd(v, c[k]);
                if (m0[j] == 3) v = wadd(v, c[k]);
                s[4 * k + j] = wred(wadd64(v, pk[2 + 4 * k + j]));
            }
    }
#pragma unroll 1
    for (int g = 1;; g++) {
#if defined(QV_GFX10)
        sbox4(&s[0], &s[1], &s[2], &s[3]);
        sbox4(&s[4], &s[5], &s[6], &s[7]);
        sbox4(&s[8], &s[9], &s[10], &s[11]);
#else
        #pragma unroll
        for (int i = 0; i < 12; i++) s[i] = sbox(s[i]);
#endif
        if (g == 15) break;
        ext_add(s, post_row(g));
        if (g == 7) ext_add(s, post_row(15));
        if ((g & 7) == 3) internal22(s);
    }
    return out0_of(s);
}

/* QV_NPW > 1: one work-item hashes QV_NPW consecutive line positions in lockstep. The chains are
 * independent, so the compiler can fill carry (VCC) waits and pair instructions (VOPD on RDNA)
 * from the other nonce. Costs registers; the host launches 1/QV_NPW of the work-items. */
#ifndef QV_NPW
#define QV_NPW 1
#endif
#if QV_NPW > 1
void internal22_n(ulong s[QV_NPW][12])
{
#pragma unroll 1
    for (int r = 0; r < 22; r++) {
        W rest[QV_NPW];
        #pragma unroll
        for (int n = 0; n < QV_NPW; n++) {
            rest[n] = w2(s[n][1], s[n][2]);
            #pragma unroll
            for (int i = 3; i < 12; i++) rest[n] = wadd64(rest[n], s[n][i]);
        }
        #pragma unroll
        for (int n = 0; n < QV_NPW; n++) s[n][0] = sbox(s[n][0]);
        #pragma unroll
        for (int n = 0; n < QV_NPW; n++) {
            const W sg = wadd64(rest[n], s[n][0]);
            s[n][0] = gfma_w(s[n][0], MDS_DIAG[0], wadd64(sg, RC_INTERNAL_NEXT[r]));
            #pragma unroll
            for (int i = 1; i < 12; i++) s[n][i] = gfma_w(s[n][i], MDS_DIAG[i], sg);
        }
    }
    #pragma unroll
    for (int n = 0; n < QV_NPW; n++)
        #pragma unroll
        for (int i = 0; i < 12; i++) s[n][i] = gadd(s[n][i], RC_TERMINAL[0][i]);
}

/* hash_out0 for positions t .. t + QV_NPW - 1 */
void hash_out0_n(__constant const ulong* pk, uint t, ulong* o)
{
    ulong s[QV_NPW][12];
    #pragma unroll
    for (int n = 0; n < QV_NPW; n++) {
        const ulong d = 35ul * (t + (uint)n);
        const ulong f = sbox(gadd(pk[0], 0xFFFFFFFF00000001ul - d));
        const ulong g = sbox(gadd(pk[1], d));
        const W c2 = w2(f, g);
        W c[3];
        c[0] = wadd64(c2, f);
        c[1] = wadd64(c2, g);
        c[2] = c2;
        const int m0[4] = {2, 1, 1, 3};
        #pragma unroll
        for (int k = 0; k < 3; k++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                W v = c[k];
                if (m0[j] >= 2) v = wadd(v, c[k]);
                if (m0[j] == 3) v = wadd(v, c[k]);
                s[n][4 * k + j] = wred(wadd64(v, pk[2 + 4 * k + j]));
            }
    }
#pragma unroll 1
    for (int g = 1;; g++) {
        #pragma unroll
        for (int i = 0; i < 12; i++)
            #pragma unroll
            for (int n = 0; n < QV_NPW; n++) s[n][i] = sbox(s[n][i]);
        if (g == 15) break;
        #pragma unroll
        for (int n = 0; n < QV_NPW; n++) ext_add(s[n], post_row(g));
        if (g == 7) {
            #pragma unroll
            for (int n = 0; n < QV_NPW; n++) ext_add(s[n], post_row(15));
        }
        if ((g & 7) == 3) internal22_n(s);
    }
    #pragma unroll
    for (int n = 0; n < QV_NPW; n++) o[n] = out0_of(s[n]);
}
#endif

uint bswap32(uint v) { return as_uint(as_uchar4(v).s3210); }

#if defined(QV_SG) && defined(cl_intel_subgroups)
#define QV_KERNEL_ATTR __attribute__((intel_reqd_sub_group_size(QV_SG)))
#else
#define QV_KERNEL_ATTR
#endif

/* out[0] = candidate count, out[1..15] = index (line position tb + index) */
__kernel QV_KERNEL_ATTR void qpow_scan(__global volatile uint* out, __global ulong* dump, __constant ulong* pk,
                        ulong t0, uint tb, uint count)
{
    const uint stride = (uint)get_global_size(0);
#if QV_NPW > 1
    /* the host launches about count / QV_NPW work-items */
    for (uint base = (uint)get_global_id(0) * QV_NPW; base < count; base += stride * QV_NPW) {
        ulong os[QV_NPW];
        hash_out0_n(pk, tb + base, os);
        #pragma unroll
        for (int n = 0; n < QV_NPW; n++) {
            const uint idx = base + (uint)n;
            const ulong o = os[n];
            const ulong key = ((ulong)bswap32((uint)o) << 32) | bswap32((uint)(o >> 32));
            if (idx < count) {
                if (dump) dump[idx] = o;
                if (key <= t0) {
                    const uint slot = atomic_inc(&out[0]);
                    if (slot < 15u) out[1 + slot] = idx;
                }
            }
        }
    }
#else
    for (uint idx = (uint)get_global_id(0); idx < count; idx += stride) {
        const ulong o = hash_out0(pk, tb + idx);
        const ulong key = ((ulong)bswap32((uint)o) << 32) | bswap32((uint)(o >> 32));
        if (dump) dump[idx] = o;
        if (key <= t0) {
            const uint slot = atomic_inc(&out[0]);
            if (slot < 15u) out[1 + slot] = idx;
        }
    }
#endif
}

#ifdef QV_TEST
/* out[5*i + k]: k = 0 mul, 1 sqr, 2 fma with a lazy sum (b, c), 3 add, 4 lazy 2a + b + c */
__kernel void field_test(__global const ulong* a, __global const ulong* b, __global const ulong* c,
                         __global ulong* out, uint n)
{
    const uint i = (uint)get_global_id(0);
    if (i >= n) return;
    out[5 * i + 0] = canon(gmul(a[i], b[i]));
    out[5 * i + 1] = canon(gsqr(a[i]));
    W w = w2(c[i], c[i]);
    out[5 * i + 2] = canon(gfma_w(a[i], b[i], w));
    out[5 * i + 3] = canon(gadd(a[i], b[i]));
    out[5 * i + 4] = canon(wred(wadd(w2(a[i], b[i]), w2(c[i], a[i]))));
}
#endif
