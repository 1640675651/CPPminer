// AVX2 / AVX-VNNI kernels for the B200 FP8 matmul. This is the only file that may
// contain AVX code; callers gate it with CPUID (see b200_gemm.cpp).
//
// Per 32-product group and 32 output cells the kernel, with the cells along the SIMD
// axis and one A row broadcast against a transposed B block,
//   - decides from per-row-group bounds and a per-cell accumulator grid which cells
//     cannot lose bits to the 25-bit window (byte tests, 32 cells per vector),
//   - computes the exact product sum S (int16 dot products in one int32 limb, or two
//     limbs of A when the operands are too large for that),
//   - advances the FP64 accumulator of every cell by one group.
// Cells that failed the test are then redone exactly in integer arithmetic.
#include "b200_core.hpp"

#if FP8_X86_64

#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define FP8_TARGET(isa)
#define FP8_INLINE static __forceinline
#else
#define FP8_TARGET(isa) __attribute__((target(isa)))
#define FP8_INLINE static inline __attribute__((always_inline))
#endif

namespace fp8::detail {
namespace {

// Largest window position, in units of the 16-bit products, that fix_cell handles:
// 32 residues below 2^20 sum inside int32.
constexpr int kMaxResidueBits = 20;

// One cell, one group, exactly, from 16-bit operands; the common exact path. It is the
// arithmetic of collapse_group without data-dependent branches, because which cells
// arrive here is close to random: instead of looking for the products that lose bits,
// it takes the residue below the window of all 32.
// `c` and `s` are integer-valued doubles on the 2^-18 grid; `xs` is 0 without products;
// products are (a16 * b16) << shift. Returns false when the window is out of range.
FP8_TARGET("avx2,bmi,bmi2,lzcnt")
FP8_INLINE bool fix_cell(double c, double s, unsigned xs, int shift, __m256i a0, __m256i a1, const int16_t* b16,
                         int64_t& out) {
    const int64_t ci = int64_t(c), si = int64_t(s);
    const int64_t cm = ci >> 63;
    const uint64_t cmag = uint64_t((ci ^ cm) - cm);
    const int ctop = 63 - int(_lzcnt_u64(cmag)); // -1 for a zero carry, which does not anchor
    // The window's least significant bit. Without products (xs == 0) it falls below a
    // 24-bit carry and nothing is dropped; tau <= 0 likewise drops nothing.
    const int tau = std::max(std::max(ctop, int(xs)) - kWindowBits, 0);
    const int64_t cres = int64_t(_bzhi_u64(cmag, unsigned(tau)));
    const int t = std::max(tau - shift, 0);
    if (t > kMaxResidueBits) return false;

    const __m256i even = _mm256_set1_epi32(0xFFFF);
    const __m256i below = _mm256_set1_epi32(int((uint32_t(1) << t) - 1));
    const __m256i b0 = _mm256_load_si256((const __m256i*)b16);
    const __m256i b1 = _mm256_load_si256((const __m256i*)(b16 + 16));
    const __m256i p0 = _mm256_madd_epi16(a0, _mm256_and_si256(b0, even));
    const __m256i p1 = _mm256_madd_epi16(a0, _mm256_andnot_si256(even, b0));
    const __m256i p2 = _mm256_madd_epi16(a1, _mm256_and_si256(b1, even));
    const __m256i p3 = _mm256_madd_epi16(a1, _mm256_andnot_si256(even, b1));
#define FP8_RESIDUE(p) _mm256_sign_epi32(_mm256_and_si256(_mm256_abs_epi32(p), below), p)
    const __m256i r8 = _mm256_add_epi32(_mm256_add_epi32(FP8_RESIDUE(p0), FP8_RESIDUE(p1)),
                                        _mm256_add_epi32(FP8_RESIDUE(p2), FP8_RESIDUE(p3)));
#undef FP8_RESIDUE
    __m128i r4 = _mm_add_epi32(_mm256_castsi256_si128(r8), _mm256_extracti128_si256(r8, 1));
    r4 = _mm_add_epi32(r4, _mm_shuffle_epi32(r4, 0x4E));
    r4 = _mm_add_epi32(r4, _mm_shuffle_epi32(r4, 0x55));
    const int64_t residue = int64_t(_mm_cvtsi128_si32(r4)) << shift;

    const int64_t acc = ci + si - ((cres ^ cm) - cm) - residue;
    // RZ24: keep the top 24 bits of the magnitude.
    const int64_t am = acc >> 63;
    uint64_t mag = uint64_t((acc ^ am) - am);
    const int drop = std::max(40 - int(_lzcnt_u64(mag)), 0);
    mag = (mag >> drop) << drop;
    out = (int64_t(mag) ^ am) - am;
    return true;
}

// 4 + e_a + e_b of the largest product of one cell's group, 0 when every product is
// zero. The operands hold 15 - e per product, 255 for a zero.
FP8_TARGET("avx2,sse4.1")
FP8_INLINE unsigned exact_xs(__m256i a_xp, const uint8_t* b_xp) {
    const __m256i sum = _mm256_adds_epu8(a_xp, _mm256_load_si256((const __m256i*)b_xp));
    __m128i m = _mm_min_epu8(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    m = _mm_min_epu8(m, _mm_srli_epi16(m, 8)); // each word: the smaller of its two bytes
    const unsigned xp_min = unsigned(_mm_cvtsi128_si32(_mm_minpos_epu16(m))) & 0xFFFF;
    return xp_min < 34 ? 34 - xp_min : 0;
}

// One cell, one group, exactly, when the byte test passed: the accumulator loses no
// bits, and among the products only those that pair two low operands (`hits`, never
// empty) can. Their parts below the window come off the 16-bit sum.
FP8_TARGET("bmi,bmi2,lzcnt")
FP8_INLINE int64_t fix_cell_pairs(double c, double s, unsigned xs, int shift, uint32_t hits, const int32_t* a_pairs,
                                  const int16_t* b16) {
    const int64_t ci = int64_t(c);
    const int64_t cm = ci >> 63;
    const int ctop = 63 - int(_lzcnt_u64(uint64_t((ci ^ cm) - cm)));
    const int tau = std::max(std::max(ctop, int(xs)) - kWindowBits, 0);
    const int64_t below = int64_t(_bzhi_u64(~uint64_t(0), unsigned(std::max(tau - shift, 0))));
    int64_t residue = 0;
    do {
        const unsigned u = _tzcnt_u32(hits);
        hits = _blsr_u32(hits);
        int16_t a16;
        std::memcpy(&a16, reinterpret_cast<const char*>(a_pairs) + 2 * u, sizeof a16);
        const int64_t p = int64_t(a16) * b16[u];
        const int64_t pm = p >> 63;
        residue += ((((p ^ pm) - pm) & below) ^ pm) - pm;
    } while (hits);
    const int64_t acc = ci + int64_t(s) - (residue << shift);
    const int64_t am = acc >> 63;
    uint64_t mag = uint64_t((acc ^ am) - am);
    const int drop = std::max(40 - int(_lzcnt_u64(mag)), 0);
    mag = (mag >> drop) << drop;
    return (int64_t(mag) ^ am) - am;
}

// Four e4m3 codes as V = +-sig << (e - 1) in 64-bit lanes.
FP8_TARGET("avx2")
FP8_INLINE __m256i decode4(const uint8_t* codes) {
    int packed;
    std::memcpy(&packed, codes, sizeof packed);
    const __m256i c = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(packed));
    const __m256i ef = _mm256_and_si256(_mm256_srli_epi64(c, 3), _mm256_set1_epi64x(15));
    const __m256i normal = _mm256_cmpgt_epi64(ef, _mm256_setzero_si256()); // -1 unless subnormal
    const __m256i sig =
        _mm256_or_si256(_mm256_and_si256(c, _mm256_set1_epi64x(7)), _mm256_and_si256(normal, _mm256_set1_epi64x(8)));
    const __m256i mag = _mm256_sllv_epi64(sig, _mm256_add_epi64(ef, normal)); // << (max(ef, 1) - 1)
    const __m256i neg = _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_srli_epi64(c, 7));
    return _mm256_sub_epi64(_mm256_xor_si256(mag, neg), neg);
}

// The general exact path, at full operand precision from the e4m3 codes: operands
// wider than 16 bits, or a window far above the products. Same arithmetic as fix_cell
// in 64-bit lanes; `av` is the decoded A row group.
FP8_TARGET("avx2,bmi,bmi2,lzcnt")
FP8_INLINE int64_t fix_cell_wide(double c, unsigned xs, const __m256i* av, const uint8_t* b_codes) {
    const int64_t ci = int64_t(c);
    const int64_t cm = ci >> 63;
    const uint64_t cmag = uint64_t((ci ^ cm) - cm);
    const int ctop = 63 - int(_lzcnt_u64(cmag));
    const int tau = std::max(std::max(ctop, int(xs)) - kWindowBits, 0);
    const int64_t cres = int64_t(_bzhi_u64(cmag, unsigned(tau)));
    const __m256i below = _mm256_set1_epi64x(int64_t(_bzhi_u64(~uint64_t(0), unsigned(tau))));
    const __m256i zero = _mm256_setzero_si256();
    __m256i kept = zero; // sum of the products with the bits below the window dropped
    for (int i = 0; i < 8; ++i) {
        const __m256i w = _mm256_mul_epi32(av[i], decode4(b_codes + 4 * i));
        const __m256i wm = _mm256_cmpgt_epi64(zero, w);
        const __m256i mag = _mm256_andnot_si256(below, _mm256_sub_epi64(_mm256_xor_si256(w, wm), wm));
        kept = _mm256_add_epi64(kept, _mm256_sub_epi64(_mm256_xor_si256(mag, wm), wm));
    }
    const __m128i k2 = _mm_add_epi64(_mm256_castsi256_si128(kept), _mm256_extracti128_si256(kept, 1));
    const int64_t acc = ci - ((cres ^ cm) - cm) + _mm_cvtsi128_si64(k2) + _mm_extract_epi64(k2, 1);
    const int64_t am = acc >> 63;
    uint64_t mag = uint64_t((acc ^ am) - am);
    const int drop = std::max(40 - int(_lzcnt_u64(mag)), 0);
    mag = (mag >> drop) << drop;
    return (int64_t(mag) ^ am) - am;
}

} // namespace

#define FP8_KERNEL_NAME run_unit_avx2
#define FP8_KERNEL_TARGET "avx2,fma,bmi,bmi2,lzcnt,popcnt"
#define FP8_DP(acc, x, y) _mm256_add_epi32(acc, _mm256_madd_epi16(x, y))
#include "b200_kernel_avx2.inc"
#undef FP8_KERNEL_NAME
#undef FP8_KERNEL_TARGET
#undef FP8_DP

#define FP8_KERNEL_NAME run_unit_avxvnni
#define FP8_KERNEL_TARGET "avx2,fma,bmi,bmi2,lzcnt,popcnt,avxvnni"
#define FP8_DP(acc, x, y) _mm256_dpwssd_avx_epi32(acc, x, y)
#include "b200_kernel_avx2.inc"
#undef FP8_KERNEL_NAME
#undef FP8_KERNEL_TARGET
#undef FP8_DP

} // namespace fp8::detail

#else // !FP8_X86_64

// Never entered: isa_available() offers only the scalar path on other CPUs.
namespace fp8::detail {
void run_unit_avx2(UnitArgs&) {}
void run_unit_avxvnni(UnitArgs&) {}
} // namespace fp8::detail

#endif
