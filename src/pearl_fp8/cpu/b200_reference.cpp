// Literal port of the protocol's B200 replay: pearl, zk-pow/src/v4/api/utils.rs
// (`GFloat`, `multiply_fp8_to_gfloat`, `windowed_group_sum`, `matmul_fp8_windowed`),
// commit 1dd75a52 on branch fp8-scheme. Structure and names follow the Rust source so
// the two can be read side by side; where the Rust code panics this returns false.
#include "b200_gemm.hpp"

#include <bit>
#include <cmath>
#include <cstring>

namespace fp8 {
namespace {

constexpr int32_t kFp32MinNonzeroExponent = -126;
constexpr size_t kMmaGroupProducts = 32;
constexpr int32_t kB200Fp8Width = 26; // 25 fractional bits below the anchor
constexpr int32_t kProductZeroExp = -139;

// `exponent` is signed so a zero term can carry a sentinel below any real exponent.
// A GFloat is zero iff `significand == 0`.
struct GFloat {
    bool sign;
    int32_t exponent;
    uint32_t significand;
};

bool gfloat_from_f32(float value, GFloat& out) {
    if (!std::isfinite(value)) return false;
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const bool sign = (bits >> 31) != 0;
    const int32_t exponent = int32_t((bits >> 23) & 0xFF);
    const uint32_t significand = bits & 0x7FFFFF;
    if (exponent == 0 && significand == 0) {
        out = {sign, -133, 0};
        return true;
    }
    // Subnormals keep their denormalised significand at the scale of exponent field 1.
    if (exponent != 0) out = {sign, exponent - 127, 0x800000u | significand};
    else out = {sign, 1 - 127, significand};
    return true;
}

bool gfloat_to_f32(const GFloat& val, float& out) {
    if (val.significand == 0) {
        out = std::bit_cast<float>(uint32_t(val.sign) << 31);
        return true;
    }
    int32_t exponent = val.exponent + 127;
    if ((val.significand & 0x800000u) == 0) exponent -= 1;
    if (exponent < 0) return false;
    const uint32_t bits = uint32_t(val.sign) << 31 | (uint32_t(exponent) & 0xFF) << 23 | (val.significand & 0x7FFFFF);
    out = std::bit_cast<float>(bits);
    return std::isfinite(out);
}

GFloat multiply_fp8_to_gfloat(uint8_t a, uint8_t b) {
    const bool sign_a = (a >> 7) & 1, sign_b = (b >> 7) & 1;
    uint32_t exp_a = (a >> 3) & 0x0F, exp_b = (b >> 3) & 0x0F;
    const uint32_t significand_a = exp_a != 0 ? ((a & 7u) | 8u) : (a & 7u);
    const uint32_t significand_b = exp_b != 0 ? ((b & 7u) | 8u) : (b & 7u);
    if (exp_a == 0) exp_a = 1;
    if (exp_b == 0) exp_b = 1;
    const uint32_t result_significand = (significand_a * significand_b) << 17;
    if (result_significand == 0) return {sign_a != sign_b, kProductZeroExp, 0};
    // The stored exponent is intentionally unnormalised.
    return {sign_a != sign_b, int32_t(exp_a) + int32_t(exp_b) - 14, result_significand};
}

// One hardware accumulation group: align every non-zero term to the largest stored
// exponent, truncate each toward zero to the window, sum exactly, renormalise.
GFloat windowed_group_sum(const GFloat* values, size_t count) {
    constexpr int32_t significand_width = kB200Fp8Width;
    constexpr uint32_t diff = uint32_t(significand_width - 24);
    const auto signed_zero = [](bool sign) { return GFloat{sign, kProductZeroExp, 0}; };

    bool any = false;
    int32_t max_exponent = 0;
    for (size_t i = 0; i < count; ++i) {
        if (values[i].significand == 0) continue;
        if (!any || values[i].exponent > max_exponent) max_exponent = values[i].exponent;
        any = true;
    }
    if (!any) return signed_zero(false);

    int64_t acc = 0;
    for (size_t i = 0; i < count; ++i) {
        const GFloat& v = values[i];
        if (v.significand == 0) continue;
        const int32_t shift = max_exponent - v.exponent;
        if (shift >= 32) continue; // fully shifted out
        const int64_t aligned = int64_t((v.significand << diff) >> shift);
        acc += v.sign ? -aligned : aligned;
    }

    const bool sign = acc < 0;
    uint32_t significand = uint32_t(acc < 0 ? -acc : acc);
    if (significand == 0) return signed_zero(sign);

    const int32_t width = int32_t(std::bit_width(significand));
    int32_t exponent = max_exponent + width - significand_width;
    if (width > significand_width) significand >>= uint32_t(width - significand_width);
    else significand <<= uint32_t(significand_width - width);
    if (exponent < kFp32MinNonzeroExponent) {
        const int32_t shift = kFp32MinNonzeroExponent - exponent;
        significand = shift >= 32 ? 0 : significand >> shift;
        exponent = kFp32MinNonzeroExponent;
    }
    significand >>= diff;
    if (significand == 0) return signed_zero(sign); // a negative sum that vanishes stays -0
    return {sign, exponent, significand};
}

} // namespace

bool b200_matmul_reference(const uint8_t* a, const uint8_t* b, const float* carry, float* c, size_t m, size_t n,
                           size_t k) {
    constexpr size_t group_size = kMmaGroupProducts + 1; // the carry plus 32 fresh products
    GFloat accumulator[group_size];
    for (size_t i = 0; i < m; ++i) {
        const uint8_t* a_row = a + i * k;
        for (size_t j = 0; j < n; ++j) {
            const uint8_t* b_col = b + j * k;
            float value;
            // One rank-32 group needs no carry slot; the result's zero is canonicalised.
            if (k == kMmaGroupProducts && carry == nullptr) {
                for (size_t u = 0; u < k; ++u) accumulator[u] = multiply_fp8_to_gfloat(a_row[u], b_col[u]);
                if (!gfloat_to_f32(windowed_group_sum(accumulator, k), value)) return false;
                c[i * n + j] = value == 0.0f ? 0.0f : value;
                continue;
            }
            if (!gfloat_from_f32(carry ? carry[i * n + j] : 0.0f, accumulator[0])) return false;
            size_t used = 1;
            for (size_t g = 0; g < k; g += kMmaGroupProducts) {
                const size_t len = k - g < kMmaGroupProducts ? k - g : kMmaGroupProducts;
                for (size_t u = 0; u < len; ++u)
                    accumulator[1 + u] = multiply_fp8_to_gfloat(a_row[g + u], b_col[g + u]);
                used = len + 1;
                if (used == group_size) {
                    if (!gfloat_to_f32(windowed_group_sum(accumulator, group_size), value)) return false;
                    gfloat_from_f32(value, accumulator[0]);
                    used = 1;
                }
            }
            // The final, possibly partial, group. When k is a multiple of 32 this re-sums
            // the lone carry: the identity, except that a zero of either sign becomes +0.
            if (!gfloat_to_f32(windowed_group_sum(accumulator, used), value)) return false;
            c[i * n + j] = value;
        }
    }
    return true;
}

} // namespace fp8
