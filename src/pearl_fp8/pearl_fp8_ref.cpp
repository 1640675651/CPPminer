// Bit-exact port of upstream V4 B200 FP8 arithmetic (see pearl_fp8_ref.hpp).
#include "pearl_fp8_ref.hpp"

#include <cmath>
#include <cstring>

namespace pearl_fp8 {
namespace {

// Upstream GFloat: value = significand * 2^(exponent - 23); zero iff
// significand == 0 (exponent is then a sentinel).
struct GFloat {
    bool sign;
    int exponent;
    uint32_t significand;
};

constexpr int kProductZeroExp = -139;  // FP8_PRODUCT_ZERO_EXP
constexpr int kFp32MinExp = -126;
constexpr int kB200Width = 26;         // B200_FP8_WIDTH
constexpr int kBaseSig = 24;

uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

GFloat from_bits(uint32_t bits) {
    const bool sign = bits >> 31;
    const int field = int((bits >> 23) & 0xff);
    const uint32_t frac = bits & 0x7fffff;
    if(field == 0 && frac == 0) return {sign, -133, 0};
    if(field != 0) return {sign, field - 127, 0x800000u | frac};
    return {sign, 1 - 127, frac};
}

// Returns false on a non-finite result (upstream panics).
bool to_bits(const GFloat &g, uint32_t &out) {
    if(g.significand == 0){ out = uint32_t(g.sign) << 31; return true; }
    int exponent = g.exponent + 127;
    if((g.significand & 0x800000u) == 0) exponent -= 1;
    if(exponent < 0 || exponent >= 255) return false;
    out = (uint32_t(g.sign) << 31) | (uint32_t(exponent & 0xff) << 23) | (g.significand & 0x7fffffu);
    return true;
}

GFloat product(uint8_t a, uint8_t b) {
    const bool sign = ((a ^ b) >> 7) & 1;
    int ea = (a >> 3) & 15, eb = (b >> 3) & 15;
    const uint32_t sa = (a & 7) | (ea ? 8u : 0u);
    const uint32_t sb = (b & 7) | (eb ? 8u : 0u);
    if(!ea) ea = 1;
    if(!eb) eb = 1;
    const uint32_t sig = (sa * sb) << 17;
    if(!sig) return {sign, kProductZeroExp, 0};
    return {sign, ea + eb - 14, sig};
}

struct ProductTable {
    GFloat t[256][256];
    ProductTable() {
        for(int a = 0; a < 256; ++a)
            for(int b = 0; b < 256; ++b) t[a][b] = product(uint8_t(a), uint8_t(b));
    }
};
const ProductTable &products() { static const ProductTable table; return table; }

// windowed_group_sum at B200 width (26 > 24: left shift by 2).
GFloat group_sum(const GFloat *v, int count) {
    const uint32_t diff = kB200Width - kBaseSig;
    bool any = false;
    int max_exp = 0;
    for(int i = 0; i < count; ++i){
        if(!v[i].significand) continue;
        if(!any || v[i].exponent > max_exp) max_exp = v[i].exponent;
        any = true;
    }
    if(!any) return {false, kProductZeroExp, 0};
    int64_t acc = 0;
    for(int i = 0; i < count; ++i){
        if(!v[i].significand) continue;
        const int shift = max_exp - v[i].exponent;
        if(shift >= 32) continue;
        const uint32_t shifted = v[i].significand << diff;
        const int64_t aligned = int64_t(shifted >> shift);
        acc += v[i].sign ? -aligned : aligned;
    }
    const bool sign = acc < 0;
    uint64_t mag = acc < 0 ? uint64_t(-acc) : uint64_t(acc);
    uint32_t significand = uint32_t(mag);  // upstream: unsigned_abs() as u32
    if(!significand) return {sign, kProductZeroExp, 0};
    int width = 32;
    while(width > 0 && !(significand >> (width - 1))) --width;
    int exponent = max_exp + width - kB200Width;
    if(width > kB200Width) significand >>= uint32_t(width - kB200Width);
    else significand <<= uint32_t(kB200Width - width);
    if(exponent < kFp32MinExp){
        const int shift = kFp32MinExp - exponent;
        significand = shift >= 32 ? 0 : significand >> shift;
        exponent = kFp32MinExp;
    }
    significand >>= diff;
    if(!significand) return {sign, kProductZeroExp, 0};
    return {sign, exponent, significand};
}

bool matmul(const uint8_t *a, const uint8_t *b, const uint32_t *carry, uint32_t *out,
            int m, int n, int k, std::vector<std::vector<uint32_t>> *partials) {
    const ProductTable &tab = products();
    GFloat acc[kGroupProducts + 1];
    for(int i = 0; i < m; ++i){
        const uint8_t *ar = a + size_t(i) * k;
        for(int j = 0; j < n; ++j){
            const uint8_t *br = b + size_t(j) * k;
            std::vector<uint32_t> cell;
            // k == 32 fast path: identical result, signed zero canonicalized.
            uint32_t init = carry ? carry[size_t(i) * n + j] : 0u;
            if(((init >> 23) & 0xff) == 0xff) return false;
            acc[0] = from_bits(init);
            int used = 1;
            for(int g = 0; g < k; g += kGroupProducts){
                const int len = k - g < kGroupProducts ? k - g : kGroupProducts;
                for(int u = 0; u < len; ++u) acc[1 + u] = tab.t[ar[g + u]][br[g + u]];
                used = len + 1;
                if(used == kGroupProducts + 1){
                    uint32_t bits;
                    if(!to_bits(group_sum(acc, used), bits)) return false;
                    if(partials) cell.push_back(bits);
                    acc[0] = from_bits(bits);
                    used = 1;
                }
            }
            uint32_t final_bits;
            if(!to_bits(group_sum(acc, used), final_bits)) return false;
            if(partials && used > 1) cell.push_back(final_bits);
            if(out) out[size_t(i) * n + j] = final_bits;
            if(partials) partials->push_back(std::move(cell));
        }
    }
    return true;
}

}  // namespace

float fp8_to_f32(uint8_t x) {
    const int field = (x >> 3) & 15;
    const int frac = x & 7;
    const float mag = field ? std::ldexp(float(8 + frac), field - 7 - 3)
                            : std::ldexp(float(frac), -9);
    return (x & 0x80) ? -mag : mag;
}

int f32_to_fp8(float x) {
    const uint32_t bits_all = f2u(x);
    if(((bits_all >> 23) & 0xff) == 0xff) return -1;
    const uint8_t sign = (bits_all >> 31) ? 0x80 : 0;
    const float m = std::fabs(x);
    const uint32_t bits = f2u(m);
    const int e = int(bits >> 23) - 127;
    uint8_t magnitude;
    if(e < -6){
        magnitude = uint8_t(std::nearbyint(m * 512.0f));  // default mode: ties to even
    } else {
        uint32_t exp = uint32_t(e + 7);
        const uint32_t fm = bits & 0x7fffff;
        uint32_t mant = fm >> 20;
        const uint32_t rem = fm & 0xfffff;
        if(rem > 0x80000 || (rem == 0x80000 && (mant & 1))){
            if(++mant == 8){ mant = 0; ++exp; }
        }
        magnitude = (exp > 15 || (exp == 15 && mant >= 7)) ? 0x7e : uint8_t((exp << 3) | mant);
    }
    return sign | magnitude;
}

bool b200_matmul(const uint8_t *a, const uint8_t *b, const uint32_t *carry,
                 uint32_t *out, int m, int n, int k) {
    return matmul(a, b, carry, out, m, n, k, nullptr);
}

bool b200_matmul_partials(const uint8_t *a, const uint8_t *b, int m, int n, int k,
                          std::vector<std::vector<uint32_t>> &partials) {
    partials.clear();
    return matmul(a, b, nullptr, nullptr, m, n, k, &partials);
}

void tile_fold(const uint32_t *tile_bits, int tile_elems, uint8_t out[64]) {
    const int per_lane = tile_elems / kJackpotEntries;
    for(int lane = 0; lane < kJackpotEntries; ++lane){
        uint32_t v = 0;
        for(int i = 0; i < per_lane; ++i){
            const uint32_t x = v * 0x9E3779B1u + tile_bits[lane * per_lane + i];
            v = (x << 13) | (x >> 19);
        }
        for(int byte = 0; byte < 4; ++byte) out[lane * 4 + byte] = uint8_t(v >> (8 * byte));
    }
}

}  // namespace pearl_fp8
