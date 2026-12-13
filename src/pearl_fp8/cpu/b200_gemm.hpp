// CPU implementation of the Pearl V4 ("FP8") matmul for the BLACKWELL device: e4m3 x e4m3
// products accumulated exactly as the B200 tensor core does, bit for bit.
//
// Device arithmetic (zk-pow/src/v4/api/utils.rs, `B200`): products are consumed in
// groups of 32 together with the running FP32 accumulator. Each group is aligned to its
// largest stored exponent, every term is truncated toward zero to 25 fractional bits
// below that anchor, the terms are summed exactly and the sum is rounded toward zero to
// FP32. See README.md for how this is evaluated with integer and FP64 SIMD.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace fp8 {

enum class Isa { Auto, Scalar, Avx2, AvxVnni };

struct GemmStats {
    uint64_t cell_groups = 0; // output cells x 32-product groups
    uint64_t fixups = 0;      // of those, resolved outside the vector fast path
    uint64_t wide = 0;        // of those, with operands that do not fit 16 bits
};

struct GemmOptions {
    Isa isa = Isa::Auto;
    int threads = 0;            // 0: OpenMP default
    GemmStats* stats = nullptr; // filled by the SIMD paths
};

// The second operand, packed once and reusable against any number of A matrices.
// `b` is n x k row-major e4m3 codes: row j is column j of the logical right operand.
class PackedB {
public:
    PackedB(const uint8_t* b, size_t n, size_t k, int threads = 0);
    ~PackedB();
    PackedB(PackedB&&) noexcept;
    PackedB& operator=(PackedB&&) noexcept;

    size_t n() const;
    size_t k() const;
    size_t packed_bytes() const;

    struct Impl;
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// c[i * n + j] = B200 accumulation of sum_u a[i * k + u] * b[j * k + u], k ascending.
// `a` is m x k row-major e4m3 codes. `carry`, when not null, is the m x n FP32 carry-in.
// Returns false for a non-finite carry-in, an overflow to a non-finite FP32, or
// k > 2^20; `c` is unspecified then.
bool b200_matmul(const uint8_t* a, size_t m, const PackedB& b, const float* carry, float* c,
                 const GemmOptions& options = {});

// Convenience form that packs `b` (n x k) for this one call.
bool b200_matmul(const uint8_t* a, const uint8_t* b, const float* carry, float* c, size_t m, size_t n, size_t k,
                 const GemmOptions& options = {});

// Literal port of the protocol's replay (`matmul_fp8_windowed` at the B200 window
// width). Slow; this is the definition the other paths are tested against.
bool b200_matmul_reference(const uint8_t* a, const uint8_t* b, const float* carry, float* c, size_t m, size_t n,
                           size_t k);

bool isa_available(Isa isa);
Isa best_isa();
const char* isa_name(Isa isa);

} // namespace fp8
