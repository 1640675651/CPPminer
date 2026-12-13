// Pearl V4 dense scan on the CPU: exact B200 FP8 GEMM
// (src/pearl_fp8/cpu, AVX-VNNI / AVX2 / scalar), host operand
// preparation and the V4 ticket fold + keyed BLAKE3 lottery.
//
// Operand preparation is the CPU form of src/opencl/kernels/cp_fp8_v4prep.cl
// (itself a port of src/cuda/cp_fp8_prepare.cuh): noise line i of (side,
// factor) is the keyed BLAKE3 of {side, factor, i LE32, 0...}; operand cell
// (r, c) = strip(E4M3(fma(beta, B200dot32(E[r], F[c]), signal))), the strip
// coin taken from the FP32 bits of cell (r, c & ~3). The rank-32 dots are a
// B200 GEMM with K = 32, done by the same engine.
#include "cp_fp8_cpu.h"
#include "cpu/b200_gemm.hpp"
#include "pearl_fp8_ref.hpp"

extern "C" {
#include "blake3.h"
}

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int fail(char* error, size_t size, int rc, const char* fmt, ...)
{
    if(error && size){
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return rc;
}

uint32_t f2u(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
float u2f(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }

uint32_t bf16_rn_bits(uint32_t b) { return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; }
float bf16_rn(float x) { return u2f(bf16_rn_bits(f2u(x))); }

// FP32 -> E4M3, round to nearest even, |x| >= 448 saturates to 448. Finite input.
uint32_t e4m3_satfinite(float x)
{
    const uint32_t b = f2u(x);
    const uint32_t sign = (b >> 24) & 0x80u;
    const uint32_t a = b & 0x7fffffffu;
    if(a >= 0x43e00000u) return sign | 0x7eu;
    if(a < 0x00800000u) return sign;  // zero or denormal: far below 2^-10
    const int e = int(a >> 23) - 127;
    const uint32_t mant = (a & 0x7fffffu) | 0x800000u;  // value = mant * 2^(e-23)
    int ee = std::max(e, -6);                            // E4M3 quantum 2^(ee-3)
    const int sh = ee - e + 20;
    uint32_t n = 0;
    if(sh < 32){
        n = mant >> sh;
        const uint32_t rem = mant & ((1u << sh) - 1u), hf = 1u << (sh - 1);
        if(rem > hf || (rem == hf && (n & 1u))) ++n;
    }
    if(n >= 16u){ n = 8u; ++ee; }
    return sign | (n < 8u ? n : (uint32_t(ee + 7) << 3) | (n - 8u));
}

// bf16(8192 / bf16(floor(sqrt(square)))), with correctly rounded division.
float line_scale(uint32_t square)
{
    uint32_t root = uint32_t(std::sqrt(double(square)));
    while(uint64_t(root) * root > square) --root;
    while(uint64_t(root + 1) * (root + 1) <= square) ++root;
    const uint32_t rb = bf16_rn_bits(f2u(float(root)));  // root >= 181, normal
    const uint32_t mr = ((rb >> 16) & 0x7fu) | 0x80u;     // bf16 value = mr * 2^er
    const int er = int((rb >> 23) & 255u) - 127 - 7;
    uint32_t q = 0x80000000u / mr;
    const uint32_t rem = 0x80000000u - q * mr;
    if(2u * rem > mr) ++q;
    return bf16_rn(std::ldexp(float(q), 13 - er - 31));
}

// count lines x 32 E4M3 codes.
void noise_lines(const uint8_t key[32], uint32_t side, uint32_t factor, uint32_t count, uint8_t* lines)
{
#pragma omp parallel for schedule(static) if(count > 256)
    for(int line = 0; line < int(count); ++line){
        uint8_t block[64]{};
        block[0] = uint8_t(side);
        block[1] = uint8_t(factor);
        const uint32_t l = uint32_t(line);
        block[2] = uint8_t(l); block[3] = uint8_t(l >> 8); block[4] = uint8_t(l >> 16); block[5] = uint8_t(l >> 24);
        blake3_hasher h;
        blake3_hasher_init_keyed(&h, key);
        blake3_hasher_update(&h, block, 64);
        uint8_t draw[32];
        blake3_hasher_finalize(&h, draw, 32);
        uint32_t sum = 0;
        for(int j = 0; j < 32; ++j){
            const uint32_t mag = 1u + (draw[j] & 127u);
            sum += mag * mag;
        }
        const float scale = line_scale(sum * 1024u);
        for(int j = 0; j < 32; ++j){
            const float mag = float((draw[j] & 127u) + 1u);
            const float entry = bf16_rn((draw[j] & 128u ? -mag : mag) * scale);  // product exact
            lines[size_t(line) * 32 + j] = uint8_t(e4m3_satfinite(entry));
        }
    }
}

uint32_t strip(float x, bool coin, uint32_t threshold, uint32_t exponent)
{
    const uint32_t code = e4m3_satfinite(x);
    if(coin && (code & 127u) < threshold) return (code & 0x87u) | (exponent << 3) | 1u;
    return code;
}

struct Quant {
    float beta = 0, signal = 0;
    uint32_t threshold = 0, exponent = 0;
    bool operator==(const Quant& o) const
    {
        return beta == o.beta && signal == o.signal && threshold == o.threshold && exponent == o.exponent;
    }
};

// rows x k operand from E (rows x 32) and F (k x 32). is_b: the signal sits in
// the second half of K (A: first half); k/2 is a multiple of 16.
bool operand(const uint8_t* e, const fp8::PackedB& f, uint32_t rows, uint32_t k, const Quant& q, bool is_b,
             uint8_t* out, const fp8::GemmOptions& gopt)
{
    constexpr uint32_t chunk = 1024;
    std::vector<float> dot(size_t(std::min(rows, chunk)) * k);
    for(uint32_t r0 = 0; r0 < rows; r0 += chunk){
        const uint32_t nr = std::min(chunk, rows - r0);
        if(!fp8::b200_matmul(e + size_t(r0) * 32, nr, f, nullptr, dot.data(), gopt)) return false;
#pragma omp parallel for schedule(static) if(nr > 64)
        for(int r = 0; r < int(nr); ++r){
            const float* d = dot.data() + size_t(r) * k;
            uint8_t* o = out + size_t(r0 + r) * k;
            for(uint32_t c = 0; c < k; c += 4){
                const float s = ((c >= k / 2) == is_b) ? q.signal : 0.0f;
                bool coin = false;
                for(uint32_t j = 0; j < 4; ++j){
                    const float x = std::fma(q.beta, d[c + j], s);
                    if(j == 0) coin = ((f2u(x) >> 8) & 127u) < 112u;
                    o[c + j] = uint8_t(strip(x, coin, q.threshold, q.exponent));
                }
            }
        }
    }
    return true;
}

bool le_leq(const uint8_t* x, const uint8_t* bound)
{
    for(int i = 31; i >= 0; --i) if(x[i] != bound[i]) return x[i] < bound[i];
    return true;
}

int env_threads()
{
    const char* t = std::getenv("CP_FP8_CPU_THREADS");
    return t ? std::max(0, std::atoi(t)) : 0;
}

} // namespace

struct CpFp8CpuPrepared {
    uint32_t m = 0, n = 0, k = 0;
    bool ready = false, b_ready = false;
    uint8_t b_key[32]{};
    Quant quant;
    fp8::GemmOptions gopt;
    std::vector<uint8_t> a, bt;       // m x k, n x k operands
    std::unique_ptr<fp8::PackedB> packed_b, packed_fa;  // B; F_A lines (k x 32, from the B key)
    std::vector<float> cells;         // scan band
};

namespace {

int prepare_impl(CpFp8CpuPrepared* p, const CpFp8PrepInput* input, float signal, bool poshalf,
                 uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(!p) return fail(error, error_size, CP_FP8_CUDA_ERROR, "missing CPU preparation state");
    p->ready = false;
    if(!input || !m || !n || m >= (1u << 24) || n > (1u << 24) || k < 1024 || k > 65536 || k % 32)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 preparation shape");
    if(!(input->beta > 0 && std::isfinite(input->beta)) ||
       !(input->scaled_rms >= 4 && std::isfinite(input->scaled_rms)) ||
       input->strip_exp > 15 || input->strip_threshold > 126 ||
       (poshalf && !(signal > 0 && std::isfinite(signal))))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 quantization constants");
    const Quant q{input->beta, poshalf ? signal : 0.0f, input->strip_threshold, input->strip_exp};
    try {
        const bool reuse_b = p->b_ready && p->n == n && p->k == k && !std::memcmp(p->b_key, input->b_line_key, 32) &&
                             p->quant == q;
        if(!reuse_b){
            p->b_ready = false;
            p->packed_b.reset();
            p->packed_fa.reset();
            std::vector<uint8_t> e_b(size_t(n) * 32), f_b(size_t(k) * 32), f_a(size_t(k) * 32);
            noise_lines(input->b_line_key, 1, 0, n, e_b.data());
            noise_lines(input->b_line_key, 1, 1, k, f_b.data());
            noise_lines(input->b_line_key, 0, 1, k, f_a.data());
            p->packed_fa = std::make_unique<fp8::PackedB>(f_a.data(), k, 32, p->gopt.threads);
            const fp8::PackedB fb(f_b.data(), k, 32, p->gopt.threads);
            p->bt.resize(size_t(n) * k);
            if(!operand(e_b.data(), fb, n, k, q, true, p->bt.data(), p->gopt))
                return fail(error, error_size, CP_FP8_CUDA_ERROR, "B operand GEMM failed");
            p->packed_b = std::make_unique<fp8::PackedB>(p->bt.data(), n, k, p->gopt.threads);
            p->n = n;
            p->k = k;
            p->quant = q;
            std::memcpy(p->b_key, input->b_line_key, 32);
            p->b_ready = true;
        }
        std::vector<uint8_t> e_a(size_t(m) * 32);
        noise_lines(input->a_line_key, 0, 0, m, e_a.data());
        p->a.resize(size_t(m) * k);
        if(!operand(e_a.data(), *p->packed_fa, m, k, q, false, p->a.data(), p->gopt))
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "A operand GEMM failed");
    } catch(const std::bad_alloc&){
        p->b_ready = false;
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "out of host memory for %u x %u x %u operands", m, n, k);
    }
    p->m = m;
    p->ready = true;
    return CP_FP8_CUDA_OK;
}

} // namespace

extern "C" int cp_fp8_cpu_create(int device, CpFp8CpuPrepared** out, char* error, size_t error_size)
{
    (void)device;
    if(error && error_size) error[0] = '\0';
    if(!out) return fail(error, error_size, CP_FP8_CUDA_ERROR, "missing CPU preparation output");
    *out = nullptr;
    auto* p = new(std::nothrow) CpFp8CpuPrepared;
    if(!p) return fail(error, error_size, CP_FP8_CUDA_ERROR, "allocating CPU preparation state");
    p->gopt.isa = fp8::Isa::Auto;
    p->gopt.threads = env_threads();
    *out = p;
    return CP_FP8_CUDA_OK;
}

extern "C" int cp_fp8_cpu_prepare(CpFp8CpuPrepared* p, const CpFp8PrepInput* input,
                                  uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_impl(p, input, 0.0f, false, m, n, k, error, error_size);
}

extern "C" int cp_fp8_cpu_prepare_poshalf(CpFp8CpuPrepared* p, const CpFp8HalfPrepInput* input,
                                          uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_impl(p, input ? &input->base : nullptr, input ? input->signal_scale : 0.0f, true,
                        m, n, k, error, error_size);
}

extern "C" int cp_fp8_cpu_scan_prepared(CpFp8CpuPrepared* p, uint32_t h, uint32_t w,
                                        const uint8_t key[32], const uint8_t target_le[32],
                                        uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                                        uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    if(found) *found = 0;
    if(error && error_size) error[0] = '\0';
    if(!p || !p->ready) return fail(error, error_size, CP_FP8_CUDA_ERROR, "CPU operands have not been prepared");
    if(!found || !key || !target_le || (capacity && !hits))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid CPU scan buffer");
    const uint64_t cells_per_tile = uint64_t(h) * w;
    if(!h || !w || cells_per_tile < 16 || cells_per_tile > 4096 || cells_per_tile % 16 || p->m < h || p->n < w)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 lottery tile dimensions");
    const uint32_t tile_cols = p->n / w;
    const uint64_t tiles = uint64_t(p->m / h) * tile_cols;
    if(first_tile > tiles || tile_count > tiles - first_tile || tile_count > UINT32_MAX)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "scan range exceeds the matrix or per-call tile limit");
    if(!tile_count) return CP_FP8_CUDA_OK;

    // Row bands of whole tile rows, about 8M output cells each.
    const uint64_t last = first_tile + tile_count;
    const uint32_t tr0 = uint32_t(first_tile / tile_cols), tr1 = uint32_t((last - 1) / tile_cols);
    const uint32_t band_tiles = uint32_t(std::max<uint64_t>(1, (uint64_t(8) << 20) / (uint64_t(h) * p->n)));
    std::atomic<uint32_t> count{0};
    try {
        p->cells.resize(size_t(std::min(band_tiles, tr1 - tr0 + 1)) * h * p->n);
    } catch(const std::bad_alloc&){
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "out of host memory for the scan band");
    }
    for(uint32_t t0 = tr0; t0 <= tr1; t0 += band_tiles){
        const uint32_t nt = std::min(band_tiles, tr1 - t0 + 1);
        float* c = p->cells.data();
        if(!fp8::b200_matmul(p->a.data() + size_t(t0) * h * p->k, size_t(nt) * h, *p->packed_b, nullptr, c, p->gopt))
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "CPU B200 GEMM failed (non-finite accumulator)");
        const uint64_t b_first = std::max<uint64_t>(first_tile, uint64_t(t0) * tile_cols);
        const uint64_t b_last = std::min<uint64_t>(last, uint64_t(t0 + nt) * tile_cols);
        const int span = int(b_last - b_first);
#pragma omp parallel for schedule(static)
        for(int i = 0; i < span; ++i){
            const uint64_t t = b_first + uint64_t(i);
            const uint32_t row = uint32_t(t / tile_cols) * h, col = uint32_t(t % tile_cols) * w;
            uint32_t tile[4096];
            for(uint32_t r = 0; r < h; ++r){
                const float* src = c + size_t(row - t0 * h + r) * p->n + col;
                for(uint32_t j = 0; j < w; ++j){
                    const uint32_t bits = f2u(src[j]);
                    tile[r * w + j] = bits == 0x80000000u ? 0u : bits;  // final re-sum turns -0 into +0
                }
            }
            uint8_t msg[64], digest[32];
            pearl_fp8::tile_fold(tile, int(cells_per_tile), msg);
            blake3_hasher hs;
            blake3_hasher_init_keyed(&hs, key);
            blake3_hasher_update(&hs, msg, 64);
            blake3_hasher_finalize(&hs, digest, 32);
            if(le_leq(digest, target_le)){
                const uint32_t slot = count.fetch_add(1);
                if(slot < capacity){
                    hits[slot].row = row;
                    hits[slot].col = col;
                    std::memcpy(hits[slot].hash, digest, 32);
                }
            }
        }
    }
    *found = count.load();
    // Threads report in any order; give the worker the lowest tiles first.
    std::sort(hits, hits + std::min(*found, capacity), [](const CpFp8CudaHit& x, const CpFp8CudaHit& y) {
        return x.row != y.row ? x.row < y.row : x.col < y.col;
    });
    return CP_FP8_CUDA_OK;
}

extern "C" void cp_fp8_cpu_destroy(CpFp8CpuPrepared* p) { delete p; }

extern "C" int cp_fp8_cpu_prepared_operands(CpFp8CpuPrepared* p, uint8_t* a, uint8_t* bt, char* error, size_t error_size)
{
    if(error && error_size) error[0] = 0;
    if(!p || !p->ready || !a || !bt) return fail(error, error_size, CP_FP8_CUDA_ERROR, "no prepared operands");
    std::memcpy(a, p->a.data(), p->a.size());
    std::memcpy(bt, p->bt.data(), p->bt.size());
    return CP_FP8_CUDA_OK;
}

extern "C" const char* cp_fp8_cpu_isa(void) { return fp8::isa_name(fp8::best_isa()); }
