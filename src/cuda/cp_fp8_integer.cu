#include "cp_fp8_cuda.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cstring>
#include <new>
#include "cp_blake3_device.cuh"

namespace
{
#include "cp_fp8_scan_common.cuh"
#include "cp_fp8_integer_engine.cuh"

// A preparation dot has one group of 32 and zero carry. Match the B200
// truncation window before its single round toward zero onto the FP32 grid.
__device__ float noise_dot(const uint8_t* a, const uint8_t* b)
{
    int xs = 0;
    for (int i = 0; i < 32; ++i) {
        if ((a[i] & 127) && (b[i] & 127))
            xs = max(xs, 4 + max(1, int(a[i] & 127) >> 3) + max(1, int(b[i] & 127) >> 3));
    }
    const int tau = max(xs - kWindowBits, 0);
    long long sum = 0;
    for (int i = 0; i < 32; ++i) {
        int av, bv;
        decode_e4m3(a[i], av);
        decode_e4m3(b[i], bv);
        const long long product = (long long)av * bv;
        sum += product < 0 ? -((-product) >> tau) : product >> tau;
    }
    return __ll2float_rz(sum) * pow2_biased(127 + tau - 18);
}

__global__ void prepare_codes(const uint8_t* e, const uint8_t* f, int rows, int k, RowQuant q, bool is_b,
                              uint8_t* out)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k)
        return;
    const float signal = ((col >= k / 2) == is_b) ? q.signal_scale : 0.f;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const float mixed = __fmaf_rn(q.beta, noise_dot(e + size_t(r) * 32, f + size_t(col) * 32), signal);
        const uint32_t first = __shfl_sync(0xffffffff, __float_as_uint(mixed), (threadIdx.x & 31) & ~3);
        out[size_t(r) * k + col] = strip_code(mixed, ((first >> 8) & 127) < 112, q);
    }
}

__global__ void row_limits(const uint8_t* codes, int k, uint8_t* limits)
{
    const int r = blockIdx.x, lane = threadIdx.x;
    int lo = 60;
    for (int i = lane; i < k; i += 32) {
        int v;
        decode_e4m3(codes[size_t(r) * k + i], v);
        if (v)
            lo = min(lo, __ffs(v) - 1);
    }
    for (int d = 16; d; d >>= 1)
        lo = min(lo, __shfl_xor_sync(kFull, lo, d));
    if (!lane)
        limits[r] = uint8_t(lo + 5);
}

// One warp packs 32 rows of a K group. Its two A tiles or single B tile
// have the same byte-plane and pair metadata layout as the integer GEMM engine.
template <bool B>
__global__ void pack_groups(const uint8_t* codes, const uint8_t* limits, int k, int rows, int tiles, ATile* a,
                            BTile* b)
{
    const int lane = threadIdx.x, r = blockIdx.y * 32 + lane, group = blockIdx.x;
    const uint8_t* src = r < rows ? codes + size_t(r) * k + group * 32 : nullptr;
    int low = 100, high = 100, xp = 100, peak = 0;
    uint32_t mask = 0;
    const int limit = r < rows ? limits[r] : 0;
    for (int u = 0; u < 32; ++u) {
        const int code = src ? src[u] : 0;
        if (!(code & 127))
            continue;
        int v;
        decode_e4m3(code, v);
        const int bit = __ffs(v) - 1;
        low = min(low, bit);
        peak = max(peak, abs(v));
        xp = min(xp, 15 - max(1, (code & 127) >> 3));
        if (bit < limit)
            mask |= 1u << u;
        else
            high = min(high, bit);
    }
    const int shift = low == 100 ? 0 : low;
    const bool wide = (peak >> shift) > 32767;
    const size_t tile_id = size_t(group) * tiles + (B ? r / 32 : r / 16);
    for (int u = 0; u < 32; u += 4) {
        uint32_t hi = 0, lo = 0;
        for (int j = 0; j < 4; ++j) {
            int code = src ? src[u + j] : 0;
            int v;
            decode_e4m3(code, v);
            uint32_t bits = uint32_t(v >> shift);
            hi |= (wide ? 0u : (bits >> 8) & 255u) << (8 * j);
            lo |= (wide ? uint32_t(code) : bits & 255u) << (8 * j);
        }
        const int owner = 4 * (r % 8) + (u % 16) / 4;
        if (B) {
            auto& frag = b[tile_id].frag[owner][lane / 8];
            frag[u / 16] = hi;
            frag[2 + u / 16] = lo;
        } else {
            const int word = (lane % 16) / 8 + 2 * (u / 16);
            a[tile_id].hi[owner][word] = hi;
            a[tile_id].lo[owner][word] = lo;
        }
    }
    const int partner = B ? 1 : 8;
    const int lp = min(low, __shfl_xor_sync(kFull, low, partner));
    const int hp = min(high, __shfl_xor_sync(kFull, high, partner));
    const int ep = min(xp, __shfl_xor_sync(kFull, xp, partner));
    const int other_shift = __shfl_xor_sync(kFull, shift, partner);
    const int other_wide = __shfl_xor_sync(kFull, int(wide), partner);
    const uint32_t other_mask = __shfl_xor_sync(kFull, mask, partner);
    if (lane & partner)
        return;
    PairMeta meta;
    if (B) {
        const unsigned flags = (wide ? 5 : 0) | (other_wide ? 10 : 0);
        meta.bounds = uint32_t(hp + 150) | uint32_t(lp + 150) << 8 |
                      uint32_t(ep == 100 ? 0 : 160 - ep) << 16 | flags << 24;
        meta.shift4 =
            uint32_t(shift + kShiftBias) * 0x00010001u | uint32_t(other_shift + kShiftBias) * 0x01000100u;
    } else {
        const unsigned flags = (wide ? 3 : 0) | (other_wide ? 12 : 0);
        meta.bounds = uint32_t(lp) | uint32_t(hp) << 8 | uint32_t(ep) << 16 | flags << 24;
        meta.shift4 = uint32_t(shift) * 0x0101u | uint32_t(other_shift) * 0x01010000u;
    }
    meta.mask[0] = mask;
    meta.mask[1] = other_mask;
    if (B)
        b[tile_id].pair[lane / 8][(lane % 8) / 2] = meta;
    else
        a[tile_id].pair[lane % 8] = meta;
}

struct IntegerState {
    int device = 0, m = 0, n = 0, k = 0;
    bool ready = false, b_ready = false, checked_dump = false;
    std::unique_ptr<DeviceBuffer<uint8_t>> dump_b;
    RowQuant quant{};
    NoiseLineKey b_key{};
    DeviceBuffer<ATile> a;
    DeviceBuffer<BTile> b;
    DeviceBuffer<uint8_t> f_a, codes, e, f_b, limits;
    DeviceBuffer<uint32_t> found;
    DeviceBuffer<CpFp8CudaHit> hits;
};

cudaError_t lines(const uint8_t bytes[32], int side, int factor, int count, uint8_t* dst)
{
    NoiseLineKey key;
    memcpy(key.bytes, bytes, 32);
    noise_lines<<<(count + 127) / 128, 128>>>(key, side, factor, count, dst);
    return cudaGetLastError();
}

template <bool B>
int pack_side(IntegerState& s, const uint8_t key[32], int rows, int k, RowQuant q,
              DeviceBuffer<uint8_t>& codes, char* error, size_t error_size)
{
    const int groups = k / 32, blocks = (rows + 31) / 32, tiles = B ? blocks : 2 * blocks;
    FP8_CHECK(codes.reserve(size_t(rows) * k));
    FP8_CHECK(s.limits.reserve(rows));
    FP8_CHECK(s.e.reserve(size_t(rows) * 32));
    FP8_CHECK(lines(key, B, 0, rows, s.e.ptr));
    auto& f = B ? s.f_b : s.f_a;
    if (B) {
        FP8_CHECK(f.reserve(size_t(k) * 32));
        FP8_CHECK(lines(key, 1, 1, k, f.ptr));
        FP8_CHECK(s.b.reserve(size_t(groups) * tiles));
    } else {
        FP8_CHECK(s.a.reserve(size_t(groups) * tiles));
    }
    prepare_codes<<<dim3((k + 127) / 128, rows < 65535 ? rows : 65535), 128>>>(s.e.ptr, f.ptr, rows, k, q, B,
                                                                               codes.ptr);
    FP8_CHECK(cudaGetLastError());
    row_limits<<<rows, 32>>>(codes.ptr, k, s.limits.ptr);
    FP8_CHECK(cudaGetLastError());
    pack_groups<B><<<dim3(groups, blocks), 32>>>(codes.ptr, s.limits.ptr, k, rows, tiles, s.a.ptr, s.b.ptr);
    FP8_CHECK(cudaGetLastError());
    return CP_FP8_CUDA_OK;
}

int prepare(IntegerState* s, const CpFp8PrepInput* input, float scale, bool poshalf, unsigned m, unsigned n, unsigned k,
            char* error, size_t error_size)
{
    if (!s)
        return fail(error, error_size, "missing integer CUDA worker");
    s->ready = false;
    if (!input || m < 16 || n < 16 || m > 262144 || n > 262144 || k < 1024 || k > 65536 || k % 32)
        return fail(error, error_size, "invalid integer FP8 worker shape");
    if (!valid_quantization(*input, scale, poshalf))
        return fail(error, error_size, "invalid V4 quantization constants");
    FP8_CHECK(cudaSetDevice(s->device));
    RowQuant q{input->beta, input->strip_threshold, input->strip_exp, scale};
    if (!s->b_ready || s->n != n || s->k != k || memcmp(s->b_key.bytes, input->b_line_key, 32) ||
        s->quant.beta != q.beta || s->quant.signal_scale != scale || s->quant.threshold != q.threshold ||
        s->quant.exponent != q.exponent) {
        s->b_ready = false;
        DeviceBuffer<uint8_t> scratch;
        const char* dir = std::getenv("CP_FP8_DUMP_DIR");
        if (!s->checked_dump && dir && *dir && !s->dump_b) {
            s->dump_b.reset(new (std::nothrow) DeviceBuffer<uint8_t>);
            if (!s->dump_b)
                return fail(error, error_size, "allocating operand capture");
        }
        if (pack_side<true>(*s, input->b_line_key, n, k, q, s->dump_b ? *s->dump_b : scratch, error,
                            error_size))
            return CP_FP8_CUDA_ERROR;
        FP8_CHECK(s->f_a.reserve(size_t(k) * 32));
        FP8_CHECK(lines(input->b_line_key, 0, 1, k, s->f_a.ptr));
        FP8_CHECK(cudaStreamSynchronize(0));
        s->n = n;
        s->k = k;
        s->quant = q;
        memcpy(s->b_key.bytes, input->b_line_key, 32);
        s->b_ready = true;
    }
    if (pack_side<false>(*s, input->a_line_key, m, k, q, s->codes, error, error_size))
        return CP_FP8_CUDA_ERROR;
    FP8_CHECK(cudaStreamSynchronize(0));
    s->m = m;
    s->ready = true;
    return CP_FP8_CUDA_OK;
}

int create_integer(int device, CpFp8CudaPrepared** out, char* error, size_t error_size)
{
    if (!out)
        return fail(error, error_size, "missing CUDA worker output");
    *out = nullptr;
    FP8_CHECK(cudaSetDevice(device));
    cudaFuncAttributes attr{};
    FP8_CHECK(cudaFuncGetAttributes(&attr, int_kernel<false>));
    if (attr.binaryVersion < 75)
        return fail(error, error_size, "INT8 tensor cores require sm_75 or newer");
    auto* s = new (std::nothrow) IntegerState;
    if (!s)
        return fail(error, error_size, "allocating integer FP8 worker");
    s->device = device;
    *out = reinterpret_cast<CpFp8CudaPrepared*>(s);
    return CP_FP8_CUDA_OK;
}

void destroy_integer(CpFp8CudaPrepared* state)
{
    auto* s = reinterpret_cast<IntegerState*>(state);
    if (s) {
        cudaSetDevice(s->device);
        delete s;
    }
}

int prepare_zero(CpFp8CudaPrepared* state, const CpFp8PrepInput* input, unsigned m, unsigned n, unsigned k,
                 char* error, size_t error_size)
{
    return prepare(reinterpret_cast<IntegerState*>(state), input, 0, false, m, n, k, error, error_size);
}
int prepare_half(CpFp8CudaPrepared* state, const CpFp8HalfPrepInput* input, unsigned m, unsigned n,
                 unsigned k, char* error, size_t error_size)
{
    return prepare(reinterpret_cast<IntegerState*>(state), input ? &input->base : nullptr,
                   input ? input->signal_scale : 0, true, m, n, k, error, error_size);
}

int scan_integer(CpFp8CudaPrepared* state, unsigned h, unsigned w, const uint8_t key[32],
                 const uint8_t bound[32], uint64_t first, uint64_t count, CpFp8CudaHit* hits,
                 unsigned capacity, unsigned* found, char* error, size_t error_size)
{
    auto* s = reinterpret_cast<IntegerState*>(state);
    if (found)
        *found = 0;
    if (!s || !s->ready || !found || !key || !bound || (capacity && !hits) || h != 16 || w != 16)
        return fail(error, error_size, "integer FP8 requires prepared operands and 16x16 tiles");
    const unsigned cols = s->n / 16;
    const uint64_t tiles = uint64_t(s->m / 16) * cols;
    if (first > tiles || count > tiles - first || count > UINT32_MAX)
        return fail(error, error_size, "invalid ticket range");
    if (!count)
        return CP_FP8_CUDA_OK;
    FP8_CHECK(cudaSetDevice(s->device));
    if (!s->checked_dump) {
        if (dump_once(s->checked_dump, s->codes.ptr, s->dump_b ? s->dump_b->ptr : nullptr, s->m, s->n, s->k,
                      false, key, bound, error, error_size))
            return CP_FP8_CUDA_ERROR;
        s->dump_b.reset();
    }
    capacity = unsigned(count < capacity ? count : capacity);
    FP8_CHECK(s->hits.reserve(capacity));
    FP8_CHECK(s->found.reserve(1));
    FP8_CHECK(cudaMemset(s->found.ptr, 0, sizeof(unsigned)));
    KernelArgs p{};
    p.a = s->a.ptr;
    p.b = s->b.ptr;
    p.m = s->m;
    p.n = s->n;
    p.row_tiles = 2 * ((s->m + 31) / 32);
    p.col_tiles = (s->n + 31) / 32;
    p.groups = s->k / 32;
    p.block_row = int(first / cols / 2);
    p.first = first;
    p.end = first + count;
    p.found = s->found.ptr;
    p.hits = s->hits.ptr;
    p.capacity = capacity;
    memcpy(p.lottery.key, key, 32);
    memcpy(p.lottery.target, bound, 32);
    const int blocks = int((p.end - 1) / cols / 2) - p.block_row + 1;
    // Schedule adjacent row blocks together so they can reuse the same packed B columns in L2.
    int_kernel<false><<<dim3(blocks, p.col_tiles), kBlockThreads>>>(p, nullptr);
    FP8_CHECK(cudaGetLastError());
    unsigned total;
    FP8_CHECK(cudaMemcpy(&total, s->found.ptr, sizeof(total), cudaMemcpyDeviceToHost));
    const unsigned stored = total < capacity ? total : capacity;
    if (stored)
        FP8_CHECK(cudaMemcpy(hits, s->hits.ptr, size_t(stored) * sizeof(*hits), cudaMemcpyDeviceToHost));
    *found = total;
    return CP_FP8_CUDA_OK;
}
} // namespace

extern const CpFp8CudaOps cp_fp8_integer_ops = {create_integer, prepare_zero, scan_integer, destroy_integer,
                                                prepare_half, nullptr};
