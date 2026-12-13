#include "cp_fp8_cuda.h"
#include "cp_fp8_prep.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <stdexcept>
#include <vector>
#include <stdio.h>
#include <string.h>
#include "cp_blake3_device.cuh"
#include "cp_fp8_fused.cuh"

namespace {
#include "cp_fp8_scan_common.cuh"

constexpr uint32_t warps = 4;
constexpr uint32_t max_tile_cells = 2048;

// A warp computes a 16x8 submatrix. The B200 profile chains one E4M3 MMA per
// 32 K positions in increasing order, accumulating directly into FP32.
struct Fragment { float d0, d1, d2, d3; };

// Inside each 64-row group the fused MMA consumes logical 16*t+2*j+b
// at physical 8*j+2*t+b. The generic scan can read the same allocation.
__device__ __forceinline__ uint32_t fused_b_row(uint32_t row)
{
    return (row & ~63u) | ((row & 14u) << 2) | ((row & 48u) >> 3) | (row & 1u);
}

template<bool PermutedB = false>
__device__ __forceinline__ Fragment mma_fragment(const uint8_t* a, const uint8_t* bt,
                                                  uint32_t k, uint32_t h, uint32_t w,
                                                  uint32_t row, uint32_t col, uint32_t b_base = 0)
{
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t group = lane / 4, pair = lane % 4;
    const uint32_t r = row + group;
    // Repeat edge rows/columns in unused MMA lanes. Only the valid outputs
    // are stored; this also handles V4 tiles smaller than the warp primitive.
    const uint8_t* a0 = a + size_t(min(r, h - 1)) * k + 4 * pair;
    const uint8_t* a1 = a + size_t(min(r + 8, h - 1)) * k + 4 * pair;
    const uint32_t b_row = b_base + min(col + group, w - 1);
    const uint8_t* b = bt + size_t(PermutedB ? fused_b_row(b_row) : b_row) * k + 4 * pair;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for(uint32_t i = 0; i < k; i += 32){
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(__ldg(reinterpret_cast<const uint32_t*>(a0 + i))),
              "r"(__ldg(reinterpret_cast<const uint32_t*>(a1 + i))),
              "r"(__ldg(reinterpret_cast<const uint32_t*>(a0 + i + 16))),
              "r"(__ldg(reinterpret_cast<const uint32_t*>(a1 + i + 16))),
              "r"(__ldg(reinterpret_cast<const uint32_t*>(b + i))),
              "r"(__ldg(reinterpret_cast<const uint32_t*>(b + i + 16))));
    }
    return {d0, d1, d2, d3};
}

template<bool PermutedB>
__device__ void gemm_fragment(const uint8_t* a, const uint8_t* bt, uint32_t k,
                              uint32_t h, uint32_t w, uint32_t row, uint32_t col,
                              uint32_t b_base, uint32_t* cells)
{
    const Fragment d = mma_fragment<PermutedB>(a, bt, k, h, w, row, col, b_base);
    const uint32_t lane = threadIdx.x & 31, r = row + lane / 4, c = col + 2 * (lane % 4);
    if(r < h && c < w) cells[r * w + c] = __float_as_uint(d.d0);
    if(r < h && c + 1 < w) cells[r * w + c + 1] = __float_as_uint(d.d1);
    if(r + 8 < h && c < w) cells[(r + 8) * w + c] = __float_as_uint(d.d2);
    if(r + 8 < h && c + 1 < w) cells[(r + 8) * w + c + 1] = __float_as_uint(d.d3);
}

template<bool PermutedB>
__global__ void scan_tiles(const uint8_t* a, const uint8_t* bt, uint32_t k,
                           uint32_t h, uint32_t w, uint32_t tile_cols, uint64_t first,
                           Lottery lottery, CpFp8CudaHit* hits, uint32_t capacity,
                           uint32_t* found)
{
    extern __shared__ uint32_t cells[];
    __shared__ uint8_t message[64];
    const uint64_t tile = first + blockIdx.x;
    const uint32_t row = uint32_t(tile / tile_cols) * h;
    const uint32_t col = uint32_t(tile % tile_cols) * w;
    const uint32_t fragment_cols = (w + 7) / 8;
    const uint32_t fragments = ((h + 15) / 16) * fragment_cols;
    for(uint32_t f = threadIdx.x / 32; f < fragments; f += warps){
        gemm_fragment<PermutedB>(a + size_t(row) * k, bt, k, h, w,
                                 16 * (f / fragment_cols), 8 * (f % fragment_cols), col, cells);
    }
    __syncthreads();

    if(threadIdx.x < 16){
        const uint32_t count = h * w / 16;
        uint32_t fold = 0;
        for(uint32_t i = 0; i < count; ++i){
            const uint32_t x = fold * 0x9E3779B1u + cells[threadIdx.x * count + i];
            fold = (x << 13) | (x >> 19);
        }
        d_b3_store32(message + threadIdx.x * 4, fold);
    }
    __syncthreads();

    if(threadIdx.x == 0){
        uint32_t digest[8];
        d_b3_key_words(lottery.key, digest);
        d_b3_compress_in_place(digest, message, 64, 0,
                               D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);
        if(wins(digest, lottery.target)){
            const uint32_t slot = atomicAdd(found, 1u);
            if(slot < capacity){
                hits[slot].row = row;
                hits[slot].col = col;
                for(int i = 0; i < 8; ++i) d_b3_store32(hits[slot].hash + 4 * i, digest[i]);
            }
        }
    }
}

#include "cp_fp8_prepare.cuh"

int check_device(int device, char* error, size_t error_size)
{
    if(device < 0) return fail(error, error_size, "invalid CUDA device");
    int major, minor;
    FP8_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    FP8_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if(major != 12 || minor != 0)
        return fail(error, error_size, "native FP8 B200 scan requires compute capability 12.0",
                    CP_FP8_CUDA_UNSUPPORTED);
    return CP_FP8_CUDA_OK;
}

int check_scan(uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
               const uint8_t* key, const uint8_t* target, uint64_t first, uint64_t count,
               const CpFp8CudaHit* hits, uint32_t capacity, uint32_t* found,
               char* error, size_t error_size)
{
    if(!found || !key || !target || (capacity && !hits))
        return fail(error, error_size, "invalid CUDA scan buffer");
    const uint64_t cells = uint64_t(h) * w;
    if(h < 4 || w < 16 || cells < 256 || cells > max_tile_cells || cells % 16 ||
       m < h || n < w || k < 1024 || k > 65536 || k % 32)
        return fail(error, error_size, "invalid V4 matrix or lottery tile dimensions");
    const uint64_t tiles = uint64_t(m / h) * (n / w);
    if(first > tiles || count > tiles - first || count > UINT32_MAX)
        return fail(error, error_size, "scan range exceeds the matrix or per-call tile limit");
    if(uint64_t(m) * k > SIZE_MAX || uint64_t(n) * k > SIZE_MAX ||
       (count < capacity ? count : capacity) * sizeof(CpFp8CudaHit) > SIZE_MAX)
        return fail(error, error_size, "CUDA scan buffers exceed addressable memory");
    return CP_FP8_CUDA_OK;
}

} // namespace

struct CpFp8CudaPrepared {
    int device;
    bool ready = false, b_ready = false;
    int fused_sms = -1; // -1 unprobed, 0 unavailable, positive is the persistent grid size
    bool b_permuted = false;
    bool checked_dump = false;
    uint32_t m = 0, n = 0, k = 0;
    NoiseLineKey b_key{};
    RowQuant quant{};
    DeviceBuffer<uint8_t> a, bt, e_a, f_a;
    DeviceBuffer<CpFp8CudaHit> hits;
    DeviceBuffer<uint32_t> found;

    explicit CpFp8CudaPrepared(int ordinal) : device(ordinal) {}
};

namespace {

int scan_resident(CpFp8CudaPrepared& state, uint32_t h, uint32_t w,
                  const uint8_t key[32], const uint8_t target_le[32],
                  uint64_t first, uint64_t count, CpFp8CudaHit* hits, uint32_t capacity,
                  uint32_t* found, char* error, size_t error_size)
{
    if(!count) return CP_FP8_CUDA_OK;
    const uint32_t slots = capacity < count ? capacity : uint32_t(count);
    FP8_CHECK(state.found.reserve(1));
    FP8_CHECK(state.hits.reserve(slots));
    FP8_CHECK(cudaMemset(state.found.ptr, 0, sizeof(uint32_t)));
    Lottery lottery;
    memcpy(lottery.key, key, 32);
    memcpy(lottery.target, target_le, 32);
    if(state.b_permuted && h == 16 && w == 16){
        FP8_CHECK(cp_fp8_fused::launch(state.a.ptr, state.bt.ptr, state.m, state.n, state.k,
                                       key, target_le, first, count, state.hits.ptr, slots,
                                       state.found.ptr, state.fused_sms));
    } else {
        auto kernel = state.b_permuted ? scan_tiles<true> : scan_tiles<false>;
        for(uint64_t offset = 0; offset < count;){
            const uint64_t remaining = count - offset;
            const uint32_t blocks = remaining > 65535 ? 65535 : uint32_t(remaining);
            kernel<<<blocks, 32 * warps, size_t(h) * w * sizeof(uint32_t)>>>(
                state.a.ptr, state.bt.ptr, state.k, h, w, state.n / w, first + offset,
                lottery, state.hits.ptr, slots, state.found.ptr);
            FP8_CHECK(cudaGetLastError());
            offset += blocks;
        }
    }
    uint32_t total;
    FP8_CHECK(cudaMemcpy(&total, state.found.ptr, sizeof(total), cudaMemcpyDeviceToHost));
    const uint32_t stored = total < slots ? total : slots;
    if(stored) FP8_CHECK(cudaMemcpy(hits, state.hits.ptr, size_t(stored) * sizeof(CpFp8CudaHit),
                                    cudaMemcpyDeviceToHost));
    *found = total;
    return CP_FP8_CUDA_OK;
}

cudaError_t generate_lines(const uint8_t key_bytes[32], uint8_t side, uint8_t factor,
                           uint32_t count, uint8_t* lines)
{
    NoiseLineKey key;
    memcpy(key.bytes, key_bytes, sizeof(key.bytes));
    noise_lines<<<(count + 127) / 128, 128>>>(key, side, factor, count, lines);
    return cudaGetLastError();
}

cudaError_t generate_operand(const uint8_t* e, const uint8_t* f, uint32_t rows, uint32_t k,
                             RowQuant q, uint8_t* output, bool is_b, bool permuted)
{
    if(k % 128 == 0){
        const uint32_t stored_rows = permuted ? (rows + 63) & ~63u : rows;
        const uint32_t panels = (stored_rows + 15) / 16;
        const dim3 grid((k + 511) / 512, panels < 65535 ? panels : 65535);
        auto kernel = permuted ? prepare_wide_rows<true> : prepare_wide_rows<false>;
        kernel<<<grid, 128>>>(e, f, rows, k, q, output, stored_rows, is_b);
        return cudaGetLastError();
    }
    const uint32_t row_tiles = (rows + 15) / 16;
    dim3 grid(k / 32, row_tiles < 65535 ? row_tiles : 65535);
    prepare_zero_rows<<<grid, 128>>>(e, f, rows, k, q, output, is_b);
    return cudaGetLastError();
}

} // namespace

extern "C" int cp_fp8_cuda_scan(int device, const uint8_t* a, const uint8_t* bt,
                                uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                const uint8_t key[32], const uint8_t target_le[32],
                                uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                                uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    if(found) *found = 0;
    if(error && error_size) error[0] = '\0';
    if(!a || !bt) return fail(error, error_size, "invalid CUDA scan input");
    int rc = check_scan(m, n, k, h, w, key, target_le, first_tile, tile_count,
                        hits, capacity, found, error, error_size);
    if(rc) return rc;
    rc = check_device(device, error, error_size);
    if(rc || !tile_count) return rc;
    FP8_CHECK(cudaSetDevice(device));
    CpFp8CudaPrepared state(device);
    state.n = n;
    state.k = k;
    const size_t a_size = size_t(m) * k, bt_size = size_t(n) * k;
    FP8_CHECK(state.a.reserve(a_size));
    FP8_CHECK(state.bt.reserve(bt_size));
    FP8_CHECK(cudaMemcpy(state.a.ptr, a, a_size, cudaMemcpyHostToDevice));
    FP8_CHECK(cudaMemcpy(state.bt.ptr, bt, bt_size, cudaMemcpyHostToDevice));
    return scan_resident(state, h, w, key, target_le, first_tile, tile_count,
                         hits, capacity, found, error, error_size);
}

extern "C" int cp_fp8_cuda_create(int device, CpFp8CudaPrepared** out, char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(!out) return fail(error, error_size, "missing CUDA preparation output");
    *out = nullptr;
    const int rc = check_device(device, error, error_size);
    if(rc) return rc;
    *out = new(std::nothrow) CpFp8CudaPrepared(device);
    return *out ? CP_FP8_CUDA_OK : fail(error, error_size, "allocating CUDA preparation state");
}

static int prepare_resident(CpFp8CudaPrepared* state, const CpFp8PrepInput* input, float signal_scale,
                            bool poshalf, uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(!state) return fail(error, error_size, "missing CUDA preparation state");
    state->ready = false;
    if(!input || !m || !n || m >= (1u << 24) || n > (1u << 24) ||
       k < 1024 || k > 65536 || k % 32 || uint64_t(m) * k > SIZE_MAX || uint64_t(n) * k > SIZE_MAX)
        return fail(error, error_size, "invalid V4 preparation shape");
    if(!valid_quantization(*input, signal_scale, poshalf))
        return fail(error, error_size, "invalid V4 quantization constants");

    FP8_CHECK(cudaSetDevice(state->device));
    // Zero-mode scale is exactly +0; complementary-half scale is strictly
    // positive. Comparing it disambiguates both modes as well as alpha changes.
    const RowQuant q{input->beta, input->strip_threshold, input->strip_exp, signal_scale};
    const bool reuse_b = state->b_ready && state->n == n && state->k == k &&
        memcmp(state->b_key.bytes, input->b_line_key, 32) == 0 &&
        state->quant.beta == q.beta && state->quant.threshold == q.threshold &&
        state->quant.exponent == q.exponent && state->quant.signal_scale == q.signal_scale;
    if(!reuse_b){
        state->b_ready = false;
        if(state->fused_sms < 0 && k % 128 == 0 && n >= 16){
            int sms = 0;
            const auto status = cp_fp8_fused::configure(state->device, &sms);
            if(status != cudaErrorNotSupported) FP8_CHECK(status);
            state->fused_sms = status == cudaErrorNotSupported ? 0 : sms;
        }
        state->b_permuted = state->fused_sms > 0 && k % 128 == 0 && n >= 16;
        const size_t b_rows = state->b_permuted ? (n + 63u) & ~63u : n;
        if(b_rows > SIZE_MAX / k) return fail(error, error_size, "padded V4 operand exceeds addressable memory");
        FP8_CHECK(state->bt.reserve(b_rows * k));
        FP8_CHECK(state->f_a.reserve(size_t(k) * 32));
        // E_B and F_B only live until B' is written; F_A survives across A nonces.
        DeviceBuffer<uint8_t> e_b, f_b;
        FP8_CHECK(e_b.reserve(size_t(n) * 32));
        FP8_CHECK(f_b.reserve(size_t(k) * 32));
        FP8_CHECK(generate_lines(input->b_line_key, 1, 0, n, e_b.ptr));
        FP8_CHECK(generate_lines(input->b_line_key, 1, 1, k, f_b.ptr));
        FP8_CHECK(generate_lines(input->b_line_key, 0, 1, k, state->f_a.ptr));
        FP8_CHECK(generate_operand(e_b.ptr, f_b.ptr, n, k, q, state->bt.ptr, true, state->b_permuted));
        FP8_CHECK(cudaStreamSynchronize(0));
        state->n = n;
        state->k = k;
        state->quant = q;
        memcpy(state->b_key.bytes, input->b_line_key, 32);
        state->b_ready = true;
    }

    FP8_CHECK(state->a.reserve(size_t(m) * k));
    FP8_CHECK(state->e_a.reserve(size_t(m) * 32));
    FP8_CHECK(generate_lines(input->a_line_key, 0, 0, m, state->e_a.ptr));
    FP8_CHECK(generate_operand(state->e_a.ptr, state->f_a.ptr, m, k, q, state->a.ptr, false, false));
    FP8_CHECK(cudaStreamSynchronize(0));
    state->m = m;
    state->ready = true;
    return CP_FP8_CUDA_OK;
}

extern "C" int cp_fp8_cuda_prepare(CpFp8CudaPrepared* state, const CpFp8PrepInput* input,
                                   uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_resident(state, input, 0.0f, false, m, n, k, error, error_size);
}

extern "C" int cp_fp8_cuda_prepare_poshalf(CpFp8CudaPrepared* state, const CpFp8HalfPrepInput* input,
                                           uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_resident(state, input ? &input->base : nullptr, input ? input->signal_scale : 0.0f,
                            true, m, n, k, error, error_size);
}

extern "C" int cp_fp8_cuda_scan_prepared(CpFp8CudaPrepared* state, uint32_t h, uint32_t w,
                                         const uint8_t key[32], const uint8_t target_le[32],
                                         uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                                         uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    if(found) *found = 0;
    if(error && error_size) error[0] = '\0';
    if(!state || !state->ready) return fail(error, error_size, "CUDA operands have not been prepared");
    const int rc = check_scan(state->m, state->n, state->k, h, w, key, target_le, first_tile,
                              tile_count, hits, capacity, found, error, error_size);
    if(rc) return rc;
    FP8_CHECK(cudaSetDevice(state->device));
    if(tile_count && dump_once(state->checked_dump, state->a.ptr, state->bt.ptr, state->m, state->n,
                               state->k, state->b_permuted, key, target_le, error, error_size))
        return CP_FP8_CUDA_ERROR;
    return scan_resident(*state, h, w, key, target_le, first_tile, tile_count,
                         hits, capacity, found, error, error_size);
}

extern "C" void cp_fp8_cuda_destroy(CpFp8CudaPrepared* state)
{
    if(state){
        cudaSetDevice(state->device);
        delete state;
    }
}
