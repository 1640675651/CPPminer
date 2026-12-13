/* Pearl V4 resident 16x16 scan on native FP8 tensor cores. The two-stage TMA ring feeds
 * eight 64x64 warps per CTA. B's row permutation puts each tile row in one
 * lane's accumulator registers in protocol fold order. */
#pragma once

#include "cp_fp8_cuda.h"
#include "cp_blake3_device.cuh"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstring>

namespace cp_fp8_fused {

constexpr int BM = 128, BN = 256, BK = 128, STAGES = 2, WM = 64, WN = 64;
constexpr int kWarpsM = BM / WM, kWarps = (BM / WM) * (BN / WN), kThreads = kWarps * 32;
constexpr int kMi = WM / 16, kNi = WN / 8;
constexpr int kABytes = BM * BK, kBBytes = BN * BK, kStageBytes = kABytes + kBBytes;
constexpr int kSmem = 1024 + STAGES * kStageBytes + STAGES * 16;
constexpr int kGroupM = 8;
constexpr uint32_t kPhi = 0x9E3779B1u;

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_fp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    const uint32_t unit = 0x7F7F7F7Fu;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %10, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(unit));
}
__device__ __forceinline__ uint32_t swizzle(int row, int chunk) { return uint32_t(row * BK + ((chunk ^ (row & 7)) << 4)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(bar), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                 "l"(map), "r"(x), "r"(y), "r"(bar)
                 : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t done = 0;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity)
                     : "memory");
    } while (!done);
}

// One keyed, 64-byte BLAKE3 block. Keep the message permutations known at
// compile time so the 16 fold words stay in registers throughout all 7 rounds.
__device__ __forceinline__ void hash_words(const uint32_t key[8], const uint32_t msg[16], uint32_t out[8])
{
    uint32_t s[16] = {key[0],key[1],key[2],key[3],key[4],key[5],key[6],key[7],
                      0x6A09E667u,0xBB67AE85u,0x3C6EF372u,0xA54FF53Au,0u,0u,64u,
                      D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT | D_B3_KEYED};
    uint32_t m[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = msg[i];
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        d_b3_g(s,0,4,8,12,m[0],m[1]);
        d_b3_g(s,1,5,9,13,m[2],m[3]);
        d_b3_g(s,2,6,10,14,m[4],m[5]);
        d_b3_g(s,3,7,11,15,m[6],m[7]);
        d_b3_g(s,0,5,10,15,m[8],m[9]);
        d_b3_g(s,1,6,11,12,m[10],m[11]);
        d_b3_g(s,2,7,8,13,m[12],m[13]);
        d_b3_g(s,3,4,9,14,m[14],m[15]);
        if (r < 6) {
            constexpr int perm[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
            uint32_t tmp[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) tmp[i] = m[perm[i]];
#pragma unroll
            for (int i = 0; i < 16; ++i) m[i] = tmp[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = s[i] ^ s[i + 8];
}

__device__ __forceinline__ bool below(const uint32_t digest[8], const uint32_t target[8])
{
#pragma unroll
    for (int i = 7; i >= 0; --i)
        if (digest[i] != target[i]) return digest[i] < target[i];
    return true;
}

struct Lottery {
    uint32_t key[8], target[8];
    uint64_t first, end;
    uint32_t tile_cols;
};

struct Panel {
    int row0, col0, rows, cols;
};

__global__ void __launch_bounds__(kThreads, 1)
scan_kernel(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b,
            Panel panel, int k_tiles, const __grid_constant__ Lottery lot,
            CpFp8CudaHit* __restrict__ hits, uint32_t capacity, uint32_t* __restrict__ found)
{
    extern __shared__ __align__(1024) uint8_t smem[];
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int tiles_m = panel.rows, tiles_n = panel.cols, tiles = tiles_m * tiles_n;
    const int my_units = (tiles - int(blockIdx.x) + int(gridDim.x) - 1) / int(gridDim.x);
    const auto origin = [&](int local, int& m0, int& n0) {
        const int t = int(blockIdx.x) + local * int(gridDim.x), per_group = kGroupM * tiles_n;
        const int first_m = (t / per_group) * kGroupM, group_m = min(tiles_m - first_m, kGroupM);
        m0 = (panel.row0 + first_m + (t % per_group) % group_m) * BM;
        n0 = (panel.col0 + (t % per_group) / group_m) * BN;
    };
    const uint32_t raw = uint32_t(__cvta_generic_to_shared(smem));
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t full0 = base + uint32_t(STAGES * kStageBytes);
    unsigned* released = reinterpret_cast<unsigned*>(smem + (full0 - raw) + 8 * STAGES);
    const auto load = [&](int s, int kt, int m0, int n0) {
        const uint32_t sa = base + uint32_t(s * kStageBytes), full = full0 + 8 * s;
        mbar_expect_tx(full, uint32_t(kStageBytes));
        tma_load(sa, &map_a, kt * BK, m0, full);
        tma_load(sa + kABytes, &map_b, kt * BK, n0, full);
    };
    int m0, n0, next_m0 = 0, next_n0 = 0;
    origin(0, m0, n0);
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full0 + 8 * s, 1);
            released[s] = 0;
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        for (int q = 0; q < STAGES; ++q) load(q, q, m0, n0);
    }
    __syncthreads();

    const int a_row = wm * WM + (lane & 15), a_half = lane >> 4;
    const int b_row = wn * WN + (lane & 7), b_quarter = lane >> 3;
    const int g = lane >> 2, t = lane & 3;

    unsigned seq = 0;
    for (int local = 0; local < my_units; ++local) {
        if (local + 1 < my_units) origin(local + 1, next_m0, next_n0);
        float acc[kMi][kNi][4];
#pragma unroll
        for (int i = 0; i < kMi; ++i)
#pragma unroll
            for (int j = 0; j < kNi; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        for (int kt = 0; kt < k_tiles; ++kt, ++seq) {
            const int s = int(seq % STAGES);
            mbar_wait(full0 + 8 * s, (seq / STAGES) & 1u);
            const uint32_t sa = base + uint32_t(s * kStageBytes), sb = sa + kABytes;
            uint32_t af[2][kMi][4], bq[kNi][4];
            const auto load_a = [&](int set, int ks) {
#pragma unroll
                for (int i = 0; i < kMi; ++i) ldmatrix_x4(af[set][i], sa + swizzle(a_row + 16 * i, 2 * ks + a_half));
            };
            const auto mma_j = [&](int set, int j, int pair) {
#pragma unroll
                for (int i = 0; i < kMi; ++i) {
                    const uint32_t bf[2] = {bq[j][2 * pair], bq[j][2 * pair + 1]};
                    mma_fp8(acc[i][j], af[set][i], bf);
                }
            };
            const auto release = [&] {
                __syncwarp();
                if (lane == 0) {
                    __threadfence_block();
                    const unsigned before = atomicAdd(&released[s], 1u);
                    if (before % kWarps == kWarps - 1 && (kt + STAGES < k_tiles || local + 1 < my_units)) {
                        __threadfence_block();
                        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                        const int kt2 = kt + STAGES;
                        if (kt2 < k_tiles) load(s, kt2, m0, n0);
                        else load(s, kt2 - k_tiles, next_m0, next_n0);
                    }
                }
            };
#pragma unroll
            for (int j = 0; j < kNi; ++j) ldmatrix_x4(bq[j], sb + swizzle(b_row + 8 * j, b_quarter));
            load_a(0, 0);
            load_a(1, 1);
#pragma unroll
            for (int j = 0; j < kNi; ++j) mma_j(0, j, 0);
            load_a(0, 2);
#pragma unroll
            for (int j = 0; j < kNi; ++j) {
                mma_j(1, j, 1);
                ldmatrix_x4(bq[j], sb + swizzle(b_row + 8 * j, 4 + b_quarter));
            }
            load_a(1, 3);
            release();
#pragma unroll
            for (int j = 0; j < kNi; ++j) mma_j(0, j, 0);
#pragma unroll
            for (int j = 0; j < kNi; ++j) mma_j(1, j, 1);
        }

        // Fold: lane (g, t) holds, for 16-row group i and half h, row 16i + g + 8h of the warp
        // tile at protocol columns 16t .. 16t + 15, in fold order (fragment j, then b).
        uint32_t f[kMi][2];
#pragma unroll
        for (int i = 0; i < kMi; ++i) f[i][0] = f[i][1] = 0u;
#pragma unroll
        for (int j = 0; j < kNi; ++j)
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int i = 0; i < kMi; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t x = f[i][h] * kPhi + __float_as_uint(acc[i][j][2 * h + b]);
                        f[i][h] = __funnelshift_l(x, x, 13);
                    }
        // Gather: lane (g, t) collects the 16 lane words of tile (i = g / 2, t); word r of the
        // tile is f[i][r / 8] of lane (r % 8, t).
        const int my_i = g >> 1;
        uint32_t msg[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint32_t v = 0;
#pragma unroll
            for (int i = 0; i < kMi; ++i) {
                const uint32_t s = __shfl_sync(0xFFFFFFFFu, f[i][r >> 3], 4 * (r & 7) + t);
                if (my_i == i) v = s;
            }
            msg[r] = v;
        }
        const uint32_t tile_row = (m0 + wm * WM) / 16 + my_i;
        const uint32_t tile_col = (n0 + wn * WN) / 16 + t;
        const uint64_t ticket = uint64_t(tile_row) * lot.tile_cols + tile_col;
        if ((g & 1) == 0 && tile_col < lot.tile_cols && ticket >= lot.first && ticket < lot.end) {
            uint32_t digest[8];
            hash_words(lot.key, msg, digest);
            if (below(digest, lot.target)) {
                const uint32_t slot = atomicAdd(found, 1u);
                if (slot < capacity) {
                    hits[slot].row = tile_row * 16;
                    hits[slot].col = tile_col * 16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) d_b3_store32(hits[slot].hash + 4 * i, digest[i]);
                }
            }
        }
        m0 = next_m0;
        n0 = next_n0;
    }
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            p = nullptr;
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return fn;
}
bool make_map(CUtensorMap& map, const uint8_t* data, int rows, int k, int box_rows) {
    const auto encode = encode_fn();
    if (!encode) return false;
    const cuuint64_t dims[2] = {cuuint64_t(k), cuuint64_t(rows)};
    const cuuint64_t strides[1] = {cuuint64_t(k)};
    const cuuint32_t box[2] = {cuuint32_t(BK), cuuint32_t(box_rows)};
    const cuuint32_t step[2] = {1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(data), dims, strides, box, step,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Called once per resident state, with device current, before preparing B's
// alternate layout. Older driver paths can continue using the generic scan.
inline cudaError_t configure(int device, int* sms)
{
    int shared_limit = 0;
    cudaError_t rc = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (rc != cudaSuccess) return rc;
    if (shared_limit < kSmem || !encode_fn()) return cudaErrorNotSupported;
    rc = cudaFuncSetAttribute(scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (rc != cudaSuccess) return rc;
    return cudaDeviceGetAttribute(sms, cudaDevAttrMultiProcessorCount, device);
}

// Cover the requested row-major ticket range with disjoint CTA rectangles.
// Full row bands merge for persistent grouped scheduling. A two-row wrap can
// require just the left and right edges, even when N contains thousands of CTAs.
struct Panels {
    Panel spans[5];
    int size = 0;

    void add(int row, int col, int rows, int cols) {
        if (size) {
            Panel& prev = spans[size - 1];
            if (prev.row0 + prev.rows == row && prev.col0 == col && prev.cols == cols) {
                prev.rows += rows;
                return;
            }
        }
        spans[size++] = {row, col, rows, cols};
    }

    void edge(int band, uint64_t first, uint64_t last, uint32_t tile_cols, int blocks_n) {
        const int col_start = int(first % tile_cols) / (BN / 16);
        const int col_last = int(last % tile_cols) / (BN / 16);
        const uint64_t rows = last / tile_cols - first / tile_cols + 1;
        if (rows == 1) {
            add(band, col_start, 1, col_last - col_start + 1);
        } else if (rows > 2 || col_last + 1 >= col_start) {
            add(band, 0, 1, blocks_n);
        } else {
            add(band, 0, 1, col_last + 1);
            add(band, col_start, 1, blocks_n - col_start);
        }
    }
};

inline cudaError_t launch(const uint8_t* a, const uint8_t* b_perm, uint32_t m, uint32_t n, uint32_t k,
                          const uint8_t key[32], const uint8_t target_le[32], uint64_t first, uint64_t count,
                          CpFp8CudaHit* hits, uint32_t capacity, uint32_t* found, int sms)
{
    if (count == 0) return cudaSuccess;
    const uint32_t cols = n / 16;
    if (sms <= 0 || !cols || k < 2 * BK || k % BK || count > uint64_t(m / 16) * cols ||
        first > uint64_t(m / 16) * cols - count) return cudaErrorInvalidValue;

    Lottery lot{};
    std::memcpy(lot.key, key, 32);
    std::memcpy(lot.target, target_le, 32);
    lot.first = first;
    lot.end = first + count;
    lot.tile_cols = cols;
    CUtensorMap ma{}, mb{};
    // The final partial B group is physically padded to the full permutation.
    // Beyond these mapped rows, hardware TMA fills the cropped CTA with zeros.
    if (!make_map(ma, a, int(m), int(k), BM) || !make_map(mb, b_perm, int((n + 63u) & ~63u), int(k), BN))
        return cudaErrorInvalidValue;

    const int blocks_n = int((cols + BN / 16 - 1) / (BN / 16));
    const uint64_t per_band = uint64_t(BM / 16) * cols;
    const uint64_t last = lot.end - 1;
    const int row0 = int(first / per_band), row1 = int(last / per_band);
    Panels work{};
    if (row0 == row1) {
        work.edge(row0, first, last, cols, blocks_n);
    } else {
        work.edge(row0, first, uint64_t(row0 + 1) * per_band - 1, cols, blocks_n);
        if (row0 + 1 < row1) work.add(row0 + 1, 0, row1 - row0 - 1, blocks_n);
        work.edge(row1, uint64_t(row1) * per_band, last, cols, blocks_n);
    }
    for (int i = 0; i < work.size; ++i) {
        const Panel panel = work.spans[i];
        const int tiles = panel.rows * panel.cols;
        scan_kernel<<<tiles < sms ? tiles : sms, kThreads, kSmem>>>(ma, mb, panel, int(k / BK), lot,
                                                                    hits, capacity, found);
        const cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

}  // namespace cp_fp8_fused
