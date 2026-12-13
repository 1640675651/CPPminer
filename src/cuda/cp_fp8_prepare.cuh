// Included by the SM120 translation unit after the shared E4M3 MMA primitive.
// MMA output lanes hold two adjacent columns. Both lanes in a four-column
// group use the FP32 bit field of that group's first mixed cell for the coin.
__device__ __forceinline__ uint16_t quantized_pair(float dot0, float dot1, float signal, RowQuant q)
{
    const float x = __fmaf_rn(q.beta, dot0, signal);
    const float y = __fmaf_rn(q.beta, dot1, signal);
    const uint32_t first = __shfl_sync(0xffffffff, __float_as_uint(x), (threadIdx.x & 31) & ~1);
    const bool coin = ((first >> 8) & 127) < 112;
    return uint16_t(strip_code(x, coin, q)) | (uint16_t(strip_code(y, coin, q)) << 8);
}

// K is divisible by 32, so the K/2 boundary is aligned to a full 16
// columns. Both cells of this pair and all four cells that share its
// strip coin use the same signal. The zero mode supplies scale +0.
__device__ __forceinline__ float signal_at(uint32_t col, uint32_t k, bool is_b, RowQuant q)
{
    return ((col >= k / 2) == is_b) ? q.signal_scale : 0.0f;
}

// Four warps produce a 16x32 output panel, one K=32 MMA per warp. F is
// already in (k, rank) layout from the line sampler. Store final E4M3 codes
// directly; no dense intermediate FP32 matrix or host transfer is needed.
__global__ void prepare_zero_rows(const uint8_t* e, const uint8_t* f, uint32_t rows,
                                  uint32_t k, RowQuant q, uint8_t* output, bool is_b)
{
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t col = blockIdx.x * 32 + (threadIdx.x / 32) * 8;
    const uint32_t c = col + (lane % 4) * 2;
    const float signal = signal_at(col, k, is_b, q);
    for(uint32_t row = blockIdx.y * 16; row < rows; row += gridDim.y * 16){
        const Fragment d = mma_fragment(e, f, 32, rows, k, row, col);
        const uint16_t upper = quantized_pair(d.d0, d.d1, signal, q);
        const uint16_t lower = quantized_pair(d.d2, d.d3, signal, q);
        const uint32_t r = row + lane / 4;
        if(r < rows) *reinterpret_cast<uint16_t*>(output + size_t(r) * k + c) = upper;
        if(r + 8 < rows) *reinterpret_cast<uint16_t*>(output + size_t(r + 8) * k + c) = lower;
    }
}

// Each warp computes a 16x128 panel. Rearrange its pairs in shared memory
// for aligned 16-byte stores to each output row. A partial B group includes
// zeros at all physical rows that have no corresponding protocol row.
template<bool PermutedB>
__global__ void prepare_wide_rows(const uint8_t* e, const uint8_t* f, uint32_t rows,
                                  uint32_t k, RowQuant q, uint8_t* output, uint32_t stored_rows, bool is_b)
{
    __shared__ __align__(16) uint8_t panels[4][16][128 + 16];
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint32_t col = (blockIdx.x * 4 + warp) * 128;
    if(col >= k) return;
    auto panel = panels[warp];
    for(uint32_t row = blockIdx.y * 16; row < stored_rows; row += gridDim.y * 16){
#pragma unroll
        for(int j = 0; j < 128; j += 8){
            const Fragment d = mma_fragment(e, f, 32, rows, k, row, col + j);
            const uint32_t r = lane / 4, c = j + 2 * (lane % 4);
            const float signal = signal_at(col + j, k, is_b, q);
            *reinterpret_cast<uint16_t*>(&panel[r][c]) = quantized_pair(d.d0, d.d1, signal, q);
            *reinterpret_cast<uint16_t*>(&panel[r + 8][c]) = quantized_pair(d.d2, d.d3, signal, q);
        }
        __syncwarp();
#pragma unroll
        for(int i = lane; i < 16 * 8; i += 32){
            const uint32_t r = row + i / 8, c = (i % 8) * 16;
            if(r < stored_rows){
                const uint32_t dst = PermutedB ? fused_b_row(r) : r;
                const uint4 v = r < rows ? *reinterpret_cast<uint4*>(&panel[i / 8][c])
                                         : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(output + size_t(dst) * k + col + c) = v;
            }
        }
        __syncwarp();
    }
}
