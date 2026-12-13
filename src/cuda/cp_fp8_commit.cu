#include "cp_fp8_cuda.h"
#include "cp_blake3_device.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {

constexpr unsigned threads = 128;

struct Key {
    uint8_t bytes[D_B3_OUT];
};

template<uint32_t Pattern>
__global__ void commit_leaves(Key key, size_t bytes, uint32_t k, size_t leaves, uint8_t* nodes)
{
    const size_t leaf = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(leaf >= leaves) return;

    uint32_t cv[8];
    d_b3_key_words(key.bytes, cv);
    for(unsigned offset = 0; offset < D_B3_CHUNK; offset += D_B3_BLOCK){
        uint8_t block[D_B3_BLOCK];
        if constexpr(Pattern == CP_FP8_COMMIT_ZERO){
#pragma unroll
            for(unsigned i = 0; i < D_B3_BLOCK; ++i) block[i] = 0;
        } else {
            const size_t start = leaf * D_B3_CHUNK + offset;
            const size_t remaining = start < bytes ? bytes - start : 0;
            const unsigned valid = remaining < D_B3_BLOCK ? unsigned(remaining) : D_B3_BLOCK;
            if constexpr(Pattern == CP_FP8_COMMIT_UNIT_SCALES){
                // Unit scales are little-endian BF16 0x3f80.
#pragma unroll
                for(unsigned i = 0; i < D_B3_BLOCK; ++i)
                    block[i] = (i | 1u) < valid ? (i % 2 ? 0x3f : 0x80) : 0;
            } else {
                // Most blocks lie wholly in one half. Handle a boundary inside
                // the block for K values that aren't multiples of 128.
                const unsigned column = unsigned(start % k);
                const unsigned half = k / 2;
                constexpr bool second = Pattern == CP_FP8_COMMIT_POSHALF_B;
                const unsigned end = column < half ? half : k;
                if(column + valid <= end){
                    const uint8_t fill = (column >= half) == second ? 1 : 0;
#pragma unroll
                    for(unsigned i = 0; i < D_B3_BLOCK; ++i)
                        block[i] = i < valid ? fill : 0;
                } else {
                    for(unsigned i = 0; i < D_B3_BLOCK; ++i)
                        block[i] = i < valid && (((column + i) % k >= half) == second) ? 1 : 0;
                }
            }
        }

        uint8_t flags = D_B3_KEYED;
        if(offset == 0) flags |= D_B3_CHUNK_START;
        if(offset + D_B3_BLOCK == D_B3_CHUNK){
            flags |= D_B3_CHUNK_END;
            if(leaves == 1) flags |= D_B3_ROOT;
        }
        d_b3_compress_in_place(cv, block, D_B3_BLOCK, leaf, flags);
    }
    for(unsigned i = 0; i < 8; ++i) d_b3_store32(nodes + leaf * D_B3_OUT + i * 4, cv[i]);
}

__global__ void commit_parents(Key key, const uint8_t* children, size_t width, uint8_t* parents)
{
    const size_t left = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if(left >= width) return;
    const uint8_t* pair = children + left * D_B3_OUT;
    uint8_t* parent = parents + (left / 2) * D_B3_OUT;
    uint32_t cv[8];
    if(left + 1 == width){
        // Promote the unpaired last hash, matching Rust's tree layer layout.
        d_b3_key_words(pair, cv);
    } else {
        d_b3_key_words(key.bytes, cv);
        const uint8_t flags = D_B3_KEYED | D_B3_PARENT | (width == 2 ? D_B3_ROOT : 0);
        d_b3_compress_in_place(cv, pair, D_B3_BLOCK, 0, flags);
    }
    for(unsigned i = 0; i < 8; ++i) d_b3_store32(parent + i * 4, cv[i]);
}

size_t round_up_div(size_t count, size_t divisor)
{
    return count / divisor + (count % divisor != 0);
}

int cuda_error(cudaError_t status, char* error, size_t error_size)
{
    if(status == cudaSuccess) return CP_FP8_CUDA_OK;
    if(error && error_size) std::snprintf(error, error_size, "CUDA FP8 commitment: %s", cudaGetErrorString(status));
    return CP_FP8_CUDA_ERROR;
}

} // namespace

extern "C" int cp_fp8_cuda_build_commitment(int device, const uint8_t key[32], size_t bytes,
                                            uint32_t k, uint32_t pattern, uint8_t* nodes,
                                            size_t node_count, char* error, size_t error_size)
{
    const size_t leaves = round_up_div(bytes, D_B3_CHUNK);
    size_t total = 0;
    if(leaves && round_up_div(leaves, threads) <= INT_MAX){
        for(size_t width = leaves; ; width = round_up_div(width, 2)){
            total += width;
            if(width == 1) break;
        }
    }
    if(!key || !nodes || !total || node_count != total || total > SIZE_MAX / D_B3_OUT ||
       pattern > CP_FP8_COMMIT_POSHALF_B ||
       (pattern >= CP_FP8_COMMIT_POSHALF_A && (k < 2 || k % 2))){
        if(error && error_size) std::snprintf(error, error_size, "invalid CUDA FP8 commitment shape");
        return CP_FP8_CUDA_ERROR;
    }

    cudaError_t status = cudaSetDevice(device);
    if(status != cudaSuccess) return cuda_error(status, error, error_size);
    uint8_t* device_nodes = nullptr;
    status = cudaMalloc(&device_nodes, total * D_B3_OUT);
    if(status == cudaErrorMemoryAllocation){
        // The proof builder can finish on the host if the device is full.
        cudaGetLastError();
        return CP_FP8_COMMIT_USE_CPU;
    }
    if(status != cudaSuccess) return cuda_error(status, error, error_size);
    const std::unique_ptr<uint8_t, decltype(&cudaFree)> storage(device_nodes, cudaFree);

    Key words;
    std::memcpy(words.bytes, key, D_B3_OUT);
    const unsigned grid = unsigned(round_up_div(leaves, threads));
    switch(pattern){
    case CP_FP8_COMMIT_ZERO:
        commit_leaves<CP_FP8_COMMIT_ZERO><<<grid, threads>>>(words, bytes, k, leaves, device_nodes);
        break;
    case CP_FP8_COMMIT_UNIT_SCALES:
        commit_leaves<CP_FP8_COMMIT_UNIT_SCALES><<<grid, threads>>>(words, bytes, k, leaves, device_nodes);
        break;
    case CP_FP8_COMMIT_POSHALF_A:
        commit_leaves<CP_FP8_COMMIT_POSHALF_A><<<grid, threads>>>(words, bytes, k, leaves, device_nodes);
        break;
    case CP_FP8_COMMIT_POSHALF_B:
        commit_leaves<CP_FP8_COMMIT_POSHALF_B><<<grid, threads>>>(words, bytes, k, leaves, device_nodes);
        break;
    }
    status = cudaGetLastError();
    if(status != cudaSuccess) return cuda_error(status, error, error_size);

    uint8_t* layer = device_nodes;
    for(size_t width = leaves; width > 1; ){
        const size_t parents = round_up_div(width, 2);
        uint8_t* next = layer + width * D_B3_OUT;
        commit_parents<<<unsigned(round_up_div(parents, threads)), threads>>>(words, layer, width, next);
        status = cudaGetLastError();
        if(status != cudaSuccess) return cuda_error(status, error, error_size);
        layer = next;
        width = parents;
    }
    status = cudaMemcpy(nodes, device_nodes, total * D_B3_OUT, cudaMemcpyDeviceToHost);
    return cuda_error(status, error, error_size);
}
