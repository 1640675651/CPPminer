#ifndef CP_FP8_CUDA_H
#define CP_FP8_CUDA_H

#include <stddef.h>
#include <stdint.h>
#include "cp_fp8_prep.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpFp8CudaHit {
    uint32_t row, col; /* Absolute, aligned tile bases in A and Bt. */
    uint8_t hash[32];  /* V4 jackpot digest, little-endian. */
} CpFp8CudaHit;

enum { CP_FP8_CUDA_OK = 0, CP_FP8_CUDA_ERROR = -1, CP_FP8_CUDA_UNSUPPORTED = -2 };

/* Synchronous B200 profile scan on SM120. a and bt are host buffers containing the
 * prepared row-major E4M3 codes, m*k and n*k bytes. key is the already derived
 * jackpot subkey, target_le the already scaled/saturated 256-bit difficulty bound.
 * Scan [first_tile, first_tile + tile_count) in row-major order over (m/h)*(n/w)
 * complete tiles. A call accepts at most UINT32_MAX tiles. found includes every
 * winning tile; at most capacity hits are returned, in unspecified order. If found
 * exceeds capacity, repeat with a larger buffer or smaller ranges to recover all
 * candidates. On failure found is zero and error, if provided, contains a message.
 */
int cp_fp8_cuda_scan(int device, const uint8_t* a, const uint8_t* bt,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                     const uint8_t key[32], const uint8_t target_le[32],
                     uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                     uint32_t capacity, uint32_t* found, char* error, size_t error_size);

typedef struct CpFp8CudaPrepared CpFp8CudaPrepared;

/* One worker owns its device state. Prepare once per nonce, then scan any
 * number of tile ranges. m counts only scanned rows. Preparation caches
 * stable B inputs by their transcript key and shape across attempts. */
int cp_fp8_cuda_create(int device, CpFp8CudaPrepared** out, char* error, size_t error_size);
int cp_fp8_cuda_prepare(CpFp8CudaPrepared* state, const CpFp8PrepInput* input,
                        uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
int cp_fp8_cuda_prepare_poshalf(CpFp8CudaPrepared* state, const CpFp8HalfPrepInput* input,
                                uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
int cp_fp8_cuda_scan_prepared(CpFp8CudaPrepared* state, uint32_t h, uint32_t w,
                              const uint8_t key[32], const uint8_t target_le[32],
                              uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                              uint32_t capacity, uint32_t* found, char* error, size_t error_size);
int cp_fp8_cuda_build_commitment(int device, const uint8_t key[32], size_t bytes, uint32_t k,
                                 uint32_t pattern, uint8_t* nodes, size_t node_count,
                                 char* error, size_t error_size);
void cp_fp8_cuda_destroy(CpFp8CudaPrepared* state);

#ifdef __cplusplus
}

struct CpFp8CudaOps {
    decltype(&cp_fp8_cuda_create) create;
    decltype(&cp_fp8_cuda_prepare) prepare;
    decltype(&cp_fp8_cuda_scan_prepared) scan;
    decltype(&cp_fp8_cuda_destroy) destroy;
    decltype(&cp_fp8_cuda_prepare_poshalf) prepare_poshalf;
    CpFp8BuildCommitment build_commitment;
};
#endif
#endif
