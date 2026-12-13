#ifndef CP_FP8_CPU_H
#define CP_FP8_CPU_H

/* Pearl V4 dense scan on the CPU with exact B200 FP8 emulation (AVX-VNNI,
 * AVX2 or scalar; engine in src/pearl_fp8/cpu). Same
 * prepared-worker contract as cp_fp8_cuda_create/prepare/scan_prepared/destroy
 * (include/cp_fp8_cuda.h); hits use the CpFp8CudaHit layout. `device` is
 * ignored; the GEMM uses all OpenMP threads unless CP_FP8_CPU_THREADS is set. */

#include <stddef.h>
#include <stdint.h>

#include "cp_fp8_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpFp8CpuPrepared CpFp8CpuPrepared;
int cp_fp8_cpu_create(int device, CpFp8CpuPrepared** out, char* error, size_t error_size);
/* Zero signals; B and its packed form stay cached while the B line key, shape
 * and quantization constants match. */
int cp_fp8_cpu_prepare(CpFp8CpuPrepared* state, const CpFp8PrepInput* input,
                       uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
/* Complementary positive halves: signal_scale on A's first and B's second half of K. */
int cp_fp8_cpu_prepare_poshalf(CpFp8CpuPrepared* state, const CpFp8HalfPrepInput* input,
                               uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
int cp_fp8_cpu_scan_prepared(CpFp8CpuPrepared* state, uint32_t h, uint32_t w,
                             const uint8_t key[32], const uint8_t target_le[32],
                             uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                             uint32_t capacity, uint32_t* found, char* error, size_t error_size);
void cp_fp8_cpu_destroy(CpFp8CpuPrepared* state);
/* Test hook: copy the prepared m x k A and n x k B operands. */
int cp_fp8_cpu_prepared_operands(CpFp8CpuPrepared* state, uint8_t* a, uint8_t* bt, char* error, size_t error_size);
/* Name of the instruction set the GEMM uses ("avx-vnni", "avx2" or "scalar"). */
const char* cp_fp8_cpu_isa(void);

#ifdef __cplusplus
}
#endif
#endif
