#ifndef CP_FP8_OCL_H
#define CP_FP8_OCL_H

/* Pearl V4 dense scan on OpenCL GPUs (Intel Arc) with exact B200 FP8 emulation.
 * Same contract as cp_fp8_cuda_scan (include/cp_fp8_cuda.h); hits use the same
 * CpFp8CudaHit layout. `device` is the flat OpenCL device index
 * (OpenClContext::enumerate_devices order: discrete GPUs first). */

#include <stddef.h>
#include <stdint.h>

#include "cp_fp8_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

int cp_fp8_ocl_scan(int device, const uint8_t* a, const uint8_t* bt,
                    uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                    const uint8_t key[32], const uint8_t target_le[32],
                    uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                    uint32_t capacity, uint32_t* found, char* error, size_t error_size);

/* Test hook: raw B200 cell bits for a(m x k) . bt(n x k)^T with optional
 * m x n FP32 carry-in, using the scan's arithmetic. */
int cp_fp8_ocl_cells(int device, const uint8_t* a, const uint8_t* bt, const uint32_t* carry,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t* out,
                     char* error, size_t error_size);

/* Test hook: run the full scan (XMX path) and dump all m x (n/w*w) cell bits. */
int cp_fp8_ocl_scan_cells(int device, const uint8_t* a, const uint8_t* bt,
                          uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                          uint32_t* cells, char* error, size_t error_size);

/* Prepared path (same contract as cp_fp8_cuda_create/prepare/scan_prepared/
 * destroy in include/cp_fp8_cuda.h): the device generates the zero-signal V4
 * operands from CpFp8PrepInput, keeps B and its DPAS planes across nonces with
 * the same B key, and scans tile ranges without uploads. One state per device;
 * a one-shot cp_fp8_ocl_scan on the same device invalidates it. */
typedef struct CpFp8OclPrepared CpFp8OclPrepared;
int cp_fp8_ocl_create(int device, CpFp8OclPrepared** out, char* error, size_t error_size);
int cp_fp8_ocl_prepare(CpFp8OclPrepared* state, const CpFp8PrepInput* input,
                       uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
int cp_fp8_ocl_prepare_poshalf(CpFp8OclPrepared* state, const CpFp8HalfPrepInput* input,
                               uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size);
int cp_fp8_ocl_scan_prepared(CpFp8OclPrepared* state, uint32_t h, uint32_t w,
                             const uint8_t key[32], const uint8_t target_le[32],
                             uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                             uint32_t capacity, uint32_t* found, char* error, size_t error_size);
void cp_fp8_ocl_destroy(CpFp8OclPrepared* state);
/* Engine the scan uses on this device (after cp_fp8_ocl_create), for logs. */
const char* cp_fp8_ocl_engine(int device);
/* Test hook: copy the resident m x k A and n x k B operands to the host. */
int cp_fp8_ocl_prepared_operands(CpFp8OclPrepared* state, uint8_t* a, uint8_t* bt, char* error, size_t error_size);

/* Kernel variant: -1 auto (fixq on Xe2 SIMD16 when m, n % 16 == 0 and
 * k % 1024 == 0, else XMX when the device has DPAS and m % 8 == 0), 0 scalar
 * replay (reference), 1 XMX, 2 fixq (fail if unsupported). fixq is the
 * certificate-checked fixed-scale kernel of src/opencl/kernels/cp_fp8_fixq.cl;
 * it computes the whole m x n cell matrix on the first scan after a prepare
 * and hashes tiles from it (CP_FP8_NO_FIXQ=1 disables it). */
void cp_fp8_ocl_set_variant(int variant);

#ifdef __cplusplus
}
#endif
#endif
