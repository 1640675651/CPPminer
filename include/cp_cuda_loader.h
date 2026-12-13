#ifndef CP_CUDA_LOADER_H
#define CP_CUDA_LOADER_H

/* The executable's side of the CUDA backend libraries (cp_cuda_backend.h). The CUDA entry points
 * the rest of the executable calls (cp_cuda_worker.h, cp_gpu.h, cp_qpow_cuda_worker.h,
 * cp_cutlass_set_tb) are defined in cp_cuda_loader.cpp: the first one loads a backend library and
 * every one forwards to it. */

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --cuda-runtime value: "auto" -> 0, "12", "13", ... -> that CUDA major version, -1 if invalid. */
int cp_cuda_runtime_parse(const char* s);

/* Which backend library to load: 0 = the newest one the driver and selected GPUs can run (default),
 * N = cppminer_cudaN only. Without a call, the CP_CUDA_RUNTIME environment variable decides.
 * Call before the first CUDA call. */
void cp_cuda_set_runtime(int major);

/* Set mining / diagnostic device ordinals before the first CUDA call. Device enumeration leaves
 * the selection unset so the loader checks every visible GPU. */
void cp_cuda_set_devices(const int* devices, int ndev);
int cp_cuda_multiprocessors(int device);
/* Choose a shared INT8 operand layout for the devices registered with cp_cuda_set_devices. */
int cp_cuda_auto_int8_mma(void);
/* Override the common INT8 preferences on measured devices. requested_m is zero for automatic rows. */
void cp_cuda_int8_preferences(int device, int mma, int requested_m, int* rows, int* columns);

/* The matched backend's persistent V4 preparation and scan entry points.
 * Reports the selected arithmetic engine. Returns NULL if no matching plugin can run it.
 * A quiet probe defers loader messages until CUDA is selected. */
const struct CpFp8CudaOps* cp_cuda_fp8_ops(int device, bool force_integer, bool* integer, bool quiet);

#ifdef __cplusplus
}
#endif

#endif /* CP_CUDA_LOADER_H */
