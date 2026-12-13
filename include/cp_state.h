#ifndef CP_STATE_H
#define CP_STATE_H

#include <stdint.h>

#include "cp_config.h"
#include "cp_platform.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(CP_CUDA_BACKEND_DLL) && CP_CUDA_BACKEND_DLL
/* The CUDA backend library uses the executable's variables (cp_cuda_backend.h). */
extern int* cp_cuda_host_cutlass_fused;
extern const int* cp_cuda_host_verbose;
extern int* cp_cuda_host_m_active;
extern int* cp_cuda_host_n_active;
#define g_cutlass_fused (*cp_cuda_host_cutlass_fused)
#define g_verbose (*cp_cuda_host_verbose)
#define g_m_active (*cp_cuda_host_m_active)
#define g_n_active (*cp_cuda_host_n_active)
#else
extern int g_cutlass_fused;
extern int g_verbose;
extern int g_m_active;
extern int g_n_active;
#endif
extern char g_workdir[MAX_PATH];
extern int8_t* h_Ap_global;
extern int8_t* h_BpT_global;
extern char wallet_global[256];
extern char worker_global[64];
extern char agent_global[64];
/* mining.authorize "password" (--pool-pass). Kryptex reads a custom share
 * difficulty from it ("d=2097152"); default "x". */
extern char pool_pass_global[128];
extern int g_dry_run;
extern int g_plain_verify;
extern int g_mock;
/* CLI --mock-diff value; only used when g_mock_diff_forced != 0. */
extern double g_mock_diff;
/* Nonzero if --mock-diff was set (overrides algo-specific defaults). */
extern int g_mock_diff_forced;
/* Certificate version for noise-seed derivation (1/2=legacy, 3=salted). Default 3. */
extern uint32_t g_cert_version;
/* Nonzero if --cert-version was set (forces g_cert_version over notify). */
extern int g_cert_version_forced;
extern int g_cpu_matrix_gen;
extern int g_max_nonce;
/* Quantus OpenMP thread count; <=0 means omp_get_max_threads(). Set by --threads. */
extern int g_qpow_threads;
/* Pearl CPU OpenMP thread count; 0 = auto (one per logical CPU the process may
 * use; OMP_NUM_THREADS wins over auto). Set by --threads. */
extern int g_cpu_threads;

/* Resolve cert version: forced CLI, else notify (1..3), else g_cert_version. */
uint32_t cp_resolve_cert_version(uint32_t notify_cert_version);
/* Resolve mock difficulty: forced CLI, else Pearl/Quantus algo default. */
double cp_resolve_mock_diff(int algo_quantus);

#ifdef __cplusplus
}
#endif

#endif /* CP_STATE_H */
