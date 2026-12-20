#ifndef CP_PROXY_H
#define CP_PROXY_H

/*
 * Remote worker protocol v1 (newline-delimited JSON over TCP), docs/proxy-protocol.md.
 *
 * Host side: the `proxy` backend. CPPminer keeps the pool session, prepares each attempt's signal
 * (one random row of A, zero B^T) and its noise seeds, hands tile ranges to connected workers and
 * builds, verifies and submits the proof for every hit they report.
 *
 * Worker side: --proxy-worker HOST[:PORT] connects to such a host and scans what it is given with a
 * local engine (the CPU GEMM in this build).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CP_PROXY_DEFAULT_PORT 41381
#define CP_PROXY_PROFILE_INT8 "pearl-int8-contig16-sparse1-v1"
/* Constant-64 signals: A and B^T are 64 everywhere workers scan, plus one random dummy row of A at
 * index m (the proof's A has m + 1 rows) that only the host writes. Workers need no signal seed. */
#define CP_PROXY_PROFILE_C64 "pearl-int8-contig16-const64-v1"
#define CP_PROXY_MAX_LINE 16384

/* --proxy-profile: which profiles a host accepts and a worker advertises (both sides). */
#define CP_PROXY_PROF_SPARSE1 1
#define CP_PROXY_PROF_CONST64 2
/* "sparse1", "const64" or "any" (both; the default). Returns 0 on success. */
int cp_proxy_set_profiles(const char* spec);
int cp_proxy_profiles(void);

/* ---- host (proxy backend) ---- */

/* --proxy-listen [ADDR:]PORT (default 0.0.0.0:41381). Call before cp_worker_init. */
int cp_proxy_host_set_listen(const char* spec);
/* --proxy-chunk N: largest assignment in hash tiles (0 = a whole attempt, the default). */
void cp_proxy_host_set_chunk(uint32_t tiles);
/* --proxy-max-m M: largest attempt height a worker may ask for (sizes the host's signal A buffer).
 * 0 = the default, max(--m, 16384). */
void cp_proxy_host_set_max_m(int m);
/* Rows the miner allocates for signal A: max(m, the --proxy-max-m limit) + 1 (const64 dummy row). */
int cp_proxy_host_signal_rows(int m);
/* Proven shape of the last hit cp_proxy_host_mine_attempt returned (rows m + 1 for const64). */
void cp_proxy_host_last_hit_shape(int* m, int* n);
/* Signal B^T for the last hit's proof: an all-64 n x K buffer the host keeps until shutdown for a
 * const64 hit, NULL for sparse1 (zero B^T). */
const int8_t* cp_proxy_host_last_hit_bt(void);
void cp_proxy_host_init(void);
int cp_proxy_host_is_ready(void);
void cp_proxy_host_shutdown(void);
void cp_proxy_host_begin_job(const uint8_t job_key[32], int m, int n, uint32_t cert_version);
/* The miner left the job (fee switch, reconnect, stop): cancel all live assignments. */
void cp_proxy_host_end_job(void);
int cp_proxy_host_mine_attempt(const uint32_t pool_tgt[8], int m, int n, int8_t* h_A_sig,
                               int* out_t_rows, int* out_t_cols, uint64_t* out_tiles_scanned);

/* ---- worker (--proxy-worker) ---- */

/* Attempt shape to ask the host for in hello (--m / --n given with --proxy-worker); 0, 0 = take the
 * host's default. */
void cp_proxy_worker_set_shape(int m, int n);

/* Connects (and reconnects) to the host and serves assignments until the process is stopped or
 * max_assignments (> 0) are done. Returns the process exit code. */
int cp_proxy_worker_run(const char* host, int port, int max_assignments);

/* ---- shared helpers (exposed for tests) ---- */

/* Parse "[ADDR:]PORT" or "HOST[:PORT]". Returns 0 on success. */
int cp_proxy_parse_endpoint(const char* spec, char* host, size_t host_len, int* port,
                            int default_port);
/* 64 hex digits, big-endian -> 8 little-endian words (word 0 least significant). */
int cp_proxy_be_hex_to_le_words(const char* hex, uint32_t out[8]);

#ifdef __cplusplus
}
#endif

#endif /* CP_PROXY_H */
