#ifndef CP_UTIL_H
#define CP_UTIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double cp_now_sec(void);
int cp_file_exists(const char* path);
void cp_path_to_posix(char* path);
void cp_path_abs(char* path, size_t cap);

void cp_init_workdir(void);

int cp_read_file_bin(const char* path, void* buf, size_t nbytes);
int cp_read_file_text(const char* path, char* out, int cap);
int cp_write_file_bin(const char* path, const void* buf, size_t nbytes);

void cp_bin_to_hex(const uint8_t* in, size_t n, char* out);
int cp_hex_to_bytes(const char* hex, uint8_t* out, int out_cap);

int cp_json_str(const char* json, const char* key, char* out, int outlen);
double cp_json_num(const char* json, const char* key);
/* Value of a member of the outermost object only (nested members are skipped), with
 * leading whitespace skipped; NULL if absent. */
const char* cp_json_member(const char* json, const char* key);
/* cp_json_str for a member of the outermost object only; 0 if absent, not a string, or
 * too long for out. */
int cp_json_member_str(const char* json, const char* key, char* out, int outlen);
/* A JSON-RPC response: the outermost object has an integer "id" (or a string holding one)
 * and no "method". */
int cp_json_rpc_response_id(const char* json, int* id);
/* 1 when a response carries a non-null "error", or "result" is false or null. */
int cp_json_rpc_rejected(const char* json);

/* Offline mock: unscaled target 2^(256 - D); the tile is applied once by cp_scale_jackpot_target. */
void cp_mock_target_from_difficulty(double difficulty, uint32_t tgt[8]);
/* Stratum fallback when mining.notify has no target: (0xFFFF << 208) / diff. */
void cp_pool_target_from_difficulty(double difficulty, uint32_t tgt[8]);
int cp_be_target_hex_to_le_words(const char* hex, uint32_t tgt[8]);
/* Inverse of cp_be_target_hex_to_le_words. Writes 64 hex chars + NUL into hex[65]. */
void cp_le_words_to_be_target_hex(const uint32_t tgt[8], char hex[65]);
/* Scale by a positive 32-bit work factor. Overflow saturates the target and returns 0. */
int cp_scale_target_le(uint32_t tgt[8], uint64_t factor);
/* Rank-penalized jackpot bound from unscaled pool target (LE words). */
void cp_scale_jackpot_target(const uint32_t pool_tgt[8], uint32_t bound[8]);
/* Work factor applied to pool target: h*w*(k/r)*PENALTY_BASE_RANK. */
uint64_t cp_jackpot_scale_factor(void);

int cp_send_all(int sock, const void* data, size_t len);
int cp_send_json(int sock, const char* json);

int cp_pp_num_row_parts(int m, int contiguous);
int cp_pp_num_col_parts(int n, int contiguous);
int cp_pp_num_row_periods(int m, int contiguous);
int cp_pp_num_col_periods(int n, int contiguous);
double cp_pp_macs_per_hash_tile(void);
void cp_pp_set_hash_tile(int h, int w);
int cp_pp_hash_tile_h(void);
int cp_pp_hash_tile_w(void);
double cp_pp_mac_rate_from_tiles(uint64_t tiles_scanned, double elapsed_sec);
void cp_pp_fmt_mac_rate(double mac_s, char* out, size_t out_sz);
void cp_log_attempt_timing(const char* tag, double prep_sec, double scan_sec, uint64_t tiles,
                           double post_sec);

/* Fill buf with cryptographically secure random bytes. Returns 0 on success, -1 on failure. */
int cp_random_bytes(void* buf, size_t n);
/* Convenience: 64-bit CSPRNG value (never zero). Returns 0 on success, -1 on failure. */
int cp_random_u64(uint64_t* out);

#ifdef __cplusplus
}
#endif

#endif /* CP_UTIL_H */
