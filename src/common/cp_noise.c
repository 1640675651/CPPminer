/*
 * pearl_noise.c — matrix generation, commitment seeds, and pearl_noise precompute.
 * Mirrors zk-pow/src/circuit/pearl_noise.rs and plain_proof_mine.py (CPU path).
 */

#include "cp_noise.h"
#include "cp_job_ctrl.h"
#include "blake3.h"
#include "blake3_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define B3_CHUNK 1024
#define B3_DIGEST 32
#define RANGE_MASK 63
#define ZERO_PT 16

const uint8_t PEARL_SEED_LABEL_A[32] = "A_tensor";
const uint8_t PEARL_SEED_LABEL_B[32] = "B_tensor";

/* scattered mining config (4096, 128) — pearl_mining.MiningConfiguration.to_bytes() */
const uint8_t PEARL_SCATTERED_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x07, 0x01, 0x01, 0x03, 0x00, 0x00, 0x00, 0x01,
    0x0f, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* pearl_mining.MiningConfiguration rows=[0..7] cols=[0..15] k=4096 r=128 */
const uint8_t PEARL_CONTIGUOUS_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* pearl_mining.MiningConfiguration rows=[0..7] cols=[0..7] k=4096 r=128 */
const uint8_t PEARL_CONTIGUOUS_8x8_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* pearl_mining.MiningConfiguration rows=[0..3] cols=[0..7] k=4096 r=128 */
const uint8_t PEARL_CONTIGUOUS_4x8_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* pearl_mining.MiningConfiguration rows=[0..15] cols=[0..15] k=4096 r=128 */
const uint8_t PEARL_CONTIGUOUS_16x16_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* pearl_mining.MiningConfiguration rows=[0..3] cols=[0..63] k=4096 r=128 */
const uint8_t PEARL_CONTIGUOUS_4x64_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* CUTLASS Case 9: interleaved 4x4 blocks — rows [0,1,2,3,16..19], cols [0,1,2,3,32..35]. */
const uint8_t PEARL_CUTLASS_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x03, 0x03, 0x01, 0x00, 0x00, 0x00, 0x03,
    0x07, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00
};

/* k=4096, rank=128, row offsets 0..7 and column offsets 0..19.
 * Each six-byte PeriodicPattern starts with (stride - 1, length - 1). */
const uint8_t PEARL_ONCHIP_8X20_CONFIG[52] = {
    0x00, 0x10, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x07, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x13, 0x00, 0x00, 0x00, 0x00
};

static int g_pearl_contiguous_tiles = 0;
static int g_pearl_contiguous_tile_mr = 8;
static int g_pearl_contiguous_tile_w = 16;
static int g_pearl_cutlass_fused = 0;

void pearl_set_contiguous_tiles(int on){
    g_pearl_contiguous_tiles = on ? 1 : 0;
}

void pearl_set_contiguous_tile_width(int w){
    g_pearl_contiguous_tile_w = (w == 8) ? 8 : 16;
}

void pearl_set_contiguous_tile_shape(int mr, int w){
    const int supported = (mr == 4 && (w == 8 || w == 64)) || (mr == 8 && (w == 8 || w == 16)) ||
                          (mr == 16 && w == 16);
    if(!supported)
        fprintf(stderr, "[proof] contiguous %dx%d hash tiles have no proof layout; proofs will not "
                        "verify (supported: 4x8, 4x64, 8x8, 8x16, 16x16)\n", mr, w);
    if(mr == 4)
        g_pearl_contiguous_tile_mr = 4;
    else if(mr == 16)
        g_pearl_contiguous_tile_mr = 16;
    else
        g_pearl_contiguous_tile_mr = 8;
    g_pearl_contiguous_tile_w = (w == 8 || w == 64) ? w : 16;
}

void pearl_set_cutlass_fused(int on){
    g_pearl_cutlass_fused = on ? 1 : 0;
}

static const uint8_t* pearl_active_mining_config(void){
    if(g_pearl_cutlass_fused && pearl_onchip_8x20())
        return PEARL_ONCHIP_8X20_CONFIG;
    if(g_pearl_cutlass_fused)
        return PEARL_CUTLASS_CONFIG;
    if(g_pearl_contiguous_tiles) {
        if(g_pearl_contiguous_tile_mr == 4 && g_pearl_contiguous_tile_w == 8)
            return PEARL_CONTIGUOUS_4x8_CONFIG;
        if(g_pearl_contiguous_tile_mr == 4 && g_pearl_contiguous_tile_w == 64)
            return PEARL_CONTIGUOUS_4x64_CONFIG;
        if(g_pearl_contiguous_tile_mr == 16 && g_pearl_contiguous_tile_w == 16)
            return PEARL_CONTIGUOUS_16x16_CONFIG;
        return g_pearl_contiguous_tile_w == 8 ? PEARL_CONTIGUOUS_8x8_CONFIG
                                              : PEARL_CONTIGUOUS_CONFIG;
    }
    return PEARL_SCATTERED_CONFIG;
}

static size_t padded_chunk_len(size_t raw_len){
    return (raw_len + B3_CHUNK - 1) / B3_CHUNK * B3_CHUNK;
}

static void blake3_digest(const uint8_t* data, size_t len,
                          const uint8_t* key_or_null, uint8_t out[32]){
    blake3_hasher h;
    if(key_or_null){
        blake3_hasher_init_keyed(&h, key_or_null);
    } else {
        blake3_hasher_init(&h);
    }
    blake3_hasher_update(&h, data, len);
    blake3_hasher_finalize(&h, out, 32);
}

static void get_random_hash(int index, const uint8_t seed[32], const uint8_t key[32],
                            int prepend_index, uint8_t out[32]){
    uint8_t msg[64];
    memset(msg, 0, sizeof(msg));
    int32_t prep = (int32_t)(1 + index);
    memcpy(msg + prepend_index * 4, &prep, 4);
    memcpy(msg + 32, seed, 32);
    blake3_digest(msg, sizeof(msg), key, out);
}

static uint32_t mul_hi_u32(uint32_t a, uint32_t b){
    return (uint32_t)(((uint64_t)a * b) >> 32);
}

static void generate_permutation_matrix(const uint8_t seed[32], const uint8_t key[32],
                                        int k, int rank, uint32_t* pairs_out){
    const int lines_per_hash = B3_DIGEST / 4;
    uint32_t rank_mask = (uint32_t)(rank - 1);
    for(int i = 0; i < k; i += lines_per_hash){
        uint8_t digest[32];
        get_random_hash(i / lines_per_hash, seed, key, 1, digest);
        for(int j = 0; j < lines_per_hash; j++){
            int col = i + j;
            if(col >= k) break;
            uint32_t w = (uint32_t)digest[j*4] | ((uint32_t)digest[j*4+1] << 8)
                       | ((uint32_t)digest[j*4+2] << 16) | ((uint32_t)digest[j*4+3] << 24);
            uint32_t first = w & rank_mask;
            uint32_t second = first ^ (1u + mul_hi_u32((uint32_t)(rank - 1), w));
            pairs_out[col * 2] = first;
            pairs_out[col * 2 + 1] = second;
        }
    }
}

static void generate_uniform_row(int row_idx, int num_cols,
                               const uint8_t seed[32], const uint8_t key[32],
                               int8_t* row_out){
    int start_idx = row_idx * num_cols;
    int block = start_idx / B3_DIGEST;
    int out_i = 0;
    while(block * B3_DIGEST < start_idx + num_cols){
        uint8_t digest[32];
        get_random_hash(block, seed, key, 0, digest);
        for(int k = 0; k < B3_DIGEST; k++){
            int idx = block * B3_DIGEST + k;
            if(idx >= start_idx && idx < start_idx + num_cols){
                row_out[out_i++] = (int8_t)((digest[k] & RANGE_MASK) - ZERO_PT);
            }
        }
        block++;
    }
}

static void matvec_sparse_perm(const uint32_t* pairs, int k,
                               const int8_t* vec, int8_t* out){
    for(int i = 0; i < k; i++){
        int32_t pos = (int32_t)vec[pairs[i * 2]];
        int32_t neg = (int32_t)vec[pairs[i * 2 + 1]];
        out[i] = (int8_t)(pos - neg);
    }
}

int pearl_effective_seed(const uint8_t* header, int header_len, uint64_t nonce,
                         uint8_t* out, int out_cap)
{
    if(!header || !out || header_len <= 0 || out_cap <= 0) return -1;
    if(nonce == 0){
        if(header_len > out_cap) return -1;
        memcpy(out, header, (size_t)header_len);
        return header_len;
    }
    uint8_t msg[128];
    if(header_len + 8 > (int)sizeof(msg)) return -1;
    memcpy(msg, header, (size_t)header_len);
    for(int i = 0; i < 8; i++)
        msg[header_len + i] = (uint8_t)(nonce >> (8 * i));
    if(out_cap < 32) return -1;
    blake3_digest(msg, (size_t)header_len + 8, NULL, out);
    return 32;
}

/* Returns 0 on ok, -1 if cancelled via pearl_job_should_cancel(). */
int pearl_generate_ab(const uint8_t* seed, int seed_len, int m, int n, int k,
                       int8_t* A_out, int8_t* Bt_out)
{
    #define XOF_CHUNK (256*1024)
    uint8_t* chunk = (uint8_t*)malloc(XOF_CHUNK);
    if(!chunk){ fprintf(stderr, "pearl_generate_ab: OOM\n"); exit(1); }

    const int log_step = (m >= 65536) ? 1 : 0;
    double t0 = 0.0;
#ifdef _OPENMP
    if(log_step) t0 = omp_get_wtime();
#endif

    blake3_hasher h;
    size_t total = (size_t)m * (size_t)k, off = 0;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, "matrix_A", 8);
    blake3_hasher_update(&h, seed, (size_t)seed_len);
    while(off < total){
        if(cp_job_should_cancel()){ free(chunk); return -1; }
        size_t n2 = total - off;
        if(n2 > XOF_CHUNK) n2 = XOF_CHUNK;
        blake3_hasher_finalize_seek(&h, off, chunk, n2);
        for(size_t x = 0; x < n2; x++)
            A_out[off + x] = (int8_t)((chunk[x] % 128) - 64);
        off += n2;
        if(log_step && (off == total || (off % (64u * 1024u * 1024u)) == 0))
            printf("[gen]   A: %.0f%%\n", 100.0 * (double)off / (double)total);
    }

    total = (size_t)n * (size_t)k; off = 0;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, "matrix_B", 8);
    blake3_hasher_update(&h, seed, (size_t)seed_len);
    while(off < total){
        if(cp_job_should_cancel()){ free(chunk); return -1; }
        size_t n2 = total - off;
        if(n2 > XOF_CHUNK) n2 = XOF_CHUNK;
        blake3_hasher_finalize_seek(&h, off, chunk, n2);
        for(size_t x = 0; x < n2; x++)
            Bt_out[off + x] = (int8_t)((chunk[x] % 128) - 64);
        off += n2;
        if(log_step && (off == total || (off % (64u * 1024u * 1024u)) == 0))
            printf("[gen]   B^T: %.0f%%\n", 100.0 * (double)off / (double)total);
    }
    free(chunk);
    if(log_step){
#ifdef _OPENMP
        printf("[gen]   A,B done in %.1fs\n", omp_get_wtime() - t0);
#else
        printf("[gen]   A,B done\n");
#endif
    }
    #undef XOF_CHUNK
    return 0;
}

static uint64_t pearl_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint64_t pearl_seed_to_u64(const uint8_t* seed, int seed_len)
{
    uint64_t s = 0;
    for(int i = 0; i < seed_len; i++)
        s ^= (uint64_t)seed[i] << ((i & 7) * 8);
    return s;
}

/* Miner-chosen random A; matches CUDA cp_gen_random_matrix_kernel (matrix_tag = 0). */
int pearl_generate_random_a(const uint8_t* seed, int seed_len, int m, int k,
                            int8_t* A_out)
{
    const uint64_t rng_seed = pearl_seed_to_u64(seed, seed_len);
    const size_t total = (size_t)m * (size_t)k;
    const int log_step = (m >= 65536) ? 1 : 0;
    double t0 = 0.0;
#ifdef _OPENMP
    if(log_step) t0 = omp_get_wtime();
#endif

    for(size_t idx = 0; idx < total; idx++){
        if((idx & 0xFFFF) == 0 && cp_job_should_cancel()) return -1;
        uint64_t s = rng_seed
                   ^ ((uint64_t)0 * 0xD1B54A32D192ED03ULL)
                   ^ (uint64_t)idx * 0x9E3779B97F4A7C15ULL;
        s = pearl_splitmix64(s);
        A_out[idx] = (int8_t)((int)((s >> 32) % 128u) - 64);
        if(log_step && idx > 0 && (idx % (64u * 1024u * 1024u)) == 0)
            printf("[gen]   random A: %.0f%%\n", 100.0 * (double)idx / (double)total);
    }

    if(log_step){
#ifdef _OPENMP
        printf("[gen]   random A done in %.1fs\n", omp_get_wtime() - t0);
#else
        printf("[gen]   random A done\n");
#endif
    }
    return 0;
}

/* One random row per nonce, as the GPU backends do it: row = splitmix64(seed ^ 0xD1B54A32D192ED03)
 * mod m, filled with the values pearl_generate_random_a gives that row for this seed. */
int pearl_fill_random_a_row(const uint8_t* seed, int seed_len, int m, int k, int8_t* A_inout,
                            int* row_out)
{
    if(!A_inout || m <= 0 || k <= 0)
        return -1;
    const uint64_t rng_seed = pearl_seed_to_u64(seed, seed_len);
    const int row = (int)(pearl_splitmix64(rng_seed ^ 0xD1B54A32D192ED03ULL) % (uint64_t)m);
    const size_t base = (size_t)row * (size_t)k;
    for(int j = 0; j < k; j++){
        const uint64_t s = pearl_splitmix64(rng_seed ^ (uint64_t)(base + (size_t)j) * 0x9E3779B97F4A7C15ULL);
        A_inout[base + (size_t)j] = (int8_t)((int)((s >> 32) % 128u) - 64);
    }
    if(row_out)
        *row_out = row;
    return 0;
}

/* One random [-64,63] write per column; ~k stores. Does not clear other entries. */
int pearl_perturb_random_a_one_per_col(const uint8_t* seed, int seed_len, int m, int k,
                                       int8_t* A_inout)
{
    return pearl_perturb_random_a_one_per_col_ex(seed, seed_len, m, k, A_inout, NULL);
}

int pearl_perturb_random_a_one_per_col_ex(const uint8_t* seed, int seed_len, int m, int k,
                                          int8_t* A_inout, uint64_t* offsets_out)
{
    if(!A_inout || m <= 0 || k <= 0)
        return -1;

    const uint64_t rng_seed = pearl_seed_to_u64(seed, seed_len);
    const uint32_t m_u = (uint32_t)m;

    for(int j = 0; j < k; j++){
        uint64_t s = rng_seed ^ (uint64_t)j * 0x9E3779B97F4A7C15ULL;
        s = pearl_splitmix64(s);
        const int row = (int)((uint32_t)s % m_u);
        s = pearl_splitmix64(s);
        const int8_t val = (int8_t)((int)((uint32_t)(s >> 32) % 128u) - 64);
        A_inout[(size_t)row * (size_t)k + (size_t)j] = val;
        if(offsets_out)
            offsets_out[j] = (uint64_t)row * (uint64_t)k + (uint64_t)j;
    }
    return 0;
}

void pearl_job_key(const uint8_t* header, int header_len, uint8_t out32[32]){
    uint8_t buf[128];
    memcpy(buf, header, (size_t)header_len);
    memcpy(buf + header_len, pearl_active_mining_config(), 52);
    blake3_digest(buf, (size_t)header_len + 52, NULL, out32);
}

/* Domain salts: blake3("pearl/cert-v3/noise-seed/{A,B}") — pinned in pearl seed.rs. */
static const uint8_t PEARL_SEED_SALT_A[32] = {
    0x82, 0x49, 0x40, 0x6c, 0xa0, 0xed, 0x15, 0x16, 0x96, 0x16, 0xf6, 0x92, 0xfc, 0xf0, 0x76, 0xf8,
    0x92, 0xdb, 0xdb, 0x2a, 0x70, 0x23, 0xb8, 0x52, 0xf0, 0xd4, 0x77, 0x19, 0xc3, 0x90, 0x01, 0x7b
};
static const uint8_t PEARL_SEED_SALT_B[32] = {
    0x11, 0x30, 0x06, 0x32, 0xec, 0x63, 0x01, 0xca, 0x2b, 0xe2, 0xaf, 0x71, 0x8b, 0x3f, 0x4d, 0x4f,
    0x1a, 0xe9, 0xc6, 0x39, 0x88, 0xe8, 0xcc, 0x04, 0x48, 0x44, 0x30, 0x1d, 0x71, 0xb8, 0x9a, 0xa9
};

static void pearl_bind_message(const uint8_t root[32], uint32_t dim, uint8_t msg[64])
{
    memset(msg, 0, 64);
    memcpy(msg, root, 32);
    msg[32] = (uint8_t)(dim);
    msg[33] = (uint8_t)(dim >> 8);
    msg[34] = (uint8_t)(dim >> 16);
    msg[35] = (uint8_t)(dim >> 24);
}

void pearl_bind_root_a(const uint8_t hash_a[32], uint32_t m, uint8_t out[32])
{
    uint8_t msg[64];
    pearl_bind_message(hash_a, m, msg);
    blake3_digest(msg, 64, PEARL_SEED_SALT_A, out);
}

void pearl_bind_root_b(const uint8_t hash_b[32], uint32_t n, uint8_t out[32])
{
    uint8_t msg[64];
    pearl_bind_message(hash_b, n, msg);
    blake3_digest(msg, 64, PEARL_SEED_SALT_B, out);
}

void pearl_a_noise_seed_from_hash(const uint8_t b_noise_seed[32],
                                  const uint8_t hash_a[32],
                                  uint32_t m, int salted,
                                  uint8_t a_noise_seed[32])
{
    uint8_t bound_a[32];
    const uint8_t* root_a = hash_a;
    if(salted){
        pearl_bind_root_a(hash_a, m, bound_a);
        root_a = bound_a;
    }
    uint8_t a_in[64];
    memcpy(a_in, b_noise_seed, 32);
    memcpy(a_in + 32, root_a, 32);
    blake3_digest(a_in, 64, NULL, a_noise_seed);
}

void pearl_derive_noise_seeds(const uint8_t job_key[32],
                              const uint8_t hash_a[32], const uint8_t hash_b[32],
                              uint32_t m, uint32_t n, int salted,
                              uint8_t b_noise_seed[32], uint8_t a_noise_seed[32])
{
    uint8_t bound_a[32], bound_b[32];
    const uint8_t* root_a = hash_a;
    const uint8_t* root_b = hash_b;
    if(salted){
        pearl_bind_root_a(hash_a, m, bound_a);
        pearl_bind_root_b(hash_b, n, bound_b);
        root_a = bound_a;
        root_b = bound_b;
    }

    uint8_t b_in[64];
    memcpy(b_in, job_key, 32);
    memcpy(b_in + 32, root_b, 32);
    blake3_digest(b_in, 64, NULL, b_noise_seed);

    pearl_a_noise_seed_from_hash(b_noise_seed, root_a, m, 0, a_noise_seed);
}

void pearl_commitment_seeds(const uint8_t job_key[32],
                            const int8_t* A, const int8_t* Bt,
                            int m, int n, int k, int salted,
                            uint8_t b_noise_seed[32], uint8_t a_noise_seed[32])
{
    const int log_step = (m >= 65536) ? 1 : 0;
    double t0 = 0.0;
#ifdef _OPENMP
    if(log_step) t0 = omp_get_wtime();
#endif

    size_t raw_a = (size_t)m * (size_t)k;
    size_t raw_b = (size_t)n * (size_t)k;

    uint8_t hash_a[32], hash_b[32];
    pearl_keyed_digest_int8(A, raw_a, job_key, hash_a);
    pearl_keyed_digest_int8(Bt, raw_b, job_key, hash_b);

    pearl_derive_noise_seeds(job_key, hash_a, hash_b, (uint32_t)m, (uint32_t)n, salted,
                             b_noise_seed, a_noise_seed);

    if(log_step){
#ifdef _OPENMP
        printf("[gen]   commitment seeds done in %.1fs\n", omp_get_wtime() - t0);
#else
        printf("[gen]   commitment seeds done\n");
#endif
    }
}

static int pearl_keyed_matrix_digest_chunks_fill(const uint8_t* data, size_t raw_len,
                                                 size_t pad_len, uint8_t fill,
                                                 const uint8_t job_key[32], uint8_t out[32]);

static int pearl_keyed_matrix_digest_chunks(const uint8_t* data, size_t raw_len,
                                            size_t pad_len,
                                            const uint8_t job_key[32], uint8_t out[32])
{
    return pearl_keyed_matrix_digest_chunks_fill(data, raw_len, pad_len, 0, job_key, out);
}

void pearl_keyed_matrix_digest(const uint8_t* data, size_t len,
                               const uint8_t job_key[32], uint8_t out[32])
{
    if(pearl_keyed_matrix_digest_chunks(data, len, len, job_key, out) != 0)
        blake3_digest(data, len, job_key, out);
}

static void pearl_keyed_chunk_cv_cpu(const uint8_t key[32], uint64_t chunk_idx,
                                     const uint8_t* chunk, int chunk_len,
                                     uint8_t cv_out[32])
{
    uint32_t kw[8], cv[8];
    load_key_words(key, kw);
    memcpy(cv, kw, 32);
    int pos = 0;
    int blocks_compressed = 0;
    while(chunk_len - pos > (int)BLAKE3_BLOCK_LEN){
        uint8_t fl = (uint8_t)(KEYED_HASH | (blocks_compressed == 0 ? CHUNK_START : 0));
        blake3_compress_in_place(cv, chunk + (size_t)pos, BLAKE3_BLOCK_LEN, chunk_idx, fl);
        blocks_compressed++;
        pos += (int)BLAKE3_BLOCK_LEN;
    }
    uint8_t tail[BLAKE3_BLOCK_LEN];
    memset(tail, 0, sizeof(tail));
    int tail_len = chunk_len - pos;
    if(tail_len > 0) memcpy(tail, chunk + (size_t)pos, (size_t)tail_len);
    blake3_compress_in_place(cv, tail, (uint8_t)tail_len, chunk_idx,
                             (uint8_t)(KEYED_HASH | CHUNK_END |
                                       (blocks_compressed == 0 ? CHUNK_START : 0)));
    store_cv_words(cv_out, cv);
}

/* Keyed Merkle digest of raw_len bytes zero-padded to pad_len. data = NULL: every one of the
 * raw_len bytes is fill (a constant matrix, never materialized). */
static int pearl_keyed_matrix_digest_chunks_fill(const uint8_t* data, size_t raw_len,
                                                 size_t pad_len, uint8_t fill,
                                                 const uint8_t job_key[32], uint8_t out[32])
{
    if(pad_len == 0 || (pad_len % B3_CHUNK) != 0) return -1;
    int num_chunks = (int)(pad_len / B3_CHUNK);
    if(num_chunks == 1){
        uint8_t chunk[B3_CHUNK];
        memset(chunk, 0, B3_CHUNK);
        if(raw_len > 0){
            size_t n = raw_len;
            if(n > B3_CHUNK) n = B3_CHUNK;
            if(data) memcpy(chunk, data, n);
            else memset(chunk, fill, n);
        }
        blake3_digest(chunk, pad_len, job_key, out);
        return 0;
    }

    uint8_t* cvs = (uint8_t*)malloc((size_t)num_chunks * BLAKE3_OUT_LEN);
    if(!cvs) return -1;

    int i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(i = 0; i < num_chunks; i++){
        uint8_t chunk[B3_CHUNK];
        size_t off = (size_t)i * B3_CHUNK;
        memset(chunk, 0, B3_CHUNK);
        if(off < raw_len){
            size_t n = raw_len - off;
            if(n > B3_CHUNK) n = B3_CHUNK;
            if(data) memcpy(chunk, data + off, n);
            else memset(chunk, fill, n);
        }
        pearl_keyed_chunk_cv_cpu(job_key, (uint64_t)i, chunk, B3_CHUNK,
                                 cvs + (size_t)i * BLAKE3_OUT_LEN);
    }

    int rc = pearl_root_from_chunk_cvs(cvs, num_chunks, job_key, out);
    free(cvs);
    return rc;
}

static int pearl_keyed_matrix_root_via_chunks(const uint8_t* data, size_t pad_len,
                                              const uint8_t job_key[32], uint8_t out[32])
{
    return pearl_keyed_matrix_digest_chunks(data, pad_len, pad_len, job_key, out);
}

int pearl_test_keyed_matrix_root(int m, int n, int k)
{
    size_t raw_a = (size_t)m * (size_t)k;
    size_t pad_a = padded_chunk_len(raw_a);
    uint8_t job_key[32];
    uint8_t* pa = (uint8_t*)malloc(pad_a);
    if(!pa) return -1;
    for(size_t i = 0; i < raw_a; i++) pa[i] = (uint8_t)((int8_t)((i * 17 + 3) % 127) - 64);
    memset(pa + raw_a, 0, pad_a - raw_a);
    for(int i = 0; i < 32; i++) job_key[i] = (uint8_t)(i * 11 + 7);

    uint8_t ref[32], via[32];
    blake3_digest(pa, pad_a, job_key, ref);
    if(pearl_keyed_matrix_root_via_chunks(pa, pad_a, job_key, via) != 0){
        free(pa);
        return -1;
    }
    int ok = memcmp(ref, via, 32) == 0;
    if(!ok){
        fprintf(stderr, "[align-test] keyed matrix root mismatch (m=%d n=%d k=%d pad=%zu)\n",
                m, n, k, pad_a);
    }
    free(pa);
    return ok ? 0 : -1;
}

int pearl_test_get_random_hash(void)
{
    uint8_t seed[32], key[32], ref[32], msg[64];
    for(int i = 0; i < 32; i++){ seed[i] = (uint8_t)(i + 3); key[i] = (uint8_t)(i + 5); }
    memset(msg, 0, sizeof(msg));
    int32_t prep = (int32_t)(1 + 7);
    memcpy(msg + 4, &prep, 4);
    memcpy(msg + 32, seed, 32);
    blake3_digest(msg, sizeof(msg), key, ref);

    uint8_t via[32];
    get_random_hash(7, seed, key, 1, via);
    if(memcmp(ref, via, 32) != 0){
        fprintf(stderr, "[align-test] get_random_hash mismatch\n");
        return -1;
    }

    /* Perm-pair path uses exactly 64-byte keyed messages; spot-check several indices. */
    static const int perm_indices[] = {0, 1, 7, 511, 512};
    for(size_t t = 0; t < sizeof(perm_indices) / sizeof(perm_indices[0]); t++){
        int idx = perm_indices[t];
        get_random_hash(idx, PEARL_SEED_LABEL_A, key, 1, via);
        memset(msg, 0, sizeof(msg));
        prep = (int32_t)(1 + idx);
        memcpy(msg + 4, &prep, 4);
        memcpy(msg + 32, PEARL_SEED_LABEL_A, 32);
        blake3_digest(msg, sizeof(msg), key, ref);
        if(memcmp(ref, via, 32) != 0){
            fprintf(stderr, "[align-test] perm hash idx=%d mismatch\n", idx);
            return -1;
        }
    }
    return 0;
}

static int pearl_test_salted_seeds(void)
{
    /* Pinned vectors from pearl zk-pow api/seed.rs commitment_hash_pinned_vectors. */
    uint8_t job_key[32], hash_a[32], hash_b[32];
    memset(job_key, 0x11, 32);
    memset(hash_a, 0xAA, 32);
    memset(hash_b, 0xBB, 32);
    const uint32_t m = 192, n = 320;

    static const uint8_t expect_legacy_b[32] = {
        0xad, 0xd6, 0xf7, 0xea, 0x5f, 0xee, 0xbf, 0x89, 0xc8, 0xa7, 0x7e, 0x2e, 0xbf, 0xa0, 0xd8, 0x24,
        0x42, 0xe7, 0xdb, 0xb0, 0x04, 0x6d, 0xbd, 0x48, 0x97, 0x18, 0x61, 0xd1, 0x2f, 0xcb, 0x01, 0x77
    };
    static const uint8_t expect_legacy_a[32] = {
        0x48, 0x3b, 0x07, 0xb6, 0xf7, 0x31, 0x05, 0x03, 0x0b, 0x94, 0x82, 0x25, 0x5f, 0x37, 0x72, 0x3f,
        0x3f, 0xed, 0x69, 0xae, 0x91, 0x67, 0x24, 0xee, 0x82, 0x91, 0x84, 0x8b, 0x8c, 0x28, 0x79, 0x4b
    };
    static const uint8_t expect_salted_b[32] = {
        0x60, 0xed, 0x9b, 0x73, 0xc5, 0xa9, 0x59, 0x9b, 0x20, 0x0b, 0x6c, 0xd5, 0x63, 0xe7, 0xf0, 0xd5,
        0xd9, 0xa6, 0x7d, 0x24, 0x02, 0xd8, 0x5f, 0xd4, 0xef, 0x96, 0x6c, 0x58, 0x00, 0x80, 0xd0, 0xe5
    };
    static const uint8_t expect_salted_a[32] = {
        0x30, 0x17, 0x84, 0x16, 0x80, 0x05, 0xec, 0x83, 0x3a, 0xb0, 0xaa, 0x60, 0x00, 0x6f, 0x7f, 0xe7,
        0xfa, 0xaa, 0x95, 0x30, 0x7d, 0x8c, 0x1f, 0xc6, 0x81, 0x9b, 0x2f, 0xfd, 0xd7, 0x17, 0xec, 0xcf
    };

    uint8_t b[32], a[32];
    pearl_derive_noise_seeds(job_key, hash_a, hash_b, m, n, 0, b, a);
    if(memcmp(b, expect_legacy_b, 32) != 0 || memcmp(a, expect_legacy_a, 32) != 0){
        fprintf(stderr, "[align-test] legacy seed vector mismatch\n");
        return -1;
    }
    pearl_derive_noise_seeds(job_key, hash_a, hash_b, m, n, 1, b, a);
    if(memcmp(b, expect_salted_b, 32) != 0 || memcmp(a, expect_salted_a, 32) != 0){
        fprintf(stderr, "[align-test] salted seed vector mismatch\n");
        return -1;
    }
    return 0;
}

int pearl_run_alignment_tests(void)
{
    static const int cases[][3] = {
        {1, 1, 1024},
        {4, 4, 256},
        {32, 32, 1024},
        {128, 128, 4096},
    };
    if(pearl_test_get_random_hash() != 0) return -1;
    if(pearl_test_salted_seeds() != 0) return -1;
    for(size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++){
        if(pearl_test_keyed_matrix_root(cases[i][0], cases[i][1], cases[i][2]) != 0)
            return -1;
    }
    printf("[align-test] CPU keyed hash + chunk root + salted seeds OK (small cases)\n");
    fflush(stdout);
    return 0;
}

void pearl_get_random_hash(int index, const uint8_t seed[32], const uint8_t key[32],
                           int prepend_index, uint8_t out[32])
{
    get_random_hash(index, seed, key, prepend_index, out);
}

void pearl_keyed_digest_int8(const int8_t* mat, size_t raw_len,
                             const uint8_t job_key[32], uint8_t out[32])
{
    size_t pad_len = padded_chunk_len(raw_len);
    if(pearl_keyed_matrix_digest_chunks((const uint8_t*)mat, raw_len, pad_len,
                                        job_key, out) != 0){
        fprintf(stderr, "pearl_keyed_digest_int8: digest failed pad=%zu\n", pad_len);
        exit(1);
    }
}

void pearl_a_noise_seed_from_a(const uint8_t job_key[32],
                               const uint8_t b_noise_seed[32],
                               const int8_t* A, int m, int k, int salted,
                               uint8_t a_noise_seed[32])
{
    const int log_step = (m >= 65536) ? 1 : 0;
    double t0 = 0.0;
#ifdef _OPENMP
    if(log_step) t0 = omp_get_wtime();
#endif

    size_t raw_a = (size_t)m * (size_t)k;
    uint8_t hash_a[32];
    pearl_keyed_digest_int8(A, raw_a, job_key, hash_a);

    pearl_a_noise_seed_from_hash(b_noise_seed, hash_a, (uint32_t)m, salted, a_noise_seed);

    if(log_step){
#ifdef _OPENMP
        printf("[gen]   commitment seeds done in %.1fs (A-only)\n", omp_get_wtime() - t0);
#else
        printf("[gen]   commitment seeds done (A-only)\n");
#endif
    }
}

int pearl_run_alignment_tests_prod(int m, int n, int k)
{
    size_t raw_a = (size_t)m * (size_t)k;
    size_t pad_a = padded_chunk_len(raw_a);
    int num_chunks = (int)(pad_a / B3_CHUNK);
    printf("[align-test-prod] CPU keyed Merkle m=%d n=%d k=%d pad=%zu chunks=%d (~%.1f MiB)\n",
           m, n, k, pad_a, num_chunks, (double)pad_a / (1024.0 * 1024.0));
    fflush(stdout);
    if(pearl_test_keyed_matrix_root(m, n, k) != 0) return -1;
    printf("[align-test-prod] CPU keyed Merkle OK\n");
    fflush(stdout);
    return 0;
}

void pearl_build_perm_pairs_a(const uint8_t noise_seed[32], int k, int rank,
                              uint32_t* pairs_out)
{
    generate_permutation_matrix(PEARL_SEED_LABEL_A, noise_seed, k, rank, pairs_out);
}

void pearl_build_perm_pairs_b(const uint8_t noise_seed[32], int k, int rank,
                              uint32_t* pairs_out)
{
    generate_permutation_matrix(PEARL_SEED_LABEL_B, noise_seed, k, rank, pairs_out);
}

void pearl_fuse_noise_row_a_buf(int row, int k, int rank,
                                const uint8_t a_noise_seed[32],
                                const uint32_t* pairs, const int8_t* signal_row,
                                int8_t* noisy_row, int8_t* el_buf, int8_t* nr_buf)
{
    generate_uniform_row(row, rank, PEARL_SEED_LABEL_A, a_noise_seed, el_buf);
    matvec_sparse_perm(pairs, k, el_buf, nr_buf);
    for(int l = 0; l < k; l++)
        noisy_row[l] = (int8_t)((int32_t)signal_row[l] + (int32_t)nr_buf[l]);
}

void pearl_fuse_noise_row_b_buf(int col, int k, int rank,
                                const uint8_t b_noise_seed[32],
                                const uint32_t* pairs, const int8_t* signal_row,
                                int8_t* noisy_row, int8_t* el_buf, int8_t* nr_buf)
{
    generate_uniform_row(col, rank, PEARL_SEED_LABEL_B, b_noise_seed, el_buf);
    matvec_sparse_perm(pairs, k, el_buf, nr_buf);
    for(int l = 0; l < k; l++){
        int32_t sig = signal_row ? (int32_t)signal_row[l] : 0;
        noisy_row[l] = (int8_t)(sig + (int32_t)nr_buf[l]);
    }
}

void pearl_fuse_noise_row_a(int row, int k, int rank,
                            const uint8_t a_noise_seed[32],
                            const uint32_t* pairs, const int8_t* signal_row,
                            int8_t* noisy_row)
{
    int8_t el[512];
    int8_t* nr = (int8_t*)malloc((size_t)k);
    if(!nr) return;
    if(rank > (int)sizeof(el)){ free(nr); return; }
    pearl_fuse_noise_row_a_buf(row, k, rank, a_noise_seed, pairs, signal_row,
                               noisy_row, el, nr);
    free(nr);
}

void pearl_fuse_noise_row_b(int col, int k, int rank,
                            const uint8_t b_noise_seed[32],
                            const uint32_t* pairs, const int8_t* signal_row,
                            int8_t* noisy_row)
{
    int8_t br[512];
    int8_t* nr = (int8_t*)malloc((size_t)k);
    if(!nr) return;
    if(rank > (int)sizeof(br)){ free(nr); return; }
    pearl_fuse_noise_row_b_buf(col, k, rank, b_noise_seed, pairs, signal_row,
                               noisy_row, br, nr);
    free(nr);
}

static size_t pearl_popcnt64(uint64_t x){
#if defined(__GNUC__) || defined(__clang__)
    return (size_t)__builtin_popcountll(x);
#else
    size_t c = 0;
    while(x){ c += (size_t)(x & 1); x >>= 1; }
    return c;
#endif
}

typedef struct {
    uint32_t input_cv[8];
    uint64_t counter;
    uint8_t block[BLAKE3_BLOCK_LEN];
    uint8_t block_len;
    uint8_t flags;
} pearl_output_t;

static pearl_output_t pearl_make_output(const uint32_t input_cv[8],
    const uint8_t block[BLAKE3_BLOCK_LEN], uint8_t block_len,
    uint64_t counter, uint8_t flags)
{
    pearl_output_t ret;
    memcpy(ret.input_cv, input_cv, 32);
    memcpy(ret.block, block, BLAKE3_BLOCK_LEN);
    ret.block_len = block_len;
    ret.counter = counter;
    ret.flags = flags;
    return ret;
}

static void pearl_output_chaining_value(const pearl_output_t* self, uint8_t cv[32]){
    uint32_t cv_words[8];
    memcpy(cv_words, self->input_cv, 32);
    blake3_compress_in_place(cv_words, self->block, self->block_len,
                            self->counter, self->flags);
    store_cv_words(cv, cv_words);
}

static void pearl_output_root_bytes(const pearl_output_t* self, uint8_t out[32])
{
    uint32_t cv_words[8];
    memcpy(cv_words, self->input_cv, 32);
    uint8_t wide[64];
    blake3_compress_xof(cv_words, self->block, self->block_len,
                        self->counter, (uint8_t)(self->flags | ROOT), wide);
    memcpy(out, wide, 32);
}

static pearl_output_t pearl_parent_output(const uint8_t block[BLAKE3_BLOCK_LEN],
    const uint32_t key[8], uint8_t flags)
{
    return pearl_make_output(key, block, BLAKE3_BLOCK_LEN, 0, flags | PARENT);
}

static void pearl_merge_cv_stack(uint8_t* stack, size_t* stack_len,
    const uint32_t key[8], uint8_t flags, uint64_t chunk_counter)
{
    size_t post = pearl_popcnt64(chunk_counter);
    while(*stack_len > post){
        uint8_t* parent_node = stack + (*stack_len - 2) * BLAKE3_OUT_LEN;
        pearl_output_t output = pearl_parent_output(parent_node, key, flags);
        pearl_output_chaining_value(&output, parent_node);
        *stack_len -= 1;
    }
}

static void pearl_push_chunk_cv(uint8_t* stack, size_t* stack_len,
    const uint32_t key[8], uint8_t flags,
    const uint8_t new_cv[32], uint64_t chunk_counter)
{
    pearl_merge_cv_stack(stack, stack_len, key, flags, chunk_counter);
    memcpy(stack + (*stack_len) * BLAKE3_OUT_LEN, new_cv, BLAKE3_OUT_LEN);
    *stack_len += 1;
}

int pearl_root_from_chunk_cvs(const uint8_t* chunk_cvs, int num_chunks,
                              const uint8_t job_key[32], uint8_t out[32])
{
    if(num_chunks <= 1) return -1;
    uint32_t key_words[8];
    load_key_words(job_key, key_words);
    uint8_t stack[(BLAKE3_MAX_DEPTH + 1) * BLAKE3_OUT_LEN];
    size_t stack_len = 0;
    const uint8_t flags = KEYED_HASH;

    for(int i = 0; i < num_chunks; i++){
        pearl_push_chunk_cv(stack, &stack_len, key_words, flags,
                            chunk_cvs + (size_t)i * BLAKE3_OUT_LEN,
                            (uint64_t)i);
    }
    if(stack_len < 2) return -1;

    pearl_output_t output;
    size_t cvs_remaining = stack_len - 2;
    output = pearl_parent_output(stack + cvs_remaining * BLAKE3_OUT_LEN, key_words, flags);
    while(cvs_remaining > 0){
        cvs_remaining--;
        uint8_t parent_block[BLAKE3_BLOCK_LEN];
        memcpy(parent_block, stack + cvs_remaining * BLAKE3_OUT_LEN, 32);
        pearl_output_chaining_value(&output, parent_block + 32);
        output = pearl_parent_output(parent_block, key_words, flags);
    }
    pearl_output_root_bytes(&output, out);
    return 0;
}

/* ---- Incremental keyed matrix digest (cp_noise.h) ----
 * Level 0 holds every chunk chaining value; level j holds the (num_chunks >> j) complete
 * parents covering chunks [i * 2^j, (i + 1) * 2^j). The BLAKE3 tree over num_chunks chunks
 * is the perfect subtrees of num_chunks' binary decomposition, merged right to left, so
 * the root needs only those subtree tops (one per set bit) plus the final merge. */

#define PEARL_MH_MAX_LEVELS 64

struct PearlMatrixHash {
    int valid;
    uint8_t key[32];
    uint32_t key_words[8];
    const void* data;
    size_t raw_len;
    size_t num_chunks;
    int num_levels;
    uint8_t* level[PEARL_MH_MAX_LEVELS];
    uint32_t* idx;                  /* scratch: dirty node indices of one level */
    size_t idx_cap;
};

PearlMatrixHash* pearl_matrix_hash_create(void)
{
    return (PearlMatrixHash*)calloc(1, sizeof(PearlMatrixHash));
}

static void pearl_mh_release(PearlMatrixHash* h)
{
    for(int j = 0; j < PEARL_MH_MAX_LEVELS; j++){
        free(h->level[j]);
        h->level[j] = NULL;
    }
    free(h->idx);
    h->idx = NULL;
    h->idx_cap = 0;
    h->num_levels = 0;
    h->valid = 0;
}

void pearl_matrix_hash_free(PearlMatrixHash* h)
{
    if(!h) return;
    pearl_mh_release(h);
    free(h);
}

void pearl_matrix_hash_invalidate(PearlMatrixHash* h)
{
    if(h) h->valid = 0;
}

static void pearl_mh_chunk_cv(const PearlMatrixHash* h, const uint8_t* data, size_t i,
                              uint8_t out[32])
{
    const size_t off = i * B3_CHUNK;
    if(off + B3_CHUNK <= h->raw_len){
        pearl_keyed_chunk_cv_cpu(h->key, (uint64_t)i, data + off, B3_CHUNK, out);
    } else {
        uint8_t chunk[B3_CHUNK];
        memset(chunk, 0, B3_CHUNK);
        if(off < h->raw_len) memcpy(chunk, data + off, h->raw_len - off);
        pearl_keyed_chunk_cv_cpu(h->key, (uint64_t)i, chunk, B3_CHUNK, out);
    }
}

/* Parent of the two adjacent chaining values at children[0..63]. */
static void pearl_mh_parent_cv(const PearlMatrixHash* h, const uint8_t* children,
                               uint8_t out[32])
{
    pearl_output_t o = pearl_parent_output(children, h->key_words, KEYED_HASH);
    pearl_output_chaining_value(&o, out);
}

static int pearl_mh_alloc_levels(PearlMatrixHash* h)
{
    const size_t n = h->num_chunks;
    int top = 0;
    while(((size_t)2 << top) <= n) top++;
    h->num_levels = top + 1;
    for(int j = 0; j <= top; j++){
        h->level[j] = (uint8_t*)malloc((n >> j) * BLAKE3_OUT_LEN);
        if(!h->level[j]) return -1;
    }
    return 0;
}

/* Every complete parent above level 0. */
static void pearl_mh_build_parents(PearlMatrixHash* h)
{
    const size_t n = h->num_chunks;
    long i;
    for(int j = 1; j < h->num_levels; j++){
        const long len = (long)(n >> j);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(i = 0; i < len; i++)
            pearl_mh_parent_cv(h, h->level[j - 1] + (size_t)i * 2 * BLAKE3_OUT_LEN,
                               h->level[j] + (size_t)i * BLAKE3_OUT_LEN);
    }
}

static int pearl_mh_build(PearlMatrixHash* h, const uint8_t* data)
{
    if(pearl_mh_alloc_levels(h) != 0) return -1;
    const size_t n = h->num_chunks;
    long i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(i = 0; i < (long)n; i++)
        pearl_mh_chunk_cv(h, data, (size_t)i, h->level[0] + (size_t)i * BLAKE3_OUT_LEN);
    pearl_mh_build_parents(h);
    return 0;
}

static int pearl_mh_cmp_u32(const void* a, const void* b)
{
    const uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
    return x < y ? -1 : x > y;
}

static int pearl_mh_update(PearlMatrixHash* h, const uint8_t* data, const uint64_t* offsets,
                           size_t n_dirty, size_t* rehashed)
{
    if(h->idx_cap < n_dirty){
        free(h->idx);
        h->idx = (uint32_t*)malloc(n_dirty * sizeof(uint32_t));
        if(!h->idx){
            h->idx_cap = 0;
            return -1;
        }
        h->idx_cap = n_dirty;
    }
    size_t cnt = 0;
    for(size_t t = 0; t < n_dirty; t++){
        const uint64_t c = offsets[t] / B3_CHUNK;
        if(c < h->num_chunks) h->idx[cnt++] = (uint32_t)c;
    }
    qsort(h->idx, cnt, sizeof(uint32_t), pearl_mh_cmp_u32);
    size_t w = 0;
    for(size_t t = 0; t < cnt; t++)
        if(w == 0 || h->idx[w - 1] != h->idx[t]) h->idx[w++] = h->idx[t];
    cnt = w;
    if(rehashed) *rehashed = cnt;

    long t;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(t = 0; t < (long)cnt; t++)
        pearl_mh_chunk_cv(h, data, h->idx[t], h->level[0] + (size_t)h->idx[t] * BLAKE3_OUT_LEN);

    /* Parents of dirty nodes, level by level; the lists stay sorted, so duplicates are
     * adjacent. A node with no complete parent is a subtree top used directly by the root. */
    for(int j = 1; j < h->num_levels && cnt > 0; j++){
        const size_t len = h->num_chunks >> j;
        w = 0;
        for(size_t s = 0; s < cnt; s++){
            const uint32_t v = h->idx[s] >> 1;
            if(v < len && (w == 0 || h->idx[w - 1] != v)) h->idx[w++] = v;
        }
        cnt = w;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(t = 0; t < (long)cnt; t++)
            pearl_mh_parent_cv(h, h->level[j - 1] + (size_t)h->idx[t] * 2 * BLAKE3_OUT_LEN,
                               h->level[j] + (size_t)h->idx[t] * BLAKE3_OUT_LEN);
    }
    return 0;
}

static void pearl_mh_root(const PearlMatrixHash* h, uint8_t out[32])
{
    const uint8_t* stack[PEARL_MH_MAX_LEVELS + 1];
    int s = 0;
    size_t start = 0;
    for(int j = h->num_levels - 1; j >= 0; j--){
        if(h->num_chunks & ((size_t)1 << j)){
            stack[s++] = h->level[j] + (start >> j) * BLAKE3_OUT_LEN;
            start += (size_t)1 << j;
        }
    }
    if(s == 1){
        /* A power of two: the root is the top node itself, merged from its children. */
        const uint8_t* children = h->level[h->num_levels - 2];
        stack[0] = children;
        stack[1] = children + BLAKE3_OUT_LEN;
        s = 2;
    }
    uint8_t block[BLAKE3_BLOCK_LEN];
    memcpy(block, stack[s - 2], BLAKE3_OUT_LEN);
    memcpy(block + BLAKE3_OUT_LEN, stack[s - 1], BLAKE3_OUT_LEN);
    pearl_output_t output = pearl_parent_output(block, h->key_words, KEYED_HASH);
    for(int r = s - 3; r >= 0; r--){
        uint8_t parent_block[BLAKE3_BLOCK_LEN];
        memcpy(parent_block, stack[r], BLAKE3_OUT_LEN);
        pearl_output_chaining_value(&output, parent_block + BLAKE3_OUT_LEN);
        output = pearl_parent_output(parent_block, h->key_words, KEYED_HASH);
    }
    pearl_output_root_bytes(&output, out);
}

int pearl_matrix_hash_digest(PearlMatrixHash* h, const int8_t* mat, size_t raw_len,
                             const uint8_t key[32], const uint64_t* dirty_offsets,
                             size_t n_dirty, uint8_t out[32], size_t* rehashed_chunks)
{
    const uint8_t* data = (const uint8_t*)mat;
    const size_t pad_len = padded_chunk_len(raw_len);
    const size_t n = pad_len / B3_CHUNK;
    if(!h || n <= 1){
        if(rehashed_chunks) *rehashed_chunks = n;
        return pearl_keyed_matrix_digest_chunks(data, raw_len, pad_len, key, out);
    }
    const int full = !h->valid || h->data != (const void*)mat || h->raw_len != raw_len ||
                     memcmp(h->key, key, 32) != 0 || (n_dirty > 0 && !dirty_offsets);
    if(full){
        pearl_mh_release(h);
        memcpy(h->key, key, 32);
        load_key_words(key, h->key_words);
        h->data = mat;
        h->raw_len = raw_len;
        h->num_chunks = n;
        if(pearl_mh_build(h, data) != 0){
            pearl_mh_release(h);
            return -1;
        }
        h->valid = 1;
        if(rehashed_chunks) *rehashed_chunks = n;
    } else if(pearl_mh_update(h, data, dirty_offsets, n_dirty, rehashed_chunks) != 0){
        h->valid = 0;
        return -1;
    }
    pearl_mh_root(h, out);
    return 0;
}

int pearl_matrix_hash_from_cvs(PearlMatrixHash* h, const int8_t* mat, size_t raw_len,
                               const uint8_t key[32], const uint8_t* chunk_cvs, uint8_t out[32])
{
    const size_t n = padded_chunk_len(raw_len) / B3_CHUNK;
    if(!h || n <= 1 || !chunk_cvs) return -1;
    pearl_mh_release(h);
    memcpy(h->key, key, 32);
    load_key_words(key, h->key_words);
    h->data = mat;
    h->raw_len = raw_len;
    h->num_chunks = n;
    if(pearl_mh_alloc_levels(h) != 0){
        pearl_mh_release(h);
        return -1;
    }
    memcpy(h->level[0], chunk_cvs, n * BLAKE3_OUT_LEN);
    pearl_mh_build_parents(h);
    h->valid = 1;
    pearl_mh_root(h, out);
    return 0;
}

/* Levels of a tree over n chunks: 0 .. top, top the highest with n >> top >= 2 (as
 * pearl_mh_alloc_levels). */
static int pearl_mh_top_level(size_t n)
{
    int top = 0;
    while(((size_t)2 << top) <= n) top++;
    return top;
}

size_t pearl_matrix_tree_level_offset(size_t num_chunks, int level)
{
    size_t off = 0;
    for(int j = 0; j < level; j++)
        off += ((num_chunks >> j) + 3) / 4 * 4;
    return off;
}

size_t pearl_matrix_tree_nodes(size_t num_chunks)
{
    return pearl_matrix_tree_level_offset(num_chunks, pearl_mh_top_level(num_chunks) + 1);
}

int pearl_matrix_hash_from_tree(PearlMatrixHash* h, const int8_t* mat, size_t raw_len,
                                const uint8_t key[32], const uint8_t* tree, uint8_t out[32])
{
    const size_t n = padded_chunk_len(raw_len) / B3_CHUNK;
    if(n <= 1 || !tree) return -1;
    if(!h){
        /* A view of the tree for the root only: pearl_mh_root reads the levels. */
        PearlMatrixHash v;
        memset(&v, 0, sizeof(v));
        load_key_words(key, v.key_words);
        v.num_chunks = n;
        v.num_levels = pearl_mh_top_level(n) + 1;
        for(int j = 0; j < v.num_levels; j++)
            v.level[j] = (uint8_t*)tree + pearl_matrix_tree_level_offset(n, j) * BLAKE3_OUT_LEN;
        pearl_mh_root(&v, out);
        return 0;
    }
    pearl_mh_release(h);
    memcpy(h->key, key, 32);
    load_key_words(key, h->key_words);
    h->data = mat;
    h->raw_len = raw_len;
    h->num_chunks = n;
    if(pearl_mh_alloc_levels(h) != 0){
        pearl_mh_release(h);
        return -1;
    }
    for(int j = 0; j < h->num_levels; j++)
        memcpy(h->level[j], tree + pearl_matrix_tree_level_offset(n, j) * BLAKE3_OUT_LEN,
               (n >> j) * BLAKE3_OUT_LEN);
    h->valid = 1;
    pearl_mh_root(h, out);
    return 0;
}

int pearl_matrix_hash_from_tree_prefix(PearlMatrixHash* h, const int8_t* mat, size_t raw_len,
                                       const uint8_t key[32], const uint8_t* tree,
                                       size_t tree_chunks, uint8_t out[32])
{
    const size_t n = padded_chunk_len(raw_len) / B3_CHUNK;
    if(!h || !mat || !tree || n <= 1 || tree_chunks <= 1 || tree_chunks > n) return -1;
    if(tree_chunks == n) return pearl_matrix_hash_from_tree(h, mat, raw_len, key, tree, out);
    const size_t tail = n - tree_chunks;
    uint64_t* dirty = (uint64_t*)malloc(tail * sizeof(uint64_t));
    if(!dirty) return -1;
    for(size_t i = 0; i < tail; i++) dirty[i] = (uint64_t)(tree_chunks + i) * B3_CHUNK;
    pearl_mh_release(h);
    memcpy(h->key, key, 32);
    load_key_words(key, h->key_words);
    h->data = mat;
    h->raw_len = raw_len;
    h->num_chunks = n;
    int rc = pearl_mh_alloc_levels(h);
    if(rc == 0){
        /* Every complete node is either inside the prefix (copied) or an ancestor of a tail
         * chunk (hashed by the update). */
        const int top = pearl_mh_top_level(tree_chunks);
        for(int j = 0; j <= top; j++)
            memcpy(h->level[j], tree + pearl_matrix_tree_level_offset(tree_chunks, j) * BLAKE3_OUT_LEN,
                   (tree_chunks >> j) * BLAKE3_OUT_LEN);
        rc = pearl_mh_update(h, (const uint8_t*)mat, dirty, tail, NULL);
    }
    free(dirty);
    if(rc != 0){
        pearl_mh_release(h);
        return -1;
    }
    h->valid = 1;
    pearl_mh_root(h, out);
    return 0;
}

void pearl_b_noise_seed_from_bt(const uint8_t job_key[32],
                                const int8_t* Bt, int n, int k, int salted,
                                uint8_t b_noise_seed[32])
{
    size_t raw_b = (size_t)n * (size_t)k;
    size_t pad_b = padded_chunk_len(raw_b);
    uint8_t hash_b[32];
    int rc;
    if(Bt)
        rc = pearl_keyed_matrix_digest_chunks((const uint8_t*)Bt, raw_b, pad_b,
                                              job_key, hash_b);
    else
        rc = pearl_keyed_matrix_digest_chunks(NULL, 0, pad_b, job_key, hash_b);
    if(rc != 0){
        fprintf(stderr, "pearl_b_noise_seed_from_bt: digest failed\n");
        exit(1);
    }
    pearl_b_noise_seed_from_root(job_key, hash_b, n, salted, b_noise_seed);
}

void pearl_b_noise_seed_from_const_bt(const uint8_t job_key[32], int8_t fill, int n, int k,
                                      int salted, uint8_t b_noise_seed[32])
{
    size_t raw_b = (size_t)n * (size_t)k;
    uint8_t hash_b[32];
    if(pearl_keyed_matrix_digest_chunks_fill(NULL, raw_b, padded_chunk_len(raw_b), (uint8_t)fill,
                                             job_key, hash_b) != 0){
        fprintf(stderr, "pearl_b_noise_seed_from_const_bt: digest failed\n");
        exit(1);
    }
    pearl_b_noise_seed_from_root(job_key, hash_b, n, salted, b_noise_seed);
}

void pearl_b_noise_seed_from_root(const uint8_t job_key[32], const uint8_t hash_b[32], int n,
                                  int salted, uint8_t b_noise_seed[32])
{
    uint8_t bound_b[32];
    const uint8_t* root_b = hash_b;
    if(salted){
        pearl_bind_root_b(hash_b, (uint32_t)n, bound_b);
        root_b = bound_b;
    }

    uint8_t b_in[64];
    memcpy(b_in, job_key, 32);
    memcpy(b_in + 32, root_b, 32);
    blake3_digest(b_in, 64, NULL, b_noise_seed);
}

int pearl_build_noisy_a(int m, int k, int rank,
                        const uint8_t a_noise_seed[32],
                        const int8_t* A, int8_t* A_out)
{
    if(rank <= 0 || (rank & (rank - 1)) != 0 || (rank % B3_DIGEST) != 0)
        return -1;

    uint32_t* e_ar = (uint32_t*)malloc((size_t)k * 2 * sizeof(uint32_t));
    if(!e_ar) return -1;

    generate_permutation_matrix(PEARL_SEED_LABEL_A, a_noise_seed, k, rank, e_ar);

    const int prog_step = (m >= 8192) ? 4096 : 0;
    double t0 = 0.0;
    int aborted = 0;
#ifdef _OPENMP
    if(prog_step) t0 = omp_get_wtime();
#endif

#ifdef _OPENMP
    #pragma omp parallel
    {
        int8_t* el_local = (int8_t*)malloc((size_t)rank);
        int8_t* nr_local = (int8_t*)malloc((size_t)k);
        int row;
        if(el_local && nr_local){
            #pragma omp for schedule(dynamic, 32)
            for(row = 0; row < m; row++){
                if((row & 255) == 0 && cp_job_should_cancel()){
                    #pragma omp critical(pearl_abort)
                    { aborted = 1; }
                }
                if(aborted) continue;
                generate_uniform_row(row, rank, PEARL_SEED_LABEL_A, a_noise_seed, el_local);
                matvec_sparse_perm(e_ar, k, el_local, nr_local);
                const int8_t* ar = A + (size_t)row * (size_t)k;
                int8_t* dst = A_out + (size_t)row * (size_t)k;
                for(int l = 0; l < k; l++)
                    dst[l] = (int8_t)((int32_t)ar[l] + (int32_t)nr_local[l]);
            }
        }
        free(el_local);
        free(nr_local);
    }
#else
    int8_t* el_row = (int8_t*)malloc((size_t)rank);
    int8_t* nr = (int8_t*)malloc((size_t)k);
    if(!el_row || !nr){ free(e_ar); return -1; }
    for(int row = 0; row < m; row++){
        if((row & 255) == 0 && cp_job_should_cancel()){ aborted = 1; break; }
        generate_uniform_row(row, rank, PEARL_SEED_LABEL_A, a_noise_seed, el_row);
        matvec_sparse_perm(e_ar, k, el_row, nr);
        const int8_t* ar = A + (size_t)row * (size_t)k;
        int8_t* dst = A_out + (size_t)row * (size_t)k;
        for(int l = 0; l < k; l++)
            dst[l] = (int8_t)((int32_t)ar[l] + (int32_t)nr[l]);
    }
    free(el_row);
    free(nr);
#endif

    if(aborted){
        free(e_ar);
        return -1;
    }

    if(prog_step){
#ifdef _OPENMP
        printf("[gen]   noisy A done in %.1fs\n", omp_get_wtime() - t0);
#endif
    }

    free(e_ar);
    return 0;
}

int pearl_build_noisy_b(int n, int k, int rank,
                        const uint8_t b_noise_seed[32],
                        const int8_t* Bt, int8_t* B_out)
{
    if(rank <= 0 || (rank & (rank - 1)) != 0 || (rank % B3_DIGEST) != 0)
        return -1;

    uint32_t* e_bl = (uint32_t*)malloc((size_t)k * 2 * sizeof(uint32_t));
    if(!e_bl) return -1;

    generate_permutation_matrix(PEARL_SEED_LABEL_B, b_noise_seed, k, rank, e_bl);

    const int prog_step = (n >= 8192) ? 4096 : 0;
    double t0 = 0.0;
    int aborted = 0;
#ifdef _OPENMP
    if(prog_step) t0 = omp_get_wtime();
#endif

#ifdef _OPENMP
    #pragma omp parallel
    {
        int8_t* br_local = (int8_t*)malloc((size_t)rank);
        int8_t* nr_local = (int8_t*)malloc((size_t)k);
        int col;
        if(br_local && nr_local){
            #pragma omp for schedule(dynamic, 32)
            for(col = 0; col < n; col++){
                if((col & 255) == 0 && cp_job_should_cancel()){
                    #pragma omp critical(pearl_abort)
                    { aborted = 1; }
                }
                if(aborted) continue;
                generate_uniform_row(col, rank, PEARL_SEED_LABEL_B, b_noise_seed, br_local);
                matvec_sparse_perm(e_bl, k, br_local, nr_local);
                const int8_t* br = Bt ? Bt + (size_t)col * (size_t)k : NULL;
                int8_t* dst = B_out + (size_t)col * (size_t)k;
                for(int l = 0; l < k; l++){
                    int32_t sig = br ? (int32_t)br[l] : 0;
                    dst[l] = (int8_t)(sig + (int32_t)nr_local[l]);
                }
            }
        }
        free(br_local);
        free(nr_local);
    }
#else
    int8_t* br_row = (int8_t*)malloc((size_t)rank);
    int8_t* nr = (int8_t*)malloc((size_t)k);
    if(!br_row || !nr){ free(e_bl); return -1; }
    for(int col = 0; col < n; col++){
        if((col & 255) == 0 && cp_job_should_cancel()){ aborted = 1; break; }
        generate_uniform_row(col, rank, PEARL_SEED_LABEL_B, b_noise_seed, br_row);
        matvec_sparse_perm(e_bl, k, br_row, nr);
        const int8_t* br = Bt ? Bt + (size_t)col * (size_t)k : NULL;
        int8_t* dst = B_out + (size_t)col * (size_t)k;
        for(int l = 0; l < k; l++){
            int32_t sig = br ? (int32_t)br[l] : 0;
            dst[l] = (int8_t)(sig + (int32_t)nr[l]);
        }
    }
    free(br_row);
    free(nr);
#endif

    if(aborted){
        free(e_bl);
        return -1;
    }

    if(prog_step){
#ifdef _OPENMP
        printf("[gen]   noisy B done in %.1fs\n", omp_get_wtime() - t0);
#endif
    }

    free(e_bl);
    return 0;
}

int pearl_build_noisy_matrices(int m, int n, int k, int rank,
                               const uint8_t b_noise_seed[32],
                               const uint8_t a_noise_seed[32],
                               const int8_t* A, const int8_t* Bt,
                               int8_t* A_out, int8_t* B_out)
{
    if(pearl_build_noisy_a(m, k, rank, a_noise_seed, A, A_out) != 0)
        return -1;
    return pearl_build_noisy_b(n, k, rank, b_noise_seed, Bt, B_out);
}

int pearl_precompute_noise(int m, int n, int k, int rank,
                           const uint8_t b_noise_seed[32],
                           const uint8_t a_noise_seed[32],
                           int32_t* noise_a, int32_t* noise_b)
{
    (void)m; (void)n; (void)k; (void)rank;
    (void)b_noise_seed; (void)a_noise_seed; (void)noise_a; (void)noise_b;
    return -1;
}
