// Android self-test of the pearlx DSP library: packs a random B^T, then for
// each panel of random A rows packs it (set_a) and runs every column block
// (gemm_xor); checks hash-tile XORs against a CPU reference and reports rates.

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "AEEStdErr.h"
#include "remote.h"
#include "rpcmem.h"
#include "pearlx.h"
#include "cp_noise.h"

/* cp_noise.c polls this between rows; the self-test never cancels. */
int cp_job_should_cancel(void) { return 0; }

// Weak so the binary still loads on devices whose libcdsprpc lacks it.
#pragma weak remote_session_control

#define MS_K 128   // values of k per milestone

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + ts.tv_nsec / 1000;
}

static uint32_t lcg(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

// Full int8 range except -128 (Pearl noisy values are within [-127, 127]).
static void fill(int8_t *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; i++) {
        int v = (int8_t)(lcg(&seed) >> 24);
        p[i] = (int8_t)(v == -128 ? 127 : v);
    }
}

// XOR of hash tile (rows r0.., columns c0..c0+63) after each milestone.
static uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void b3_g(uint32_t *v, int a, int b, int c, int d, uint32_t x, uint32_t y) {
    v[a] += v[b] + x; v[d] = rotr32(v[d] ^ v[a], 16); v[c] += v[d]; v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] += v[b] + y; v[d] = rotr32(v[d] ^ v[a], 8);  v[c] += v[d]; v[b] = rotr32(v[b] ^ v[c], 7);
}

/* Fold 32 milestone XORs, keyed BLAKE3 compress, digest <= bound (cp_jackpot.hpp). */
static int ref_jackpot(const uint32_t *x, const uint32_t key[8], const uint32_t bound[8]) {
    static const uint32_t iv[4] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au};
    static const uint8_t perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    uint32_t m[16], v[16], t[16];
    for (int i = 0; i < 16; i++) m[i] = rotr32(x[i], 19) ^ x[i + 16];
    for (int i = 0; i < 8; i++) v[i] = key[i];
    for (int i = 0; i < 4; i++) v[8 + i] = iv[i];
    v[12] = 0; v[13] = 0; v[14] = 64; v[15] = 0x1B;
    for (int r = 0; r < 7; r++) {
        b3_g(v, 0, 4, 8, 12, m[0], m[1]);   b3_g(v, 1, 5, 9, 13, m[2], m[3]);
        b3_g(v, 2, 6, 10, 14, m[4], m[5]);  b3_g(v, 3, 7, 11, 15, m[6], m[7]);
        b3_g(v, 0, 5, 10, 15, m[8], m[9]);  b3_g(v, 1, 6, 11, 12, m[10], m[11]);
        b3_g(v, 2, 7, 8, 13, m[12], m[13]); b3_g(v, 3, 4, 9, 14, m[14], m[15]);
        for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
        memcpy(m, t, sizeof(m));
    }
    for (int w = 7; w >= 0; w--) {
        const uint32_t d = v[w] ^ v[w + 8];
        if (d < bound[w]) return 1;
        if (d > bound[w]) return 0;
    }
    return 1;
}

static void ref_tile(const int8_t *A, const int8_t *Bt, int k, int r0, int c0, uint32_t *out) {
    const int nms = k / MS_K;
    memset(out, 0, nms * sizeof(uint32_t));
    for (int i = r0; i < r0 + 4; i++)
        for (int j = c0; j < c0 + 64; j++) {
            const int8_t *a = A + (size_t)i * k, *b = Bt + (size_t)j * k;
            int32_t acc = 0;
            for (int ms = 0; ms < nms; ms++) {
                for (int kk = ms * MS_K; kk < (ms + 1) * MS_K; kk++)
                    acc += a[kk] * b[kk];
                out[ms] ^= (uint32_t)acc;
            }
        }
}

static uint64_t now_us(void);

/* -F: with -G, -H and -L, signals constant at this value (set_signal_fill): B is fill + noise,
 * and signal A is passed as an empty sequence. 0: random signal A, zero signal B. */
static int g_fill = 0;

/* Noise seed + label as the 16 words set_*_gen take. */
static void seed_label_words(const uint8_t seed[32], const uint8_t label[32], uint32_t out[16]) {
    memcpy(out, seed, 32);
    memcpy(out + 8, label, 32);
}

/* Records of the packed panel against all of B (one gemm_xor over the full width). */
static int panel_records(remote_handle64 h, int n, uint32_t *xr, size_t xr_words) {
    uint64 us = 0;
    return pearlx_gemm_xor(h, 0, n, xr, (int)xr_words, &us);
}

/* -G 1: DSP-generated noisy B and A panel (set_b_gen, set_a_gen) against the host's
 * cp_noise.c (pearl_build_noisy_b, pearl_fuse_noise_row_a_buf, then set_b / set_a), by
 * comparing every XOR record of the panel against all of B. */
static int gen_test(remote_handle64 h, int n, int k, int rows, int row0) {
    const int nms = k / MS_K, lines = (nms * 2 + 31) / 32;
    const size_t xr_words = (size_t)(n / 128) * (rows / 4) * lines * 32;
    int8_t *bt = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)n * k);
    int8_t *sig = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)rows * k);
    int8_t *noisy = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)rows * k);
    uint32_t *ref = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, xr_words * 4);
    uint32_t *got = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, xr_words * 4);
    uint32_t *pairs_a = malloc((size_t)k * 8), *pairs_b = malloc((size_t)k * 8);
    if (!bt || !sig || !noisy || !ref || !got || !pairs_a || !pairs_b) {
        printf("ERROR: allocation failed\n");
        return 1;
    }
    uint8_t a_seed[32], b_seed[32];
    uint32_t sd = 12345;
    for (int i = 0; i < 32; i++) {
        a_seed[i] = (uint8_t)(lcg(&sd) >> 24);
        b_seed[i] = (uint8_t)(lcg(&sd) >> 24);
    }
    /* Signal A in the miner's range [-64, 63]. */
    for (size_t i = 0; i < (size_t)rows * k; i++)
        sig[i] = g_fill ? (int8_t)g_fill : (int8_t)((int)(lcg(&sd) >> 25) - 64);
    /* Generator input: constant rows are not passed at all. */
    const int8_t *gsig = g_fill ? NULL : sig;
    const int gsig_len = g_fill ? 0 : rows * k;
    pearl_build_perm_pairs_a(a_seed, k, 128, pairs_a);
    pearl_build_perm_pairs_b(b_seed, k, 128, pairs_b);
    uint32_t a_sl[16], b_sl[16];
    seed_label_words(a_seed, PEARL_SEED_LABEL_A, a_sl);
    seed_label_words(b_seed, PEARL_SEED_LABEL_B, b_sl);
    printf("gen test: n=%d k=%d, panel rows %d..%d, signal fill %d\n", n, k, row0,
           row0 + rows - 1, g_fill);

    int err = 0;
    uint64 us = 0, b_ref_dsp = 0, b_gen_dsp = 0, a_ref_dsp = 0, a_gen_dsp = 0;
    /* Reference: host noise, DSP packing. */
    uint64_t t0 = now_us();
    pearl_build_noisy_b(n, k, 128, b_seed, NULL, bt);
    for (size_t i = 0; g_fill && i < (size_t)n * k; i++) bt[i] = (int8_t)(bt[i] + g_fill);
    const uint64_t b_host = now_us() - t0;
    if ((err = pearlx_set_b(h, bt, n * k, n, k, &b_ref_dsp))) goto fail;
    t0 = now_us();
    {
        int8_t el[128], nr[4096];
        for (int r = 0; r < rows; r++)
            pearl_fuse_noise_row_a_buf(row0 + r, k, 128, a_seed, pairs_a, sig + (size_t)r * k,
                                       noisy + (size_t)r * k, el, nr);
    }
    const uint64_t a_host = now_us() - t0;
    if ((err = pearlx_set_a(h, noisy, rows * k, rows, 0, &a_ref_dsp))) goto fail;
    if ((err = panel_records(h, n, ref, xr_words))) goto fail;

    /* Both generated on the DSP. */
    if ((err = pearlx_set_b_gen(h, n, k, b_sl, 16, pairs_b, 2 * k, &b_gen_dsp))) goto fail;
    if ((err = pearlx_set_a_gen(h, gsig, gsig_len, row0, rows, 0, a_sl, 16, pairs_a, 2 * k,
                                &a_gen_dsp)))
        goto fail;
    if ((err = panel_records(h, n, got, xr_words))) goto fail;
    size_t bad = 0;
    for (size_t i = 0; i < xr_words; i++)
        bad += got[i] != ref[i];
    printf("  host noise: B %.1f ms, A panel %.1f ms (CPU)\n", b_host / 1e3, a_host / 1e3);
    printf("  set_b (pack) %.1f ms vs set_b_gen %.1f ms; set_a (pack) %.2f ms vs set_a_gen %.2f ms"
           " (DSP)\n", b_ref_dsp / 1e3, b_gen_dsp / 1e3, a_ref_dsp / 1e3, a_gen_dsp / 1e3);
    printf("gen check: %s (%zu of %zu XOR words differ)\n", bad ? "FAIL" : "PASS", bad, xr_words);
    if (bad) {
        /* Which half is wrong: generated A with the reference B, and the other way round. */
        size_t bad_a = 0, bad_b = 0;
        if ((err = pearlx_set_b(h, bt, n * k, n, k, &us))) goto fail;
        if ((err = pearlx_set_a_gen(h, gsig, gsig_len, row0, rows, 0, a_sl, 16, pairs_a, 2 * k, &us)))
            goto fail;
        if ((err = panel_records(h, n, got, xr_words))) goto fail;
        for (size_t i = 0; i < xr_words; i++) bad_a += got[i] != ref[i];
        if ((err = pearlx_set_b_gen(h, n, k, b_sl, 16, pairs_b, 2 * k, &us))) goto fail;
        if ((err = pearlx_set_a(h, noisy, rows * k, rows, 0, &us))) goto fail;
        if ((err = panel_records(h, n, got, xr_words))) goto fail;
        for (size_t i = 0; i < xr_words; i++) bad_b += got[i] != ref[i];
        printf("  set_a_gen alone: %zu words differ; set_b_gen alone: %zu words differ\n",
               bad_a, bad_b);
    }
    return bad ? 1 : 0;
fail:
    printf("ERROR 0x%x in gen test\n", err);
    return 1;
}

/* -H 1: chunk_cvs on the DSP (random data, and all zeros) against the host's keyed matrix
 * hash: the root built from the DSP's chunk hashes must equal pearl_keyed_digest_int8. */
static int hash_test(remote_handle64 h, size_t bytes) {
    int8_t *data = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
    uint32_t *cvs = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes / 1024 * 32);
    PearlMatrixHash *tree = pearl_matrix_hash_create();
    if (!data || !cvs || !tree) {
        printf("ERROR: allocation failed\n");
        return 1;
    }
    uint8_t key[32];
    uint32_t sd = 777, key8[8];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(lcg(&sd) >> 24);
    memcpy(key8, key, 32);
    int bad = 0;
    for (int zero = 0; zero < 2; zero++) {
        if (zero) memset(data, g_fill, bytes);
        else fill(data, bytes, 31);
        uint64 dsp_us = 0;
        int err = pearlx_chunk_cvs(h, zero ? NULL : data, zero ? 0 : (int)bytes, (int)bytes, key8, 8,
                                   cvs, (int)(bytes / 1024 * 8), &dsp_us);
        if (err) {
            printf("ERROR 0x%x: chunk_cvs\n", err);
            return 1;
        }
        uint8_t root[32], ref[32];
        const uint64_t t0 = now_us();
        pearl_matrix_hash_from_cvs(tree, data, bytes, key, (const uint8_t *)cvs, root);
        const uint64_t tree_us = now_us() - t0;
        const uint64_t t1 = now_us();
        pearl_keyed_digest_int8(data, bytes, key, ref);
        const uint64_t host_us = now_us() - t1;
        const int ok = memcmp(root, ref, 32) == 0;
        printf("hash check (%s, %zu MiB): %s; DSP chunk hashes %.1f ms + host tree %.1f ms, "
               "host full hash %.1f ms\n", !zero ? "random" : g_fill ? "constant" : "zeros", bytes >> 20,
               ok ? "PASS" : "FAIL", dsp_us / 1e3, tree_us / 1e3, host_us / 1e3);
        bad += !ok;
    }
    return bad ? 1 : 0;
}

/* -H 2: tree_cvs, the whole tree on the DSP. Its root must equal pearl_keyed_digest_int8,
 * and the host's copy of it must stay right under incremental updates: random one-byte
 * changes, each rehashed through the copied levels and compared with a full hash. */
static int tree_test(remote_handle64 h, size_t bytes) {
    const size_t chunks = bytes / 1024, nodes_words = pearl_matrix_tree_nodes(chunks) * 8;
    int8_t *data = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
    uint32_t *nodes = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, nodes_words * 4);
    PearlMatrixHash *tree = pearl_matrix_hash_create();
    if (!data || !nodes || !tree) {
        printf("ERROR: allocation failed\n");
        return 1;
    }
    uint8_t key[32];
    uint32_t sd = 778, key8[8];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(lcg(&sd) >> 24);
    memcpy(key8, key, 32);
    int bad = 0;
    for (int zero = 0; zero < 2; zero++) {
        if (zero) memset(data, g_fill, bytes);
        else fill(data, bytes, 32);
        uint64 dsp_us = 0;
        int err = pearlx_tree_cvs(h, zero ? NULL : data, zero ? 0 : (int)bytes, (int)bytes, key8, 8,
                                  nodes, (int)nodes_words, &dsp_us);
        if (err) {
            printf("ERROR 0x%x: tree_cvs\n", err);
            return 1;
        }
        uint8_t root[32], kept[32], ref[32];
        const uint64_t t0 = now_us();
        pearl_matrix_hash_from_tree(NULL, data, bytes, key, (const uint8_t *)nodes, root);
        const uint64_t root_us = now_us() - t0;
        const uint64_t t1 = now_us();
        pearl_matrix_hash_from_tree(tree, data, bytes, key, (const uint8_t *)nodes, kept);
        const uint64_t copy_us = now_us() - t1;
        pearl_keyed_digest_int8(data, bytes, key, ref);
        int ok = memcmp(root, ref, 32) == 0 && memcmp(kept, ref, 32) == 0;
        int upd_bad = 0;
        for (int u = 0; u < 4; u++) {
            const uint64_t off = ((uint64_t)lcg(&sd) << 16 ^ lcg(&sd)) % bytes;
            data[off] ^= 0x5A;
            uint8_t inc[32];
            size_t rehashed = 0;
            pearl_matrix_hash_digest(tree, data, bytes, key, &off, 1, inc, &rehashed);
            pearl_keyed_digest_int8(data, bytes, key, ref);
            upd_bad += memcmp(inc, ref, 32) != 0 || rehashed != 1;
        }
        ok = ok && !upd_bad;
        printf("tree check (%s, %zu MiB): %s; DSP chunks + tree %.1f ms, host root %.2f ms, "
               "host copy of the tree %.1f ms, 4 incremental updates %s\n",
               !zero ? "random" : g_fill ? "constant" : "zeros", bytes >> 20,
               ok ? "PASS" : "FAIL", dsp_us / 1e3,
               root_us / 1e3, copy_us / 1e3, upd_bad ? "WRONG" : "right");
        bad += !ok;
        if (zero) {
            /* The miner's constant-64 signal A: the hashes of the constant 256-chunk blocks come
             * from the DSP tree (level 8), the random row's from the host, and the root is
             * merged from those. The host-hashed blocks must be the same. */
            const size_t extra = 4096;
            const int blocks = (int)(chunks / 256);
            int8_t *more = malloc(bytes + extra);
            uint8_t *roots = malloc(((size_t)blocks + 1) * 32);
            if (!more || !roots || chunks % 256) return 1;
            memset(more, g_fill, bytes);
            memcpy(roots, (const uint8_t *)nodes + pearl_matrix_tree_level_offset(chunks, 8) * 32,
                   (size_t)blocks * 32);
            int pre_bad = 0;
            for (int b = 0; b < blocks; b++) {
                uint8_t got[32];
                pearl_keyed_subtree_cv(key, (uint64_t)b * 256, more + (size_t)b * 256 * 1024, 256, got);
                pre_bad += memcmp(got, roots + (size_t)b * 32, 32) != 0;
            }
            for (int u = 0; u < 3; u++) {
                uint8_t got[32];
                fill(more + bytes, extra, 33 + u);
                pearl_keyed_subtree_cv(key, chunks, more + bytes, 4, roots + (size_t)blocks * 32);
                pearl_root_from_chunk_cvs(roots, blocks + 1, key, got);
                pearl_keyed_digest_int8(more, bytes + extra, key, ref);
                pre_bad += memcmp(got, ref, 32) != 0;
            }
            printf("block hashes + 1 random row check: %s (%d blocks and 3 roots, %d wrong)\n",
                   pre_bad ? "FAIL" : "PASS", blocks, pre_bad);
            bad += pre_bad != 0;
            free(roots);
            free(more);
        }
    }
    pearl_matrix_hash_free(tree);
    rpcmem_free(nodes);
    rpcmem_free(data);
    return bad ? 1 : 0;
}

/* scan_run's control block words (pearlx.idl). */
enum { CTL_LAUNCHED = 0, CTL_EPOCH_ACK = 1, CTL_STATE = 2, CTL_HITS = 3, CTL_HIT_ROW = 4,
       CTL_HIT_COL = 5, CTL_HIT_XOR = 8, CTL_CHECKED = 64, CTL_STOP = 65, CTL_EPOCH = 66,
       CTL_TEST_IDLE_US = 67, CTL_WORDS = 128 };
enum { STATE_DONE = 2, STATE_STOPPED = 3, STATE_HIT = 5 };

typedef struct {
    remote_handle64 h;
    const int8_t *sig;
    int k, rows, panel_rows, cols, nbuf;
    const uint32_t *seed_label, *pairs, *key_bound;
    uint32_t *ctl, *xr;
    size_t xr_words;
    uint64 dsp_us, wait_us;
    int launched, err;
    volatile int done;
    uint64_t t_start, t_return;
} run_call;

static void *run_thread(void *arg) {
    run_call *c = arg;
    c->t_start = now_us();
    c->err = pearlx_scan_run(c->h, g_fill ? NULL : c->sig, g_fill ? 0 : c->rows * c->k, 0, c->rows, c->panel_rows, c->cols,
                             0, c->nbuf, 0, c->seed_label, 16, c->pairs, 2 * c->k, c->key_bound,
                             c->key_bound ? 16 : 0, c->ctl,
                             CTL_WORDS, c->xr, (int)c->xr_words, &c->dsp_us, &c->wait_us,
                             &c->launched);
    c->t_return = now_us();
    __atomic_store_n(&c->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static uint64_t fnv64(const uint32_t *w, size_t n) {
    uint64_t x = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++)
        x = (x ^ w[i]) * 1099511628211ull;
    return x;
}

/* A host jackpot hit in the reference records: its tile and milestone XORs. */
typedef struct {
    int row, col;
    uint32_t x[32];
} ref_hit;
#define MAX_REF_HITS 64

/* -L 4: scan_run in jackpot mode against the host jackpot over the reference records:
 * the DSP must stop at the first launch with any hit, and report one of that launch's
 * hits with its milestone XORs; with no hits it must run every launch. */
static int jackpot_run(remote_handle64 h, const int8_t *sig, int k, int m, int rows,
                       int cols, int S, const uint32_t *a_sl, const uint32_t *pairs_a,
                       const uint32_t key_bound[16], uint32_t *ctl, const ref_hit *hits,
                       const int *nhits, uint64_t dsp_old) {
    for (int w = 0; w < CTL_WORDS; w++)
        __atomic_store_n(&ctl[w], 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ctl[CTL_EPOCH], 11u, __ATOMIC_RELEASE);
    run_call rc = { h, sig, k, m, rows, cols, 1, a_sl, pairs_a, key_bound, ctl, NULL, 0,
                    0, 0, 0, 0, 0 };
    run_thread(&rc);
    if (rc.err) {
        printf("ERROR 0x%x in jackpot-mode scan_run\n", rc.err);
        return 1;
    }
    int first = -1, total = 0;
    for (int s = 0; s < S; s++) {
        total += nhits[s];
        if (first < 0 && nhits[s]) first = s;
    }
    const uint32_t state = __atomic_load_n(&ctl[CTL_STATE], __ATOMIC_ACQUIRE);
    const int done = (int)__atomic_load_n(&ctl[CTL_LAUNCHED], __ATOMIC_ACQUIRE);
    int ok;
    if (first < 0) {
        ok = state == STATE_DONE && done == S && rc.launched == S;
        printf("jackpot check: %s (no hits in %d launches on the host; DSP state %u, %d "
               "launches)\n", ok ? "PASS" : "FAIL", S, state, done);
    } else {
        const int row = (int)ctl[CTL_HIT_ROW], col = (int)ctl[CTL_HIT_COL];
        int match = 0;
        for (int i = 0; i < nhits[first] && i < MAX_REF_HITS; i++) {
            const ref_hit *rh = &hits[(size_t)first * MAX_REF_HITS + i];
            if (rh->row == row && rh->col == col &&
                !memcmp(rh->x, (const uint32_t *)ctl + CTL_HIT_XOR, sizeof(rh->x)))
                match = 1;
        }
        ok = state == STATE_HIT && done == first + 1 && match;
        printf("jackpot check: %s (host: first hit in launch %d, %d hits there, %d in all; "
               "DSP: stopped after %d launches, hit at row %d col %d, %s the host's, %u "
               "hits seen)\n", ok ? "PASS" : "FAIL", first, nhits[first], total, done, row,
               col, match ? "one of" : "NOT one of", ctl[CTL_HITS]);
    }
    printf("  DSP time per launch: jackpot mode %.2f ms (%d launches), records mode %.2f ms\n",
           rc.dsp_us / 1e3 / (rc.launched ? rc.launched : 1), rc.launched,
           dsp_old / 1e3 / S);
    return ok ? 0 : 1;
}

/* -L 1: scan_run, followed from this thread as the miner does, against the same launches
 * made one call at a time (set_a_gen per panel, gemm_xor per launch): every launch's
 * records, copied out while the DSP is already running the next ones, must match. Then the
 * stop word, set mid-run, must end the call early. -L 2: the host takes longer per launch
 * than the DSP, so the DSP has to wait for free record slots. -L 3: the DSP idles 100 ms
 * after each launch, so records it left in its cache would be read stale: this is the case
 * that catches missing cache cleaning (in -L 1 the next launch evicts them first). -L 4:
 * jackpot mode (see jackpot_run; -b sets the hit rate). */
static int run_test(remote_handle64 h, int n, int k, int rows, int cols, int panels,
                    int mode, const uint32_t key_bound[16]) {
    const int slow_host = mode == 2;
    const int lines = (k / MS_K * 2 + 31) / 32, nbuf = 2;
    const int per_panel = n / cols, S = panels * per_panel, m = panels * rows;
    const size_t slot_words = (size_t)(cols / 128) * (rows / 4) * lines * 32;
    int8_t *sig = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)m * k);
    uint32_t *xr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED,
                                nbuf * slot_words * 4);
    uint32_t *ctl = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, CTL_WORDS * 4);
    uint32_t *copy = malloc(slot_words * 4), *pairs_a = malloc((size_t)k * 8);
    uint32_t *pairs_b = malloc((size_t)k * 8);
    uint64_t *ref = malloc(S * sizeof(uint64_t));
    ref_hit *hits = malloc((size_t)S * MAX_REF_HITS * sizeof(ref_hit));
    int *nhits = calloc(S, sizeof(int));
    if (!sig || !xr || !ctl || !copy || !pairs_a || !pairs_b || !ref || !hits || !nhits) {
        printf("ERROR: allocation failed\n");
        return 1;
    }
    uint8_t a_seed[32], b_seed[32];
    uint32_t sd = 4242;
    for (int i = 0; i < 32; i++) {
        a_seed[i] = (uint8_t)(lcg(&sd) >> 24);
        b_seed[i] = (uint8_t)(lcg(&sd) >> 24);
    }
    for (size_t i = 0; i < (size_t)m * k; i++)
        sig[i] = g_fill ? (int8_t)g_fill : (int8_t)((int)(lcg(&sd) >> 25) - 64);
    pearl_build_perm_pairs_a(a_seed, k, 128, pairs_a);
    pearl_build_perm_pairs_b(b_seed, k, 128, pairs_b);
    uint32_t a_sl[16], b_sl[16];
    seed_label_words(a_seed, PEARL_SEED_LABEL_A, a_sl);
    seed_label_words(b_seed, PEARL_SEED_LABEL_B, b_sl);
    printf("scan_run test: %d launches of %d x %d (%d panels), %d record slots%s\n", S, rows,
           cols, panels, nbuf,
           slow_host ? ", slow host" : mode == 3 ? ", DSP idle after launches" : "");

    int err = 0;
    uint64 us = 0;
    if ((err = pearlx_set_b_gen(h, n, k, b_sl, 16, pairs_b, 2 * k, &us))) goto fail;
    /* Reference: one call per panel and per launch. Its cost outside the DSP is each call's
     * time minus the DSP's time in it (the hashing between calls is not counted). */
    uint64_t t0, call_old = 0, dsp_old = 0;
    for (int p = 0, s = 0; p < panels; p++) {
        t0 = now_us();
        if ((err = pearlx_set_a_gen(h, sig + (size_t)p * rows * k, rows * k, p * rows, rows, 0,
                                    a_sl, 16, pairs_a, 2 * k, &us)))
            goto fail;
        call_old += now_us() - t0;
        dsp_old += us;
        for (int c = 0; c < per_panel; c++, s++) {
            t0 = now_us();
            if ((err = pearlx_gemm_xor(h, c * cols, cols, xr, (int)slot_words, &us))) goto fail;
            call_old += now_us() - t0;
            dsp_old += us;
            memcpy(copy, xr, slot_words * 4);
            ref[s] = fnv64(copy, slot_words);
            if (mode == 4) {
                /* The host jackpot over this launch: every hash tile that hits. */
                const int recs = (cols / 128) * (rows / 4);
                for (int rec = 0; rec < recs; rec++)
                    for (int hh = 0; hh < 2; hh++) {
                        uint32_t x[32];
                        for (int ms = 0; ms < 32; ms++)
                            x[ms] = copy[(size_t)rec * lines * 32 + ms * 2 + hh];
                        if (!ref_jackpot(x, key_bound, key_bound + 8)) continue;
                        if (nhits[s] < MAX_REF_HITS) {
                            ref_hit *rh = &hits[(size_t)s * MAX_REF_HITS + nhits[s]];
                            rh->row = p * rows + rec % (rows / 4) * 4;
                            rh->col = c * cols + rec / (rows / 4) * 128 + hh * 64;
                            memcpy(rh->x, x, sizeof(x));
                        }
                        nhits[s]++;
                    }
            }
        }
    }
    if (mode == 4)
        return jackpot_run(h, sig, k, m, rows, cols, S, a_sl, pairs_a, key_bound, ctl, hits,
                           nhits, dsp_old);

    /* scan_run, followed from here. */
    for (int pass = 0; pass < 2; pass++) {
        const int stop_after = pass ? (S > 3 ? 3 : 1) : S;   /* pass 1: stop mid-run */
        /* Word stores: memset may use cache-zeroing instructions, unsafe on uncached memory. */
        for (int w = 0; w < CTL_WORDS; w++)
            __atomic_store_n(&ctl[w], 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl[CTL_TEST_IDLE_US], mode == 3 ? 100000u : 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl[CTL_EPOCH], (uint32_t)(pass + 7), __ATOMIC_RELEASE);
        run_call rc = { h, sig, k, m, rows, cols, nbuf, a_sl, pairs_a, NULL, ctl, xr,
                        nbuf * slot_words, 0, 0, 0, 0, 0 };
        pthread_t th;
        t0 = now_us();
        if (pthread_create(&th, NULL, run_thread, &rc)) {
            printf("ERROR: pthread_create\n");
            return 1;
        }
        int bad = 0, seen = 0;
        uint64_t stop_t = 0;
        for (int s = 0; s < stop_after; s++) {
            for (;;) {
                const uint32_t ack = __atomic_load_n(&ctl[CTL_EPOCH_ACK], __ATOMIC_ACQUIRE);
                const uint32_t done = __atomic_load_n(&ctl[CTL_LAUNCHED], __ATOMIC_ACQUIRE);
                if (ack == (uint32_t)(pass + 7) && (int)done > s)
                    break;
                if (__atomic_load_n(&rc.done, __ATOMIC_ACQUIRE))
                    break;
                usleep(200);
            }
            if ((int)__atomic_load_n(&ctl[CTL_LAUNCHED], __ATOMIC_ACQUIRE) <= s)
                break;
            memcpy(copy, xr + (size_t)(s % nbuf) * slot_words, slot_words * 4);
            bad += fnv64(copy, slot_words) != ref[s];
            seen++;
            if (slow_host)
                usleep(400000);
            __atomic_store_n(&ctl[CTL_CHECKED], (uint32_t)(s + 1), __ATOMIC_RELEASE);
        }
        if (pass) {
            stop_t = now_us();
            __atomic_store_n(&ctl[CTL_STOP], 1u, __ATOMIC_RELEASE);
        }
        pthread_join(th, NULL);
        if (rc.err) {
            err = rc.err;
            goto fail;
        }
        if (!pass) {
            /* scan_run's cost outside the DSP: the call's time minus the DSP's work and its
             * waits for this thread. */
            const uint64_t call_new = rc.t_return - rc.t_start;
            printf("  one call per launch: %.1f ms in calls, %.1f ms DSP: %.2f ms per launch "
                   "outside the DSP\n", call_old / 1e3, dsp_old / 1e3,
                   ((double)call_old - dsp_old) / 1e3 / S);
            printf("  scan_run:            %.1f ms in the call, %.1f ms DSP, %.1f ms waiting "
                   "for this thread: %.2f ms per launch outside the DSP\n", call_new / 1e3,
                   rc.dsp_us / 1e3, rc.wait_us / 1e3,
                   ((double)call_new - rc.dsp_us - rc.wait_us) / 1e3 / S);
            printf("run check: %s (%d of %d launches' records differ, read during the run)\n",
                   bad || seen != S ? "FAIL" : "PASS", bad, S);
            if (bad || seen != S || rc.launched != S) err = -1;
        } else {
            const uint32_t state = __atomic_load_n(&ctl[CTL_STATE], __ATOMIC_ACQUIRE);
            const int ok = !bad && rc.launched < S && state == 3;
            printf("stop check: %s (stop after %d launches: the DSP finished %d, state %u, "
                   "returned %.1f ms after the stop)\n", ok ? "PASS" : "FAIL", stop_after,
                   rc.launched, state, (now_us() - stop_t) / 1e3);
            if (!ok) err = -1;
        }
        if (err) break;
    }
    return err ? 1 : 0;
fail:
    printf("ERROR 0x%x in scan_run test\n", err);
    return 1;
}

int main(int argc, char *argv[]) {
    int n = 4096, k = 4096, rows = 1024, cols = 4096, panels = 4, threads = 0, check = 1;
    int samples = 4096, jackpot = 1, hit_bits = 14, xr_uncached = 0, gen = 0, hash = 0;
    int run = 0;
    for (int a = 1; a + 1 < argc; a += 2) {
        int v = atoi(argv[a + 1]);
        if (!strcmp(argv[a], "-n")) n = v;
        else if (!strcmp(argv[a], "-k")) k = v;
        else if (!strcmp(argv[a], "-r")) rows = v;
        else if (!strcmp(argv[a], "-w")) cols = v;
        else if (!strcmp(argv[a], "-g")) panels = v;
        else if (!strcmp(argv[a], "-t")) threads = v;
        else if (!strcmp(argv[a], "-c")) check = v;
        else if (!strcmp(argv[a], "-s")) samples = v;
        else if (!strcmp(argv[a], "-j")) jackpot = v;
        else if (!strcmp(argv[a], "-b")) hit_bits = v;
        else if (!strcmp(argv[a], "-u")) xr_uncached = v;
        else if (!strcmp(argv[a], "-G")) gen = v;
        else if (!strcmp(argv[a], "-H")) hash = v;
        else if (!strcmp(argv[a], "-L")) run = v;
        else if (!strcmp(argv[a], "-F")) g_fill = v;
        else { printf("unknown option %s\n", argv[a]); return 1; }
    }
    printf("Usage: pearlx_test [-n N] [-k K] [-r rows/panel] [-w cols/call] [-g panels]"
           " [-t threads] [-c 0|1] [-s samples/call] [-j 0|1] [-b hit_bits] [-u 0|1]"
           " [-G 0|1] [-H 0|1|2] [-L 0|1|2|3|4] [-F fill]\n");
    /* scan cross-check: a fixed key and a bound hitting 1 in 2^hit_bits hash tiles. */
    uint32_t key_bound[16];
    for (int i = 0; i < 8; i++) key_bound[i] = 0x9E3779B9u * (uint32_t)(i + 1);
    for (int i = 0; i < 7; i++) key_bound[8 + i] = 0xFFFFFFFFu;
    key_bound[15] = 0xFFFFFFFFu >> (hit_bits & 31);
    uint32_t scan_hit[3 + 32];
    uint64_t best_scan = UINT64_MAX, best_scan_dsp = UINT64_MAX;
    size_t scan_calls = 0, scan_bad = 0, scan_hits = 0;
    if (cols > n) cols = n;
    if (n <= 0 || n % 128 || k <= 0 || k % 128 || rows <= 0 || rows % 4 || cols <= 0 ||
        cols % 128 || n % cols || panels <= 0) {
        printf("n, k, cols must be multiples of 128 (cols dividing n); rows a multiple of 4\n");
        return 1;
    }
    const int nms = k / MS_K, lines = (nms * 2 + 31) / 32, Ntc = cols / 128, Mt = rows / 4;
    const int calls = n / cols;
    const size_t xr_words = (size_t)Ntc * Mt * lines * 32;

    int err = 0;
    remote_handle64 h = -1;
    struct remote_rpc_control_unsigned_module ud = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    if (!remote_session_control ||
        (err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ud, sizeof(ud)))) {
        printf("ERROR 0x%x: could not enable unsigned PD\n", err);
        return 1;
    }
    int8_t *Bt = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)n * k);
    int8_t *A = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (size_t)rows * k);
    /* -u 1: XOR records in an uncached buffer (no per-call CPU cache maintenance). */
    uint32_t *xr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,
                                xr_uncached ? RPCMEM_FLAG_UNCACHED : RPCMEM_DEFAULT_FLAGS,
                                xr_words * 4);
    if (!Bt || !A || !xr) {
        printf("ERROR: rpcmem_alloc failed\n");
        return 1;
    }
    if ((err = pearlx_open(pearlx_URI CDSP_DOMAIN, &h))) {
        printf("ERROR 0x%x: pearlx_open\n", err);
        return 1;
    }
    int hvx = 0, vote = 0, mhz = 0, vtcm = 0;
    pearlx_info(h, &hvx, &vote, &mhz, &vtcm);
    printf("pearlx: n=%d k=%d, %d panels of %d rows, %d columns per call; DSP %d HVX, %d MHz, "
           "VTCM %d KB, vote %s\n", n, k, panels, rows, cols, hvx, mhz, vtcm, vote ? "FAILED" : "ok");

    if (g_fill && (err = pearlx_set_signal_fill(h, g_fill))) {
        printf("ERROR 0x%x: set_signal_fill\n", err);
        goto bail;
    }
    if (run) {
        err = run_test(h, n, k, rows, cols, panels, run, key_bound);
        pearlx_close(h);
        printf("%s\n", err ? "FAILED" : "Success");
        return err ? 1 : 0;
    }
    if (hash) {
        err = hash == 2 ? tree_test(h, (size_t)n * k) : hash_test(h, (size_t)n * k);
        pearlx_close(h);
        printf("%s\n", err ? "FAILED" : "Success");
        return err ? 1 : 0;
    }
    if (gen) {
        err = gen_test(h, n, k, rows, 3 * rows);
        pearlx_close(h);
        printf("%s\n", err ? "FAILED" : "Success");
        return err ? 1 : 0;
    }

    fill(Bt, (size_t)n * k, 2);
    uint64 dsp_us = 0;
    uint64_t t0 = now_us();
    if ((err = pearlx_set_b(h, Bt, n * k, n, k, &dsp_us))) {
        printf("ERROR 0x%x: set_b\n", err);
        goto bail;
    }
    printf("set_b: %.1f ms call, %.1f ms on the DSP\n", (now_us() - t0) / 1e3, dsp_us / 1e3);

    uint64_t best_call = UINT64_MAX, best_dsp = UINT64_MAX, best_panel = UINT64_MAX;
    uint64_t best_seta = UINT64_MAX;
    size_t checked = 0, bad = 0;
    uint32_t sseed = 7;
    uint32_t ref[64];
    for (int g = 0; g < panels; g++) {
        fill(A, (size_t)rows * k, 100 + g);
        const uint64_t tp = now_us();
        if ((err = pearlx_set_a(h, A, rows * k, rows, threads, &dsp_us))) {
            printf("ERROR 0x%x: set_a\n", err);
            goto bail;
        }
        if (now_us() - tp < best_seta) best_seta = now_us() - tp;
        uint64_t check_us = 0;
        for (int c = 0; c < calls; c++) {
            memset(xr, 0x55, xr_words * 4);
            t0 = now_us();
            if ((err = pearlx_gemm_xor(h, c * cols, cols, xr, (int)xr_words, &dsp_us))) {
                printf("ERROR 0x%x: gemm_xor\n", err);
                goto bail;
            }
            uint64_t call = now_us() - t0;
            if (call < best_call) best_call = call;
            if (dsp_us < best_dsp) best_dsp = dsp_us;
            if (!check)
                continue;
            // Every hash tile when small, else a random sample.
            const uint64_t tc = now_us();
            const size_t tiles = (size_t)Mt * Ntc * 2;
            const size_t todo = tiles <= (size_t)samples ? tiles : (size_t)samples;
            for (size_t s = 0; s < todo; s++) {
                size_t id = todo == tiles ? s : lcg(&sseed) % tiles;
                int t = (int)(id / (Ntc * 2)), nt = (int)(id / 2 % Ntc), half = (int)(id % 2);
                const int col = c * cols + 128 * nt + 64 * half;
                ref_tile(A, Bt, k, 4 * t, col, ref);
                const uint32_t *rec = xr + ((size_t)nt * Mt + t) * lines * 32;
                for (int ms = 0; ms < nms; ms++)
                    if (rec[ms * 2 + half] != ref[ms]) {
                        if (bad < 5)
                            printf("  MISMATCH panel %d tile rows %d cols %d ms %d: dsp %08x ref %08x\n",
                                   g, 4 * t, col, ms, rec[ms * 2 + half], ref[ms]);
                        bad++;
                    }
                checked++;
            }
            check_us += now_us() - tc;
            if (jackpot && k == 4096) {
                /* Host jackpot over this call's XORs: every hit, and the first in
                 * (column tile, row tile, half) order. */
                const uint64_t tc = now_us();
                size_t host_hits = 0;
                int first_row = -1, first_col = -1;
                const uint32_t *first_words = NULL;
                uint32_t x[32];
                for (int nt = 0; nt < Ntc; nt++)
                    for (int t = 0; t < Mt; t++)
                        for (int half = 0; half < 2; half++) {
                            const uint32_t *rec = xr + ((size_t)nt * Mt + t) * lines * 32;
                            for (int ms = 0; ms < 32; ms++) x[ms] = rec[ms * 2 + half];
                            if (!ref_jackpot(x, key_bound, key_bound + 8)) continue;
                            if (host_hits++ == 0) {
                                first_row = 4 * t;
                                first_col = c * cols + 128 * nt + 64 * half;
                                first_words = rec;
                            }
                        }
                check_us += now_us() - tc;
                const uint64_t ts = now_us();
                uint64 sdsp = 0;
                if ((err = pearlx_scan(h, c * cols, cols, key_bound, 16, 0, scan_hit, 3 + 32, &sdsp))) {
                    printf("ERROR 0x%x: scan\n", err);
                    goto bail;
                }
                const uint64_t scall = now_us() - ts;
                check_us += scall;
                if (scall < best_scan) best_scan = scall;
                if (sdsp < best_scan_dsp) best_scan_dsp = sdsp;
                scan_calls++;
                scan_hits += host_hits;
                int ok = scan_hit[0] == host_hits;
                if (ok && host_hits) {
                    ok = (int)scan_hit[1] == first_row && (int)scan_hit[2] == first_col;
                    for (int ms = 0; ok && ms < 32; ms++)
                        ok = scan_hit[3 + ms] == first_words[ms * 2 + (first_col / 64) % 2];
                }
                if (!ok) {
                    if (scan_bad < 5)
                        printf("  SCAN MISMATCH panel %d call %d: dsp %u hits (first %u,%u), host %zu"
                               " (first %d,%d)\n", g, c, scan_hit[0], scan_hit[1], scan_hit[2],
                               host_hits, first_row, first_col);
                    scan_bad++;
                }
            }
        }
        const uint64_t panel = now_us() - tp - check_us;
        if (panel < best_panel) best_panel = panel;
    }
    const double call_ops = 2.0 * rows * cols * k, panel_ops = 2.0 * rows * n * k;
    printf("set_a: best %.2f ms\n", best_seta / 1e3);
    if (scan_calls) {
        printf("scan (DSP jackpot): best %.2f ms call (%.1f GOPS), %.2f ms DSP (%.1f GOPS)\n",
               best_scan / 1e3, 2.0 * rows * cols * k / (best_scan * 1e3), best_scan_dsp / 1e3,
               2.0 * rows * cols * k / (best_scan_dsp * 1e3));
        printf("scan check: %s (%zu calls, %zu hits on the host, %zu calls differ)\n",
               scan_bad ? "FAIL" : "PASS", scan_calls, scan_hits, scan_bad);
        if (scan_bad) err = AEE_EFAILED;
    }
    printf("gemm_xor: best %.2f ms call (%.1f GOPS), %.2f ms DSP (%.1f GOPS)\n", best_call / 1e3,
           call_ops / (best_call * 1e3), best_dsp / 1e3, call_ops / (best_dsp * 1e3));
    printf("row panel (set_a + %d calls): best %.2f ms (%.1f GOPS)\n", calls, best_panel / 1e3,
           panel_ops / (best_panel * 1e3));
    if (check)
        printf("check: %s (%zu hash tiles x %d milestones checked, %zu words differ)\n",
               bad ? "FAIL" : "PASS", checked, nms, bad);
    if (bad)
        err = AEE_EFAILED;

bail:
    pearlx_close(h);
    rpcmem_free(A);
    rpcmem_free(Bt);
    rpcmem_free(xr);
    printf("%s\n", err ? "FAILED" : "Success");
    return err ? 1 : 0;
}
