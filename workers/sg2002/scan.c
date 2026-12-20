#define _POSIX_C_SOURCE 200809L
#include "scan.h"
#include <blake3_impl.h>
#include <cvikernel/cvikernel.h>
#include <cviruntime_context.h>
#include <pthread.h>
#include <semaphore.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#ifdef SG_PROFILE
#include <stdio.h>
#include <time.h>
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
#define TIMED(bucket, expr)                                                                        \
    do {                                                                                           \
        double t_ = now_ms();                                                                      \
        expr;                                                                                      \
        bucket += now_ms() - t_;                                                                   \
    } while (0)
#else
#define TIMED(bucket, expr)                                                                        \
    do {                                                                                           \
        expr;                                                                                      \
    } while (0)
#endif

#ifndef SG_ROWS
#define SG_ROWS 256
#endif
enum {
    T = 16,
    LANES = 8,
    ROWS = SG_ROWS,
    COLS = 128,
    RANK = 128,
    STEPS = 32,
    K = RANK * STEPS,
    A_SIZE = ROWS * RANK,
    B_SIZE = COLS * RANK,
    A_LANE = A_SIZE / LANES,
    B_LANE = B_SIZE / LANES,
    BANK = A_LANE + B_LANE,
    GAP = A_LANE > B_LANE ? A_LANE - B_LANE : 0,
    TILE_ROWS = ROWS / T,
    B_SLOTS = 32,
    A_SLOTS = 8,
    GROUP = 4,
    DEPTH = 4
};
typedef uint8_t words_t[STEPS][4][LANES][TILE_ROWS];
_Static_assert(ROWS >= T && ROWS % T == 0, "A block must contain complete tile rows");
typedef struct {
    uint8_t seed[32], pos[K], neg[K];
    sg_profile profile; /* SG_ANY until first use. Packed panels depend on both seed and profile. */
} noise_table;
typedef struct {
    uint32_t start, count, sparse_row;
    uint64_t signal;
    int valid;
} panel_cache;
typedef struct {
    CVI_RT_MEM mem;
    int8_t *mapped;
    panel_cache cache;
    unsigned readers;
} packed_panel;
typedef struct {
    uint32_t first, rows, width, prefix;
    int blocks;
    packed_panel *a, *b[GROUP];
} scan_group;
typedef struct {
    scan_group group;
    CVI_RT_MEM output;
    const words_t *words;
    sem_t done;
    int result;
#ifdef SG_PROFILE
    double device_ms;
#endif
} batch_slot;
struct sg_engine {
    CVI_RT_HANDLE rt;
    cvk_context_t *ctx;
    CVI_RT_MEM single, grouped;
    packed_panel a[A_SLOTS], b[B_SLOTS];
    unsigned a_slots, b_slots;
    noise_table noise[2];
    batch_slot ring[DEPTH];
    unsigned head, pending;
    pthread_t thread;
    sem_t ready;
    int thread_started, stop;
};

static cvk_tl_t tensor(cvk_context_t *ctx, uint32_t addr, int n, int c, int h, int w) {
    cvk_tl_t t;
    ctx->ops->lmem_init_tensor(ctx, &t, (cvk_tl_shape_t){n, c, h, w}, CVK_FMT_I8, 1);
    t.start_address = addr;
    return t;
}
static cvk_tg_t device_tensor(cvk_context_t *ctx, uint64_t addr, cvk_tl_t t) {
    cvk_tg_t g = {
        .start_address = addr, .fmt = t.fmt, .shape = {t.shape.n, t.shape.c, t.shape.h, t.shape.w}};
    g.stride = ctx->ops->tg_default_stride(ctx, g.shape, g.fmt);
    return g;
}
static void load_panel(sg_engine *e, int s, int bank, int block) {
    for (int side = 0; side < 2; side++) {
        int bytes = side ? B_LANE : A_LANE;
        cvk_tl_t t = tensor(e->ctx, bank * (BANK + GAP) + side * A_LANE, 1, LANES, bytes / T, T);
        cvk_tg_t g = device_tensor(e->ctx, s * bytes * LANES, t);
        g.base_reg_index = side ? 3 + block : 2;
        cvk_tdma_g2l_tensor_copy_param_t op = {.src = &g, .dst = &t};
        e->ctx->ops->tdma_g2l_tensor_copy(e->ctx, &op);
    }
}
static cvk_tl_t view(uint32_t addr, int h, int w, int pitch, int plane) {
    return (cvk_tl_t){.start_address = addr,
                      .fmt = CVK_FMT_U8,
                      .shape = {4, LANES, h, w},
                      .stride = {.n = plane, .c = plane, .h = pitch, .w = 1}};
}
static int append_block(sg_engine *e, int block) {
    cvk_context_t *ctx = e->ctx;
    const uint32_t result = 2 * BANK + GAP, words = result + 4 * A_LANE;
    if (ctx->info.npu_num != LANES || ctx->info.eu_num != T ||
        words + STEPS * 4 * TILE_ROWS > ctx->info.lmem_size)
        return -1;
    load_panel(e, 0, 0, block);
    for (int s = 0; s < STEPS; s++) {
        int bank = s % 2;
        uint32_t left = bank * (BANK + GAP);
        ctx->ops->parallel_enable(ctx);
        if (s + 1 < STEPS)
            load_panel(e, s + 1, 1 - bank, block);
        cvk_tl_t a = tensor(ctx, left, 1, RANK, 1, ROWS);
        cvk_tl_t b = tensor(ctx, left + A_LANE, RANK, COLS, 1, 1);
        cvk_tl_t c = tensor(ctx, result, 1, COLS, 1, ROWS);
        cvk_tiu_convolution_param_t mul = {.ifmap = &a,
                                           .weight = &b,
                                           .ofmap = &c,
                                           .ps32_mode = s ? 3 : 2,
                                           .stride_h = 1,
                                           .stride_w = 1,
                                           .dilation_h = 1,
                                           .dilation_w = 1};
        ctx->ops->tiu_convolution(ctx, &mul);
        /* The current input bank is free after convolution. Together with the gap
         * between banks it holds the first XOR result. Each following XOR halves
         * that result in place; the opposite bank can receive the next operands.
         * The spatial row permutation keeps every half contiguous within a plane. */
        uint32_t src = result;
        int plane = A_LANE;
        for (int j = 0; j < 8; j++) {
            int width = (128 >> j) * TILE_ROWS;
            uint32_t dest = j == 7 ? words + s * 4 * TILE_ROWS : bank * BANK;
            cvk_tl_t lo = view(src, 1, width, width, plane), hi = lo;
            cvk_tl_t out = view(dest, 1, width, width, j == 7 ? width : 8 * ROWS);
            hi.start_address += width;
            cvk_tiu_xor_int8_param_t op = {.a = &lo, .b = &hi, .res = &out};
            ctx->ops->tiu_xor_int8(ctx, &op);
            src = dest;
            plane = 8 * ROWS;
        }
        ctx->ops->parallel_disable(ctx);
    }
    cvk_tl_t local = view(words, TILE_ROWS, 1, 1, TILE_ROWS);
    local.shape.n = STEPS * 4;
    /* Base register 7 selects this batch's output slot when the command buffer runs. */
    cvk_tg_t g = device_tensor(ctx, block * sizeof(words_t), local);
    g.base_reg_index = 7;
    cvk_tdma_l2g_tensor_copy_param_t store = {.src = &local, .dst = &g};
    ctx->ops->tdma_l2g_tensor_copy(ctx, &store);
    return 0;
}
static int compile_scan(sg_engine *e, int blocks, CVI_RT_MEM *result) {
    cvk_context_t *ctx = e->ctx;
    ctx->ops->reset(ctx);
    for (int i = 0; i < blocks; i++)
        if (append_block(e, i))
            return -1;
    uint32_t len = 0;
    uint8_t *cmd = ctx->ops->acquire_cmdbuf(ctx, &len);
    return !cmd || !len || CVI_RT_LoadCmdbuf(e->rt, cmd, len, 0, 0, false, result) ? -1 : 0;
}
static void wait_sem(sem_t *s) {
    while (sem_wait(s) && errno == EINTR) {
    }
}
static void *run_device(void *user) {
    sg_engine *e = user;
    unsigned tail = 0;
    for (;;) {
        wait_sem(&e->ready);
        if (e->stop)
            return NULL;
        batch_slot *slot = &e->ring[tail];
        tail = (tail + 1) % DEPTH;
        const scan_group *g = &slot->group;
        CVI_RT_ARRAYBASE bases = {.gaddr_base2 = CVI_RT_MemGetPAddr(g->a->mem),
                                  .gaddr_base3 = CVI_RT_MemGetPAddr(g->b[0]->mem),
                                  .gaddr_base7 = CVI_RT_MemGetPAddr(slot->output)};
        if (g->blocks == GROUP) {
            bases.gaddr_base4 = CVI_RT_MemGetPAddr(g->b[1]->mem);
            bases.gaddr_base5 = CVI_RT_MemGetPAddr(g->b[2]->mem);
            bases.gaddr_base6 = CVI_RT_MemGetPAddr(g->b[3]->mem);
        }
#ifdef SG_PROFILE
        double start = now_ms();
#endif
        slot->result =
            CVI_RT_RunCmdbufEx(e->rt, g->blocks == GROUP ? e->grouped : e->single, &bases);
        size_t n = g->blocks * sizeof(words_t);
        if (!slot->result)
            slot->result = CVI_RT_MemInvldEx(e->rt, slot->output, n);
#ifdef SG_PROFILE
        slot->device_ms = now_ms() - start;
#endif
        sem_post(&slot->done);
    }
}
sg_engine *sg_open(void) {
    sg_engine *e = calloc(1, sizeof(*e));
    if (!e)
        return NULL;
    if (CVI_RT_Init(&e->rt))
        goto fail;
    e->ctx = CVI_RT_RegisterKernel(e->rt, 512 * 1024);
    if (!e->ctx)
        goto fail;
    for (int i = 0; i < DEPTH; i++) {
        batch_slot *slot = &e->ring[i];
        slot->output = CVI_RT_MemAlloc(e->rt, GROUP * sizeof(words_t));
        if (!slot->output)
            goto fail;
        slot->words = (const words_t *)CVI_RT_MemGetVAddr(slot->output);
        if (!slot->words)
            goto fail;
    }
    if (compile_scan(e, 1, &e->single) || compile_scan(e, GROUP, &e->grouped))
        goto fail;
    /* Secure one panel per side first, then grow the cache within the available
     * device memory. A partial cache remains usable on a smaller carve-out. */
    for (unsigned i = 0; i < B_SLOTS; i++) {
        for (int side = 0; side < 2; side++) {
            unsigned *slots = side ? &e->b_slots : &e->a_slots;
            if (i != *slots || i >= (side ? B_SLOTS : A_SLOTS))
                continue;
            packed_panel *panel = side ? &e->b[i] : &e->a[i];
            size_t bytes = (side ? B_SIZE : A_SIZE) * STEPS;
            panel->mem = CVI_RT_MemAlloc(e->rt, bytes);
            if (!panel->mem)
                continue;
            (*slots)++;
            panel->mapped = (int8_t *)CVI_RT_MemGetVAddr(panel->mem);
            if (!panel->mapped)
                goto fail;
            memset(panel->mapped, 0, bytes);
        }
    }
    if (!e->a_slots || !e->b_slots || sem_init(&e->ready, 0, 0))
        goto fail;
    unsigned made = 0;
    while (made < DEPTH && !sem_init(&e->ring[made].done, 0, 0))
        made++;
    if (made != DEPTH || pthread_create(&e->thread, NULL, run_device, e)) {
        while (made)
            sem_destroy(&e->ring[--made].done);
        sem_destroy(&e->ready);
        goto fail;
    }
    e->thread_started = 1;
    return e;
fail:
    sg_close(e);
    return NULL;
}
void sg_close(sg_engine *e) {
    if (!e)
        return;
    if (e->thread_started) {
        e->stop = 1;
        sem_post(&e->ready);
        pthread_join(e->thread, NULL);
        sem_destroy(&e->ready);
        for (int i = 0; i < DEPTH; i++)
            sem_destroy(&e->ring[i].done);
    }
    if (e->single)
        CVI_RT_MemFree(e->rt, e->single);
    if (e->grouped)
        CVI_RT_MemFree(e->rt, e->grouped);
    for (int i = 0; i < DEPTH; i++)
        if (e->ring[i].output)
            CVI_RT_MemFree(e->rt, e->ring[i].output);
    for (unsigned i = 0; i < e->a_slots; i++)
        if (e->a[i].mem)
            CVI_RT_MemFree(e->rt, e->a[i].mem);
    for (unsigned i = 0; i < e->b_slots; i++)
        CVI_RT_MemFree(e->rt, e->b[i].mem);
    if (e->ctx)
        CVI_RT_UnRegisterKernel(e->ctx);
    if (e->rt)
        CVI_RT_DeInit(e->rt);
    free(e);
}
static void le32(uint8_t *dst, uint32_t n) {
    for (int i = 0; i < 4; i++)
        dst[i] = (uint8_t)(n >> (8 * i));
}
static uint32_t read32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static void hash64(const uint8_t key[32], const uint8_t msg[64], uint8_t digest[32]) {
    uint32_t cv[8];
    load_key_words(key, cv);
    blake3_compress_in_place(cv, msg, 64, 0, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT);
    for (int i = 0; i < 8; i++)
        store32(digest + i * 4, cv[i]);
}
static void noise_hash(const uint8_t key[32], int side, uint32_t index, int offset,
                       uint8_t digest[32]) {
    uint8_t msg[64] = {0};
    le32(msg + offset, index + 1);
    memcpy(msg + 32, side ? "B_tensor" : "A_tensor", 8);
    hash64(key, msg, digest);
}
static void ensure_seed(sg_engine *e, int side, const uint8_t seed[32], sg_profile profile) {
    noise_table *nt = &e->noise[side];
    if (nt->profile == profile && !memcmp(seed, nt->seed, 32))
        return;
    for (int i = 0; i < K; i += 8) {
        uint8_t digest[32];
        noise_hash(seed, side, (uint32_t)i / 8, 4, digest);
        for (int j = 0; j < 8; j++) {
            uint32_t v = read32(digest + 4 * j);
            nt->pos[i + j] = v & (RANK - 1);
            nt->neg[i + j] = nt->pos[i + j] ^ (1 + (((uint64_t)(RANK - 1) * v) >> 32));
        }
    }
    memcpy(nt->seed, seed, 32);
    nt->profile = profile;
    if (side) {
        for (unsigned i = 0; i < e->b_slots; i++)
            e->b[i].cache.valid = 0;
    } else {
        for (unsigned i = 0; i < e->a_slots; i++)
            e->a[i].cache.valid = 0;
    }
}
static uint64_t mix(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
/* Six-bit samples leave bits 6 and 7 clear in every byte. Adding 64 before
 * subtraction gives 1..127 without a borrow between lanes. For sparse1,
 * use 128 and flip the sign bits to recover signed differences instead. */
static inline uint64_t subtract_bytes(uint64_t a, uint64_t b, sg_profile profile) {
    if (profile == SG_CONST64)
        return (a | UINT64_C(0x4040404040404040)) - b;
    const uint64_t bias = UINT64_C(0x8080808080808080);
    return ((a | bias) - b) ^ bias;
}
static uint32_t spatial_row(uint32_t row) { return (row % T) * TILE_ROWS + row / T; }
static void pack_a(packed_panel *panel, const noise_table *nt, uint32_t start, uint32_t count,
                   uint32_t sparse, uint64_t signal) {
    uint64_t samples[RANK][ROWS / 8];
    if (count != ROWS)
        memset(samples, 0, sizeof(samples));
    for (uint32_t r = 0; r < count; r++) {
        for (int j = 0; j < RANK / 32; j++) {
            uint8_t digest[32];
            noise_hash(nt->seed, 0, (start + r) * (RANK / 32) + j, 0, digest);
            for (int v = 0; v < 32; v++)
                ((uint8_t *)samples[j * 32 + v])[spatial_row(r)] = digest[v] & 63;
        }
    }
    for (int s = 0; s < STEPS; s++)
        for (int lane = 0; lane < LANES; lane++)
            for (int k = lane; k < RANK; k += LANES) {
                int i = s * RANK + k;
                const uint64_t *a = samples[nt->pos[i]], *b = samples[nt->neg[i]];
                uint64_t *dest =
                    (uint64_t *)(panel->mapped + s * A_SIZE + lane * A_LANE + (k / LANES) * ROWS);
                for (uint32_t r = 0; r < ROWS / 8; r++)
                    dest[r] = subtract_bytes(a[r], b[r], nt->profile);
            }
    if (sparse >= start && sparse - start < count) {
        for (int i = 0; i < K; i++) {
            int k = i % RANK;
            uint64_t index = (uint64_t)sparse * K + i;
            int value =
                (int)((mix(signal ^ (index * UINT64_C(0x9e3779b97f4a7c15))) >> 32) & 127) - 64;
            panel->mapped[(i / RANK) * A_SIZE + (k % LANES) * A_LANE + (k / LANES) * ROWS +
                          spatial_row(sparse - start)] += value;
        }
    }
}
static inline void swap_bytes(uint64_t *a, uint64_t *b, uint64_t mask, unsigned shift) {
    uint64_t t = ((*a >> shift) ^ *b) & mask;
    *a ^= t << shift;
    *b ^= t;
}
static void pack_b(packed_panel *panel, const noise_table *nt, uint32_t start, uint32_t count) {
    for (uint32_t r = 0; r < count; r += 8) {
        uint64_t table[RANK];
        for (int col = 0; col < 8; col++)
            for (int j = 0; j < RANK / 32; j++) {
                uint8_t digest[32];
                noise_hash(nt->seed, 1, (start + r + col) * (RANK / 32) + j, 0, digest);
                for (int v = 0; v < 32; v++)
                    ((uint8_t *)&table[j * 32 + v])[col] = digest[v] & 63;
            }
        for (int i = 0; i < K; i += 8) {
            /* Transpose the 8-column by 8-K fragment so each store writes
             * eight adjacent K bytes of the NPU's packed weights. */
            uint64_t v[8];
            for (int j = 0; j < 8; j++)
                v[j] = subtract_bytes(table[nt->pos[i + j]], table[nt->neg[i + j]], nt->profile);
            for (int j = 0; j < 8; j += 2)
                swap_bytes(&v[j], &v[j + 1], UINT64_C(0x00ff00ff00ff00ff), 8);
            for (int j = 0; j < 8; j++)
                if (!(j & 2))
                    swap_bytes(&v[j], &v[j + 2], UINT64_C(0x0000ffff0000ffff), 16);
            for (int j = 0; j < 4; j++)
                swap_bytes(&v[j], &v[j + 4], UINT64_C(0xffffffff), 32);
            int8_t *base = panel->mapped + (i / RANK) * B_SIZE + (r / T) * B_LANE + (r % T) * RANK +
                           (i % RANK);
            for (int j = 0; j < 8; j++)
                *(uint64_t *)(base + j * RANK) = v[j];
        }
    }
}
static int prepare_panel(sg_engine *e, packed_panel *panel, int side, uint32_t start,
                         uint32_t count, uint32_t sparse, uint64_t signal) {
    panel_cache *cache = &panel->cache;
    cache->valid = 0;
    noise_table *nt = &e->noise[side];
    /* Padded rows/columns never participate in a returned tile. All valid
     * rows and columns are overwritten; unused bytes may remain from a prior panel. */
    if (!side) {
        pack_a(panel, nt, start, count, sparse, signal);
    } else
        pack_b(panel, nt, start, count);
    if (CVI_RT_MemFlush(e->rt, panel->mem))
        return -1;
    *cache = (panel_cache){
        .start = start, .count = count, .sparse_row = sparse, .signal = signal, .valid = 1};
    return 0;
}
static int hit(const words_t words, const assignment *w, int y, int x) {
    uint8_t bytes[64], digest[32];
    for (int s = 0; s < 16; s++) {
        uint32_t lo = 0, hi = 0;
        for (int p = 0; p < 4; p++) {
            lo |= (uint32_t)words[s][p][x][y] << (p * 8);
            hi |= (uint32_t)words[16 + s][p][x][y] << (p * 8);
        }
        le32(bytes + 4 * s, ((lo << 13) | (lo >> 19)) ^ hi);
    }
    hash64(w->a_noise, bytes, digest);
    for (int j = 0; j < 32; j++) {
        uint8_t d = digest[31 - j], limit = w->bound_be[j];
        if (d != limit)
            return d < limit;
    }
    return 1;
}
static uint32_t smaller(uint32_t a, uint32_t b) { return a < b ? a : b; }
typedef struct {
    sg_engine *e;
    const assignment *work;
    int (*control)(void *);
    int (*emit)(void *, uint32_t);
    void *user;
    uint32_t *prefix;
#ifdef SG_PROFILE
    double prep_a, prep_b, wait, hashes, device;
#endif
} scan_session;

/* Results retire in issue order. The NPU owns a panel until all batches
 * referencing its packed bytes have finished. */
static int retire(scan_session *s, int report) {
    sg_engine *e = s->e;
    batch_slot *slot = &e->ring[e->head];
    TIMED(s->wait, wait_sem(&slot->done));
#ifdef SG_PROFILE
    s->device += slot->device_ms;
#endif
    scan_group *g = &slot->group;
    g->a->readers--;
    for (int i = 0; i < g->blocks; i++)
        g->b[i]->readers--;
    e->head = (e->head + 1) % DEPTH;
    e->pending--;
    if (slot->result)
        return -2;
    if (!report)
        return 0;
#ifdef SG_PROFILE
    double start = now_ms();
#endif
    for (uint32_t x = 0; x < g->width; x++)
        for (uint32_t y = 0; y < g->rows; y++)
            if (hit(slot->words[x / LANES], s->work, y, x % LANES) &&
                s->emit(s->user, g->first + y * (s->work->n / T) + x))
                return -1;
#ifdef SG_PROFILE
    s->hashes += now_ms() - start;
#endif
    *s->prefix = g->prefix;
    return 0;
}
static int get_panel(scan_session *s, packed_panel *p, int side, uint32_t start, uint32_t count,
                     uint32_t sparse, uint64_t seed) {
    const panel_cache *c = &p->cache;
    if (c->valid && c->start == start && c->count == count &&
        (side || (c->signal == seed && c->sparse_row == sparse)))
        return 0;
    while (p->readers) {
        int rc = retire(s, 1);
        if (rc)
            return rc;
        rc = s->control(s->user);
        if (rc)
            return rc;
    }
    int rc;
    if (side) {
        TIMED(s->prep_b, rc = prepare_panel(s->e, p, 1, start, count, 0, 0));
    } else {
        TIMED(s->prep_a, rc = prepare_panel(s->e, p, 0, start, count, sparse, seed));
    }
    return rc ? -2 : 0;
}
static void submit(sg_engine *e, const scan_group *g) {
    batch_slot *slot = &e->ring[(e->head + e->pending) % DEPTH];
    slot->group = *g;
    g->a->readers++;
    for (int i = 0; i < g->blocks; i++)
        g->b[i]->readers++;
    e->pending++;
    sem_post(&e->ready);
}
int sg_scan(sg_engine *e, const assignment *w, int (*control)(void *),
            int (*emit)(void *, uint32_t), void *user, uint32_t *prefix) {
    *prefix = 0;
    scan_session s = {
        .e = e, .work = w, .control = control, .emit = emit, .user = user, .prefix = prefix};
    uint64_t seed = 0;
    uint32_t sparse = UINT32_MAX; /* const64 has no signal row in the scanned range. */
    if (w->profile == SG_SPARSE1) {
        seed = read32(w->signal_seed) | ((uint64_t)read32(w->signal_seed + 4) << 32);
        sparse = (uint32_t)(mix(seed ^ UINT64_C(0xd1b54a32d192ed03)) % w->m);
    }
    ensure_seed(e, 0, w->a_noise, w->profile);
    ensure_seed(e, 1, w->b_noise, w->profile);
    uint32_t cols = w->n / T;
    unsigned bands = e->a_slots;
    if (cols <= e->b_slots * LANES && e->b[0].cache.valid)
        bands = 1;
    int rc = 0;
    for (uint32_t done = 0; done < w->count;) {
        uint32_t first = w->first + done, x0 = first % cols, y0 = first / cols,
                 rem = w->count - done;
        uint32_t height = (!x0 && rem >= cols) ? smaller(TILE_ROWS * bands, rem / cols) : 1;
        uint32_t width = smaller(cols - x0, rem);
        /* Keep a slab of A rows while traversing B. A B cache miss can serve
         * all rows in that slab before the slot is replaced on wide jobs. */
        for (uint32_t x = 0; x < width;) {
            int blocks = (width - x >= GROUP * LANES && e->b_slots >= GROUP) ? GROUP : 1;
            uint32_t span = smaller(width - x, blocks * LANES);
            for (uint32_t y = 0; y < height; y += TILE_ROWS) {
                rc = control(user);
                if (rc)
                    goto drain;
                if (e->pending == DEPTH && (rc = retire(&s, 1)))
                    goto drain;
                scan_group g = {.first = first + y * cols + x,
                                .rows = smaller(height - y, TILE_ROWS),
                                .width = span,
                                .blocks = blocks,
                                .a = &e->a[((y0 + y) / TILE_ROWS) % e->a_slots]};
                g.prefix = done + (x + span == width ? (y + g.rows) * width : x + span);
                rc = get_panel(&s, g.a, 0, (y0 + y) * T, g.rows * T, sparse, seed);
                if (rc)
                    goto drain;
                for (int i = 0; i < blocks; i++) {
                    uint32_t col = x0 + x + i * LANES;
                    g.b[i] = &e->b[(col / LANES) % e->b_slots];
                    rc = get_panel(&s, g.b[i], 1, col * T, smaller(LANES, span - i * LANES) * T, 0,
                                   0);
                    if (rc)
                        goto drain;
                }
                submit(e, &g);
            }
            x += span;
        }
        done += width * height;
    }
drain:
    while (e->pending) {
        if (!rc)
            rc = control(user);
        int status = retire(&s, !rc);
        if (!rc)
            rc = status;
    }
#ifdef SG_PROFILE
    fprintf(stderr,
            "stage_ms A=%.1f B=%.1f exposed_wait=%.1f jackpots=%.1f concurrent_device=%.1f\n",
            s.prep_a, s.prep_b, s.wait, s.hashes, s.device);
#endif
    return rc;
}
