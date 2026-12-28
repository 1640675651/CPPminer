#include "cp_pearl_hexagon_worker.h"

#include "cp_config.h"
#include "cp_jackpot.hpp"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_pearlx_client.h"
#include "cp_state.h"
#include "cp_util.h"

#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

/*
 * Hexagon cDSP worker. The DSP generates and packs all the noise; the host keeps signal A, its
 * hash, the seeds and the jackpot. Signals are constant 64, as in the CPU worker: B^T is all 64,
 * and A is 64 in the m scanned rows plus one random row m that only the commitment covers. Neither
 * is stored: the host keeps the hash of each 64-row block and the random row, and a share is
 * proven from those plus the blocks its rows fall in (cp_worker_fetch_share_witness).
 * CP_HEXAGON_ZERO_B=1 (or a DSP library without set_signal_fill): zero B^T, and A zero except
 * the random rows written so far, which the DSP reads from shared memory.
 *   job:     noisy B generated packed in DSP memory (pearlx set_b_gen).
 *   attempt: one random row of signal A on the host -> a_noise_seed and permutation pairs;
 *            then the matrix is scanned in launches of row_macros x col_macros 128x128
 *            macro blocks. The DSP runs the launches itself (scan_run): it generates and
 *            packs each row panel of noisy A, then runs it
 *            against one block of columns per launch. The mining thread follows through a
 *            shared control block, running the BLAKE3 jackpot over each finished launch,
 *            and stops the DSP on a hit or a new job.
 * Hash tile: 4 rows x 64 columns (half a 4x128 HVX register tile), proof layout 4x64.
 */

namespace {

constexpr int kTileRows = 4;
constexpr int kTileCols = 64;
constexpr int kRegCols = 128;
constexpr int kSplit = kRegCols / kTileCols;          // hash tiles per register tile
constexpr int kMacro = 128;                           // macro block: 128 x 128
constexpr int kMilestones = K_DIM / R_RANK;
static_assert(R_RANK == 128, "pearlx takes one milestone per 128 values of k");
constexpr int kRecWords = (kMilestones * kSplit + 31) / 32 * 32;

CpPearlx* g_px = nullptr;
int g_row_macros = CP_HEXAGON_LAUNCH_MACROS_DEFAULT;
/* --fused-jackpot: the DSP checks each launch itself and reports only a hit. */
bool g_fused_jackpot = false;
int g_col_macros = CP_HEXAGON_LAUNCH_MACROS_DEFAULT;

/* One long-lived thread makes the DSP calls (scan_run blocks for a whole segment). FastRPC
 * pairs every calling thread with a thread on the DSP, so a new caller per call pays that
 * setup each time (~8 ms measured), and the mining thread stays free for the jackpot. */
class DspThread {
public:
    DspThread() : th_([this] { loop(); }) {}
    ~DspThread()
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    void start(std::function<void()> job)
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            job_ = std::move(job);
            busy_ = true;
        }
        cv_.notify_all();
    }
    void wait()
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !busy_; });
    }

private:
    void loop()
    {
        /* The host's OpenMP threads (jackpot, noisy A) fill every core while the DSP runs;
         * a higher priority lets this thread return each launch's result and start the
         * next one at once instead of waiting for a time slice. */
        errno = 0;
        prio_ok_ = setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), -10) == 0;
        prio_errno_ = errno;
        std::unique_lock<std::mutex> lock(mu_);
        for(;;){
            cv_.wait(lock, [this] { return quit_ || (busy_ && job_); });
            if(quit_) return;
            std::function<void()> job = std::move(job_);
            job_ = nullptr;
            lock.unlock();
            job();
            lock.lock();
            busy_ = false;
            cv_.notify_all();
        }
    }
public:
    bool prio_ok_ = false;
    int prio_errno_ = 0;

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool busy_ = false;
    bool quit_ = false;
    std::thread th_;
};

DspThread* g_dsp = nullptr;

/* Cached hash tree of signal A (incremental hash_a), and CP_HEXAGON_HASH_CHECK=1 to compare
 * it with a full hash every attempt. */
PearlMatrixHash* g_ahash = nullptr;
const bool g_hash_check = [] {
    const char* v = getenv("CP_HEXAGON_HASH_CHECK");
    return v && *v && strcmp(v, "0") != 0;
}();
/* One random row of signal A per attempt (default); CP_HEXAGON_PREP_ROWPOKE=0 restores one
 * random value per column. */
const bool g_rowpoke = [] {
    const char* v = getenv("CP_HEXAGON_PREP_ROWPOKE");
    return !(v && v[0] == '0');
}();

/* Constant-64 signals (default), decided at init: see the top of the file. */
bool g_const64 = false;
/* Rows of a proof witness block: 256 chunks of 1 KB. m and n are multiples of 128, so constant
 * rows always fill whole blocks. */
constexpr int kBlockRows = CP_WITNESS_BLOCK_BYTES / K_DIM;
static_assert(kMacro % kBlockRows == 0, "constant rows must fill whole witness blocks");

/* Rows of the committed signal A for an m-row scan. */
int signal_rows(int m) { return g_const64 ? m + 1 : m; }

struct JobCache {
    uint8_t job_key[32]{};
    int m = 0;
    int n = 0;
    int salted = 0;
    int ready = 0;
    uint8_t b_noise_seed[32]{};
    std::vector<uint32_t> pairs_b;   /* B-side permutation, for re-deriving hit columns */
    /* Constant-64 (32-byte hashes): the all-64 blocks at positions 0 .. max(m, n) / kBlockRows - 1,
     * shared by A and B^T; B^T's root; then the current attempt's random row m of A, the hash of
     * its block (that row alone) and A's root. */
    std::vector<uint8_t> const_roots;
    uint8_t root_b[32]{};
    std::vector<int8_t> a_row;
    uint8_t a_tail[32]{};
    uint8_t root_a[32]{};
} g_job;

/* Launch s writes its records to slot s % kRecSlots; it starts once the host has checked
 * launch s - kRecSlots, so the host has one launch of slack. */
constexpr int kRecSlots = 2;
/* Zero-B: signal A per scan_run call, which maps its rows of A into the DSP. Constant-64 passes
 * no signal, so one call covers the attempt. */
constexpr size_t kSegmentBytes = (size_t)128 << 20;

/* Launch records and scan_run's control block (rpcmem, uncached, shared with the DSP). */
struct Buffers {
    int rows = 0;
    int cols = 0;
    size_t xr_words = 0;         /* per slot */
    uint32_t* xr = nullptr;      /* kRecSlots slots */
    uint32_t* ctl = nullptr;     /* CP_PEARLX_CTL_WORDS */
    uint32_t epoch = 0;
} g_buf;

void free_buffers()
{
    cp_pearlx_free(g_px, g_buf.xr);
    cp_pearlx_free(g_px, g_buf.ctl);
    g_buf.xr = nullptr;
    g_buf.ctl = nullptr;
    g_buf.rows = g_buf.cols = 0;
    g_buf.xr_words = 0;
}

/* The control block's words (cp_pearlx_client.h): the host stores only its own half. */
uint32_t ctl_load(int w)
{
    return __atomic_load_n(&g_buf.ctl[w], __ATOMIC_ACQUIRE);
}

void ctl_store(int w, uint32_t v)
{
    __atomic_store_n(&g_buf.ctl[w], v, __ATOMIC_RELEASE);
}

/* Launch size for an m x n matrix (m, n multiples of 1024): rows x cols, at most. */
void launch_shape(int m, int n, int* rows, int* cols)
{
    *rows = g_row_macros * kMacro < m ? g_row_macros * kMacro : m;
    *cols = g_col_macros * kMacro < n ? g_col_macros * kMacro : n;
}

int ensure_buffers(int rows, int cols)
{
    if(g_buf.rows == rows && g_buf.cols == cols)
        return 0;
    free_buffers();
    const size_t xr_words = (size_t)(cols / kRegCols) * (rows / kTileRows) * kRecWords;
    /* Uncached: the host reads the records while the DSP is still running, and the DSP
     * writes them out to memory itself. The jackpot reads them slower, but it runs while
     * the DSP is busy. */
    g_buf.xr = (uint32_t*)cp_pearlx_alloc_uncached(g_px, kRecSlots * xr_words * sizeof(uint32_t));
    g_buf.ctl = (uint32_t*)cp_pearlx_alloc_uncached(g_px, CP_PEARLX_CTL_WORDS * sizeof(uint32_t));
    if(!g_buf.xr || !g_buf.ctl){
        fprintf(stderr, "[hexagon] rpcmem allocation failed (launch %d x %d)\n", rows, cols);
        free_buffers();
        return -1;
    }
    /* Word stores (memset may use cache-zeroing instructions, unsafe on uncached memory).
     * The DSP has not used the block yet, so the host may write both halves this once. */
    for(int w = 0; w < CP_PEARLX_CTL_WORDS; w++)
        ctl_store(w, 0);
    g_buf.rows = rows;
    g_buf.cols = cols;
    g_buf.xr_words = xr_words;
    return 0;
}

int job_matches(const uint8_t job_key[32], int m, int n)
{
    return g_job.ready && g_job.m == m && g_job.n == n && memcmp(g_job.job_key, job_key, 32) == 0;
}

/* Noise seed + label as the 16 words pearlx set_*_gen take. */
void seed_label_words(const uint8_t seed[32], const uint8_t label[32], uint32_t out[16])
{
    memcpy(out, seed, 32);
    memcpy(out + 8, label, 32);
}

/* Bytes of the DSP's tree of a bytes-long matrix (pearlx tree_cvs). */
size_t tree_bytes(size_t bytes)
{
    return pearl_matrix_tree_nodes(bytes / 1024) * 32;
}

/* CP_HEXAGON_HOST_TREE=1: the tree above the chunk hashes on the host (the old split). */
const bool g_host_tree = [] {
    const char* v = getenv("CP_HEXAGON_HOST_TREE");
    return v && *v && strcmp(v, "0") != 0;
}();

/* Keyed matrix hash on the DSP: the chunk hashes and every level of the tree above them;
 * the host merges the subtree tops into the root of data (NULL: all zeros), and copies the
 * tree into cache when given (for incremental updates). tree: tree_bytes(bytes) of rpcmem.
 * If the DSP library has no tree_cvs (an older skel), the host builds the tree from the
 * chunk hashes. */
int dsp_matrix_hash(const int8_t* data, size_t bytes, const uint8_t key[32], uint8_t* tree,
                    PearlMatrixHash* cache, uint8_t root[32], double* dsp_sec)
{
    uint32_t key8[8];
    memcpy(key8, key, 32);
    uint64_t us = 0;
    static bool tree_ok = true;
    if(tree_ok && !g_host_tree){
        if(cp_pearlx_tree_cvs(g_px, data, bytes, key8, (uint32_t*)tree, tree_bytes(bytes) / 4,
                              &us) == 0){
            *dsp_sec += us / 1e6;
            return pearl_matrix_hash_from_tree(cache, data, bytes, key, tree, root);
        }
        fprintf(stderr, "[hexagon] pearlx tree_cvs failed (older libpearlx_skel.so?); "
                        "building the hash trees on the host\n");
        tree_ok = false;
    }
    if(cp_pearlx_chunk_cvs(g_px, data, bytes, key8, (uint32_t*)tree, &us) != 0)
        return -1;
    *dsp_sec += us / 1e6;
    PearlMatrixHash* h = cache ? cache : pearl_matrix_hash_create();
    const int rc = h ? pearl_matrix_hash_from_cvs(h, data, bytes, key, tree, root) : -1;
    if(!cache) pearl_matrix_hash_free(h);
    return rc;
}

/* Constant-64: the hashes of the all-64 blocks 0 .. rows / kBlockRows - 1 under key into
 * g_job.const_roots, from the DSP's tree (level 8: 256 chunks a node), or from the host if that
 * fails or with CP_HEXAGON_HOST_TREE=1. */
int hash_const_blocks(const uint8_t key[32], int rows, double* dsp_sec)
{
    const int blocks = rows / kBlockRows;
    const size_t bytes = (size_t)rows * K_DIM;
    g_job.const_roots.resize((size_t)blocks * 32);
    if(!g_host_tree){
        uint8_t* tree = (uint8_t*)cp_pearlx_alloc(g_px, tree_bytes(bytes));
        uint32_t key8[8];
        memcpy(key8, key, 32);
        uint64_t us = 0;
        const bool ok = tree && cp_pearlx_tree_cvs(g_px, nullptr, bytes, key8, (uint32_t*)tree,
                                                   tree_bytes(bytes) / 4, &us) == 0;
        if(ok){
            static_assert(CP_WITNESS_BLOCK_CHUNKS == 1 << 8, "tree level of a witness block");
            memcpy(g_job.const_roots.data(),
                   tree + pearl_matrix_tree_level_offset(bytes / 1024, 8) * 32, (size_t)blocks * 32);
            *dsp_sec += us / 1e6;
        }
        cp_pearlx_free(g_px, tree);
        if(ok) return 0;
        fprintf(stderr, "[hexagon] DSP hash of the constant signals failed; hashing them on the "
                        "host\n");
    }
    const std::vector<int8_t> block((size_t)CP_WITNESS_BLOCK_BYTES, (int8_t)64);
    std::atomic<int> bad{0};
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(int b = 0; b < blocks; b++)
        if(pearl_keyed_subtree_cv(key, (uint64_t)b * CP_WITNESS_BLOCK_CHUNKS, block.data(),
                                  CP_WITNESS_BLOCK_CHUNKS,
                                  g_job.const_roots.data() + (size_t)b * 32) != 0)
            bad = 1;
    return bad ? -1 : 0;
}

/* Constant-64: this attempt's random row and the root of A, from the constant blocks' hashes and
 * the row's. */
int hash_const_a(const uint8_t key[32], int m, const uint8_t* a_rng, int a_rng_len)
{
    int row = -1;
    g_job.a_row.resize(K_DIM);
    if(pearl_fill_random_a_row(a_rng, a_rng_len, 1, K_DIM, g_job.a_row.data(), &row) != 0 ||
       pearl_keyed_subtree_cv(key, (uint64_t)m * K_DIM / 1024, g_job.a_row.data(), K_DIM / 1024,
                              g_job.a_tail) != 0)
        return -1;
    const int blocks = m / kBlockRows;
    std::vector<uint8_t> roots(g_job.const_roots.begin(),
                               g_job.const_roots.begin() + (size_t)blocks * 32);
    roots.insert(roots.end(), g_job.a_tail, g_job.a_tail + 32);
    return pearl_root_from_chunk_cvs(roots.data(), blocks + 1, key, g_job.root_a);
}

/* CP_HEXAGON_HASH_CHECK=1, constant-64: A's root from the whole matrix, built for the check. */
bool const_a_root_ok(const uint8_t key[32], int m)
{
    std::vector<int8_t> a((size_t)(m + 1) * K_DIM, (int8_t)64);
    memcpy(a.data() + (size_t)m * K_DIM, g_job.a_row.data(), K_DIM);
    uint8_t full[32];
    pearl_keyed_digest_int8(a.data(), a.size(), key, full);
    return memcmp(full, g_job.root_a, 32) == 0;
}

/* The job's B: its noise seed from the hash of the constant B^T, then noisy B
 * generated and packed in DSP memory. Then signal A's hash tree under the new job key, so
 * that the job's first attempt rehashes only what it changes (constant-64: one DSP tree gives
 * the block hashes of both). Both hashes run on the DSP,
 * chunks and tree; the host only finishes each root and keeps the block hashes
 * (zero-B: a copy of A's tree). */
int prepare_job(const uint8_t job_key[32], int m, int n)
{
    if(!g_px) return -2;
    if(n % kMacro != 0 || m % kMacro != 0){
        fprintf(stderr, "[hexagon] m and n must be multiples of %d (got %dx%d)\n", kMacro, m, n);
        return -2;
    }
    const double t0 = cp_now_sec();
    g_job.ready = 0;
    memcpy(g_job.job_key, job_key, 32);
    g_job.m = m;
    g_job.n = n;
    const size_t b_bytes = (size_t)n * K_DIM, a_bytes = (size_t)m * K_DIM;
    uint8_t* cvs = g_const64 ? nullptr
                             : (uint8_t*)cp_pearlx_alloc(g_px, tree_bytes(std::max(b_bytes, a_bytes)));
    double hash_dsp_sec = 0.0;
    auto host_b_seed = [&](uint8_t out[32]) {
        if(g_const64)
            pearl_b_noise_seed_from_const_bt(job_key, 64, n, K_DIM, g_job.salted, out);
        else
            pearl_b_noise_seed_from_bt(job_key, NULL, n, K_DIM, g_job.salted, out);
    };

    if(g_const64){
        if(hash_const_blocks(job_key, std::max(m, n), &hash_dsp_sec) != 0 ||
           pearl_root_from_chunk_cvs(g_job.const_roots.data(), n / kBlockRows, job_key,
                                     g_job.root_b) != 0){
            fprintf(stderr, "[hexagon] hashing the constant signals failed\n");
            return -2;
        }
        pearl_b_noise_seed_from_root(job_key, g_job.root_b, n, g_job.salted, g_job.b_noise_seed);
    } else if(cvs && dsp_matrix_hash(NULL, b_bytes, job_key, cvs, nullptr, g_job.root_b,
                                     &hash_dsp_sec) == 0){
        pearl_b_noise_seed_from_root(job_key, g_job.root_b, n, g_job.salted, g_job.b_noise_seed);
    } else {
        fprintf(stderr, "[hexagon] DSP hash of the zero B failed; hashing it on the host\n");
        host_b_seed(g_job.b_noise_seed);
    }
    if(g_hash_check){
        uint8_t ref[32];
        host_b_seed(ref);
        const bool same = memcmp(ref, g_job.b_noise_seed, 32) == 0;
        printf("[hexagon] hash check: B noise seed from the DSP %s the host's\n",
               same ? "matches" : "DIFFERS FROM");
        if(!same) memcpy(g_job.b_noise_seed, ref, 32);
    }
    const double t_seed = cp_now_sec() - t0;
    g_job.pairs_b.assign((size_t)K_DIM * 2, 0);
    pearl_build_perm_pairs_b(g_job.b_noise_seed, K_DIM, R_RANK, g_job.pairs_b.data());

    uint32_t seed_label[16];
    seed_label_words(g_job.b_noise_seed, PEARL_SEED_LABEL_B, seed_label);
    uint64_t dsp_us = 0;
    const int err = cp_pearlx_set_b_gen(g_px, n, K_DIM, seed_label, g_job.pairs_b.data(), &dsp_us);
    if(err){
        cp_pearlx_free(g_px, cvs);
        fprintf(stderr, "[hexagon] pearlx set_b_gen failed (0x%x): n=%d may not fit in DSP "
                        "memory\n", err, n);
        return -2;
    }

    /* Zero-B: signal A (unless a proof still holds it): its tree for this key, so attempt 0 is
     * incremental like the rest. */
    double t_a = 0.0;
    if(h_Ap_global && cvs){
        const double ta0 = cp_now_sec();
        if(!g_ahash) g_ahash = pearl_matrix_hash_create();
        uint8_t root_a[32];
        if(g_ahash &&
           dsp_matrix_hash(h_Ap_global, a_bytes, job_key, cvs, g_ahash, root_a,
                           &hash_dsp_sec) == 0){
            if(g_hash_check){
                uint8_t ref[32];
                pearl_keyed_digest_int8(h_Ap_global, a_bytes, job_key, ref);
                printf("[hexagon] hash check: signal A tree from the DSP %s the host's hash\n",
                       memcmp(ref, root_a, 32) == 0 ? "matches" : "DIFFERS FROM");
                if(memcmp(ref, root_a, 32) != 0) pearl_matrix_hash_invalidate(g_ahash);
            }
        } else if(g_ahash) {
            pearl_matrix_hash_invalidate(g_ahash);
        }
        t_a = cp_now_sec() - ta0;
    }
    cp_pearlx_free(g_px, cvs);

    int rows, cols;
    launch_shape(m, n, &rows, &cols);
    if(ensure_buffers(rows, cols) != 0)
        return -2;
    printf("[hexagon] job setup %.3fs: B seed %.3fs, noisy B generated on the DSP %.3fs, "
           "signal A hash tree %.3fs; hashes: DSP %.3fs, host and calls %.3fs (salted=%d)\n",
           cp_now_sec() - t0, t_seed, dsp_us / 1e6, t_a, hash_dsp_sec,
           t_seed + t_a - hash_dsp_sec, g_job.salted);
    fflush(stdout);
    g_job.ready = 1;
    return 0;
}

/* One DSP launch: rows [row0, row0 + rows) x columns [col0, col0 + cols). */
struct Launch {
    int panel;
    int row0, rows;
    int col0, cols;
    int first_in_panel;
    int index_in_panel, launches_in_panel;
};

struct Hit {
    int found = 0;
    int t_rows = -1;
    int t_cols = -1;
    uint32_t xor_words[kMilestones]{};
};

/* Jackpot over one launch's records: [cols/128 column tiles][rows/4 row tiles][kRecWords],
 * word ms * 2 + h = hash tile h of the register tile after milestone ms. */
Hit check_launch(const Launch& l, const uint32_t* xr, const uint32_t a_key8[8],
                 const uint32_t bound[8])
{
    const int mt = l.rows / kTileRows;
    const int records = (l.cols / kRegCols) * mt;
    std::atomic<int> best{-1};   /* lowest hit (record * 2 + half), for a deterministic pick */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(int rec = 0; rec < records; rec++){
        /* The records are uncached: copy each one in with wide loads instead of reading its
         * words one by one (one memory transaction per load either way). */
        uint32_t w[kRecWords];
        memcpy(w, xr + (size_t)rec * kRecWords, sizeof(w));
        for(int h = 0; h < kSplit; h++){
            uint32_t ms_xor[kMilestones];
            for(int ms = 0; ms < kMilestones; ms++)
                ms_xor[ms] = w[ms * kSplit + h];
            if(cp_jackpot::tile_beats_target(ms_xor, kMilestones, a_key8, bound)){
                const int id = rec * kSplit + h;
                int cur = best.load();
                while((cur < 0 || id < cur) && !best.compare_exchange_weak(cur, id)){
                }
            }
        }
    }
    Hit hit;
    const int id = best.load();
    if(id >= 0){
        const int rec = id / kSplit, h = id % kSplit;
        const int nt = rec / mt, t = rec % mt;
        hit.found = 1;
        hit.t_rows = l.row0 + t * kTileRows;
        hit.t_cols = l.col0 + nt * kRegCols + h * kTileCols;
        const uint32_t* w = xr + (size_t)rec * kRecWords;
        for(int ms = 0; ms < kMilestones; ms++)
            hit.xor_words[ms] = w[ms * kSplit + h];
    }
    return hit;
}

/* Recompute a hit tile on the host: its A rows from signal A (NULL: constant 64) and B columns from the job
 * seed, with the host's noise code. A DSP fault (kernel or noise generation) can therefore
 * never turn into an invalid share. */
int verify_hit(const Hit& hit, const int8_t* a_sig, const uint8_t a_seed[32],
               const uint32_t* pairs_a, const uint32_t a_key8[8], const uint32_t bound[8])
{
    std::vector<int8_t> bcol((size_t)kTileCols * K_DIM), el((size_t)R_RANK), nr((size_t)K_DIM);
    std::vector<int8_t> arow((size_t)kTileRows * K_DIM);
    const std::vector<int8_t> const_row((size_t)K_DIM, (int8_t)(g_const64 ? 64 : 0));
    for(int i = 0; i < kTileRows; i++)
        pearl_fuse_noise_row_a_buf(hit.t_rows + i, K_DIM, R_RANK, a_seed, pairs_a,
                                   a_sig ? a_sig + (size_t)(hit.t_rows + i) * K_DIM
                                         : const_row.data(),
                                   arow.data() + (size_t)i * K_DIM, el.data(), nr.data());
    for(int j = 0; j < kTileCols; j++)
        pearl_fuse_noise_row_b_buf(hit.t_cols + j, K_DIM, R_RANK, g_job.b_noise_seed,
                                   g_job.pairs_b.data(), const_row.data(), bcol.data() + (size_t)j * K_DIM,
                                   el.data(), nr.data());
    uint32_t ref[kMilestones] = {};
    for(int i = 0; i < kTileRows; i++){
        const int8_t* a = arow.data() + (size_t)i * K_DIM;
        for(int j = 0; j < kTileCols; j++){
            const int8_t* b = bcol.data() + (size_t)j * K_DIM;
            int32_t acc = 0;
            for(int ms = 0; ms < kMilestones; ms++){
                for(int l = ms * R_RANK; l < (ms + 1) * R_RANK; l++)
                    acc += (int32_t)a[l] * (int32_t)b[l];
                ref[ms] ^= (uint32_t)acc;
            }
        }
    }
    if(memcmp(ref, hit.xor_words, sizeof(ref)) != 0){
        fprintf(stderr, "[hexagon] DSP tile XOR differs from the host recompute at t_rows=%d "
                        "t_cols=%d; share dropped\n", hit.t_rows, hit.t_cols);
        return -1;
    }
    return cp_jackpot::tile_beats_target(ref, kMilestones, a_key8, bound) ? 0 : -1;
}

} /* namespace */

extern "C" int8_t* cp_pearl_hexagon_worker_alloc_signal_a(size_t bytes)
{
    /* Zero-B only. Shared with the DSP: scan_run reads each panel's signal rows in place. */
    if(!g_px) return nullptr;
    int8_t* p = (int8_t*)cp_pearlx_alloc(g_px, bytes);
    if(p) memset(p, 0, bytes);
    return p;
}

extern "C" void cp_pearl_hexagon_worker_free_signal_a(int8_t* p)
{
    if(p && g_px) cp_pearlx_free(g_px, p);
}

extern "C" int cp_pearl_hexagon_worker_proof_rows(int m)
{
    return signal_rows(m);
}

extern "C" int cp_pearl_hexagon_worker_supports_share_witness(void)
{
    return g_const64 ? 1 : 0;
}

/* Constant-64: an all-64 matrix's witness blocks idx[0..count) (malloc'd). tail_row: the row after
 * the constant ones (A's random row), alone in its zero-padded block. */
static uint8_t* const_witness_blocks(const uint32_t* idx, int count, int const_rows,
                                     const int8_t* tail_row)
{
    uint8_t* blocks = (uint8_t*)calloc((size_t)count, CP_WITNESS_BLOCK_BYTES);
    for(int i = 0; blocks && i < count; i++){
        uint8_t* dst = blocks + (size_t)i * CP_WITNESS_BLOCK_BYTES;
        if((int)idx[i] < const_rows / kBlockRows) memset(dst, 64, CP_WITNESS_BLOCK_BYTES);
        else if(tail_row) memcpy(dst, tail_row, K_DIM);
    }
    return blocks;
}

extern "C" int cp_pearl_hexagon_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout,
                                                           CpShareWitness** out)
{
    if(!out) return -1;
    *out = nullptr;
    if(!g_const64 || !g_job.ready || g_job.a_row.empty()) return -1;
    CpShareWitness* w = (CpShareWitness*)calloc(1, sizeof(CpShareWitness));
    if(!w) return -1;
    const int m = g_job.m, n = g_job.n;
    const size_t a_const = (size_t)(m / kBlockRows) * 32, b_const = (size_t)(n / kBlockRows) * 32;
    const int na = cp_proof_witness_blocks(tile_layout, 0, t_rows, signal_rows(m), K_DIM,
                                           w->a_block_idx, CP_WITNESS_MAX_BLOCKS);
    const int nb = cp_proof_witness_blocks(tile_layout, 1, t_cols, n, K_DIM, w->bt_block_idx,
                                           CP_WITNESS_MAX_BLOCKS);
    w->tile_layout = tile_layout;
    if(na > 0 && nb > 0){
        w->a_blocks = const_witness_blocks(w->a_block_idx, na, m, g_job.a_row.data());
        w->bt_blocks = const_witness_blocks(w->bt_block_idx, nb, n, nullptr);
        w->a_subroots = (uint8_t*)malloc(a_const + 32);
        w->bt_subroots = (uint8_t*)malloc(b_const);
    }
    if(!w->a_blocks || !w->bt_blocks || !w->a_subroots || !w->bt_subroots){
        fprintf(stderr, "[hexagon] share witness failed (t_rows=%d t_cols=%d layout=%d)\n", t_rows,
                t_cols, tile_layout);
        cp_share_witness_free(w);
        return -1;
    }
    w->a_num_blocks = (size_t)na;
    w->bt_num_blocks = (size_t)nb;
    memcpy(w->a_subroots, g_job.const_roots.data(), a_const);
    memcpy(w->a_subroots + a_const, g_job.a_tail, 32);
    w->a_num_subroots = a_const / 32 + 1;
    memcpy(w->a_root, g_job.root_a, 32);
    memcpy(w->bt_subroots, g_job.const_roots.data(), b_const);
    w->bt_num_subroots = b_const / 32;
    memcpy(w->bt_root, g_job.root_b, 32);
    *out = w;
    return 0;
}

extern "C" void cp_pearl_hexagon_worker_set_launch(int row_macros, int col_macros)
{
    g_row_macros = row_macros > 0 ? row_macros : CP_HEXAGON_LAUNCH_MACROS_DEFAULT;
    g_col_macros = col_macros > 0 ? col_macros : CP_HEXAGON_LAUNCH_MACROS_DEFAULT;
}

extern "C" void cp_pearl_hexagon_worker_set_fused_jackpot(int on)
{
    g_fused_jackpot = on != 0;
}

extern "C" void cp_pearl_hexagon_worker_launch(int m, int n, int* rows, int* cols)
{
    launch_shape(m, n, rows, cols);
}

extern "C" void cp_pearl_hexagon_worker_init(void)
{
    if(g_px) return;
    g_px = cp_pearlx_open();
    if(!g_px) return;
    const char* zero_b = getenv("CP_HEXAGON_ZERO_B");
    g_const64 = !(zero_b && zero_b[0] == '1');
    if(g_const64){
        const int err = cp_pearlx_set_signal_fill(g_px, 64);
        if(err){
            fprintf(stderr, "[hexagon] pearlx set_signal_fill failed (0x%x): libpearlx_skel.so is "
                            "older than this miner; using zero-B signals\n", err);
            g_const64 = false;
        }
    }
    g_dsp = new DspThread();
    g_dsp->start([] {});   /* runs the thread's setup (priority) before we report it */
    g_dsp->wait();
    int hvx = 0, vote_err = 0, mhz = 0, vtcm_kb = 0;
    cp_pearlx_info(g_px, &hvx, &vote_err, &mhz, &vtcm_kb);
    printf("[hexagon] cDSP: %d HVX contexts, %d MHz, VTCM %d KB, max-clock vote %s\n", hvx, mhz,
           vtcm_kb, vote_err ? "FAILED" : "ok");
    printf("[hexagon] fused HVX GEMM + XOR (4x64 hash tiles, %s), %s\n",
           g_const64 ? "constant-64 signals, not stored" : "zero-B, signal A in host memory",
           g_fused_jackpot ? "BLAKE3 jackpot on the DSP (--fused-jackpot)"
                           : "host BLAKE3 jackpot");
    if(g_dsp->prio_ok_)
        printf("[hexagon] DSP launch thread: nice -10\n");
    else
        printf("[hexagon] DSP launch thread: default priority (raising it failed: %s)\n",
               strerror(g_dsp->prio_errno_));
    fflush(stdout);
}

extern "C" void cp_pearl_hexagon_worker_shutdown(void)
{
    delete g_dsp;
    g_dsp = nullptr;
    pearl_matrix_hash_free(g_ahash);
    g_ahash = nullptr;
    free_buffers();
    g_job.ready = 0;
    g_job.pairs_b.clear();
    cp_pearlx_close(g_px);
    g_px = nullptr;
}

extern "C" int cp_pearl_hexagon_worker_is_ready(void)
{
    return g_px != nullptr;
}

extern "C" int cp_pearl_hexagon_worker_list_devices(void)
{
    cp_pearl_hexagon_worker_init();
    return g_px ? 1 : 0;
}

extern "C" void cp_pearl_hexagon_worker_begin_job(const uint8_t job_key[32], int m, int n,
                                                  uint32_t cert_version)
{
    g_job.ready = 0;
    g_job.salted = cert_version >= 3 ? 1 : 0;
    if(g_px)
        prepare_job(job_key, m, n);
}

extern "C" int cp_pearl_hexagon_worker_mine_attempt(
        const uint8_t* ab_seed, int ab_seed_len, const uint8_t job_key[32],
        const uint32_t pool_tgt[8], int m, int n, int cpu_matrices,
        const int8_t* h_A_noisy, const int8_t* h_B_noisy, const uint8_t* a_key,
        int8_t* h_A_sig, int8_t* h_Bt_sig, int* out_t_rows, int* out_t_cols,
        uint64_t* out_tiles_scanned)
{
    (void)ab_seed;
    (void)ab_seed_len;
    (void)cpu_matrices;
    (void)h_A_noisy;
    (void)h_B_noisy;
    (void)a_key;
    (void)h_Bt_sig;
    if(out_tiles_scanned) *out_tiles_scanned = 0;
    if(out_t_rows) *out_t_rows = -1;
    if(out_t_cols) *out_t_cols = -1;
    if(!g_px){
        fprintf(stderr, "[hexagon] cDSP not available\n");
        return -2;
    }
    if(g_const64) h_A_sig = nullptr;   /* not stored */
    else if(!h_A_sig){
        fprintf(stderr, "[hexagon] mine_attempt requires h_Ap_global\n");
        return -2;
    }
    const double attempt_t0 = cp_now_sec();
#if defined(_OPENMP) && defined(KMP_VERSION_MAJOR)
    /* LLVM OpenMP keeps a team's threads spinning for 200 ms after each parallel region.
     * The jackpot runs ~15-80 ms per ~170 ms DSP launch, so they would never sleep: five
     * idle cores at 100%. Sleep at once instead (this thread's regions only; the CPU
     * backend keeps spinning). Costs ~0.35%: the attempt's last check, which nothing
     * overlaps, runs on cores the governor has clocked down. */
    kmp_set_blocktime(0);
#endif
    if(!job_matches(job_key, m, n)){
        const int rc = prepare_job(job_key, m, n);
        if(rc != 0) return rc;
    }

    /* Signal A: one random row per attempt (CSPRNG seed), as the CPU and GPU backends do,
     * then the attempt's noise seed. Constant-64: always row m, past the scanned rows.
     * CP_HEXAGON_PREP_ROWPOKE=0 (zero-B only): one random value per
     * column instead (~K_DIM chunks to rehash instead of K_DIM / 1024). */
    uint8_t a_rng[32];
    if(cp_random_bytes(a_rng, sizeof(a_rng)) != 0){
        fprintf(stderr, "[hexagon] CSPRNG failed for random A\n");
        return -2;
    }
    const int a_rows = signal_rows(m);
    uint8_t hash_a[32];
    size_t rehashed = 0;
    double hash_sec = 0.0;
    if(g_const64){
        const double t_hash = cp_now_sec();
        if(hash_const_a(job_key, m, a_rng, (int)sizeof(a_rng)) != 0){
            fprintf(stderr, "[hexagon] hashing signal A failed\n");
            return -2;
        }
        memcpy(hash_a, g_job.root_a, 32);
        rehashed = K_DIM / 1024;
        hash_sec = cp_now_sec() - t_hash;
        if(g_hash_check){
            const bool same = const_a_root_ok(job_key, m);
            printf("[hexagon] hash check: hash_a from the block hashes %s the full hash\n",
                   same ? "matches" : "DIFFERS FROM");
            if(!same) return -2;
        }
    } else {
        std::vector<uint64_t> changed;
        if(g_rowpoke){
            int row = -1;
            if(pearl_fill_random_a_row(a_rng, (int)sizeof(a_rng), m, K_DIM, h_A_sig, &row) != 0)
                return -1;
            const uint64_t base = (uint64_t)row * K_DIM;
            for(uint64_t off = 0; off < (uint64_t)K_DIM; off += 1024)
                changed.push_back(base + off);
            changed.push_back(base + K_DIM - 1);
        } else {
            changed.resize((size_t)K_DIM);
            if(pearl_perturb_random_a_one_per_col_ex(a_rng, (int)sizeof(a_rng), m, K_DIM, h_A_sig,
                                                     changed.data()) != 0)
                return -1;
        }
        /* hash_a over all of signal A, but only the chunks this attempt wrote (and their tree
         * ancestors) are hashed again; the first attempt of a job hashes everything. */
        const double t_hash = cp_now_sec();
        if(!g_ahash) g_ahash = pearl_matrix_hash_create();
        if(pearl_matrix_hash_digest(g_ahash, h_A_sig, (size_t)m * K_DIM, job_key, changed.data(),
                                    changed.size(), hash_a, &rehashed) != 0){
            fprintf(stderr, "[hexagon] incremental hash of signal A failed; hashing it all\n");
            pearl_matrix_hash_invalidate(g_ahash);
            pearl_keyed_digest_int8(h_A_sig, (size_t)m * K_DIM, job_key, hash_a);
            rehashed = (size_t)m * K_DIM / 1024;
        }
        hash_sec = cp_now_sec() - t_hash;
        if(g_hash_check){
            uint8_t full[32];
            pearl_keyed_digest_int8(h_A_sig, (size_t)m * K_DIM, job_key, full);
            printf("[hexagon] hash check: incremental hash_a %s the full hash\n",
                   memcmp(full, hash_a, 32) == 0 ? "matches" : "DIFFERS FROM");
            if(memcmp(full, hash_a, 32) != 0){
                pearl_matrix_hash_invalidate(g_ahash);
                memcpy(hash_a, full, 32);
            }
        }
    }
    uint8_t a_seed[32];
    pearl_a_noise_seed_from_hash(g_job.b_noise_seed, hash_a, (uint32_t)a_rows, g_job.salted, a_seed);
    std::vector<uint32_t> pairs_a((size_t)K_DIM * 2);
    pearl_build_perm_pairs_a(a_seed, K_DIM, R_RANK, pairs_a.data());

    uint32_t bound[8];
    cp_scale_jackpot_target(pool_tgt, bound);
    uint32_t a_key8[8];
    memcpy(a_key8, a_seed, 32);

    /* Launch grid: row panels of at most g_buf.rows, column blocks of at most g_buf.cols
     * (m and n are multiples of 1024, so every piece is a multiple of 128). */
    std::vector<Launch> launches;
    std::vector<int> panel_rows;
    for(int p = 0, row0 = 0; row0 < m; p++, row0 += g_buf.rows){
        const int rows = m - row0 < g_buf.rows ? m - row0 : g_buf.rows;
        const int per_panel = (n + g_buf.cols - 1) / g_buf.cols;
        panel_rows.push_back(rows);
        for(int c = 0, col0 = 0; col0 < n; c++, col0 += g_buf.cols){
            const int cols = n - col0 < g_buf.cols ? n - col0 : g_buf.cols;
            launches.push_back({p, row0, rows, col0, cols, c == 0, c, per_panel});
        }
    }
    const int S = (int)launches.size();
    const int panels = (int)panel_rows.size();

    double check_sec = 0.0, wait_sec = 0.0;
    uint32_t a_seed_label[16];
    seed_label_words(a_seed, PEARL_SEED_LABEL_A, a_seed_label);

    const double prep_sec = cp_now_sec() - attempt_t0;
    const double scan_t0 = cp_now_sec();
    double last_report = scan_t0;
    uint64_t tiles_done = 0;
    Hit hit;
    int rc = 0;

    /* The scan setup is the same for every attempt: log it once. */
    static bool scan_logged = false;
    if(!scan_logged){
        scan_logged = true;
        printf("[hexagon] plain_proof scan %d launches of %dx%d (%d panels), %llu hash tiles, "
               "difficulty scaled by %llu\n",
               S, g_buf.rows, g_buf.cols, panels,
               (unsigned long long)((uint64_t)(m / kTileRows) * (uint64_t)(n / kTileCols)),
               (unsigned long long)cp_jackpot_scale_factor());
        fflush(stdout);
    }

    auto launch_tiles = [](const Launch& l) {
        return (uint64_t)(l.rows / kTileRows) * (uint64_t)(l.cols / kTileCols);
    };
    auto check = [&](int s) {
        const double t = cp_now_sec();
        const Launch& l = launches[s];
        Hit h = check_launch(l, g_buf.xr + (size_t)(s % kRecSlots) * g_buf.xr_words, a_key8,
                             bound);
        if(h.found && verify_hit(h, h_A_sig, a_seed, pairs_a.data(), a_key8, bound) != 0)
            h.found = 0;
        tiles_done += launch_tiles(l);
        check_sec += cp_now_sec() - t;
        return h;
    };

    /* The DSP runs the launches itself (pearlx scan_run), generating each row panel's noisy
     * A at its start. Default: it waits only when the record slot it is about to reuse is
     * not checked yet; the host follows through the control block, checking each launch,
     * and sets its stop word on a hit or a new job. --fused-jackpot: the DSP checks each
     * launch itself and stops at the first hit; the host only verifies that hit. One call
     * covers whole row panels: all of them with constant-64, else at most kSegmentBytes of
     * signal A; the DSP thread makes the calls back to back. */
    struct Segment {
        int row0, rows, s0, launches;
    };
    std::vector<Segment> segments;
    const int per_panel = launches[0].launches_in_panel;
    const int seg_panels = g_const64
        ? panels : std::max(1, (int)(kSegmentBytes / ((size_t)g_buf.rows * K_DIM)));
    for(int p = 0; p < panels; p += seg_panels){
        const int np = std::min(seg_panels, panels - p);
        const int row0 = p * g_buf.rows;
        int rows = 0;
        for(int q = p; q < p + np; q++) rows += panel_rows[q];
        segments.push_back({row0, rows, p * per_panel, np * per_panel});
    }

    struct Run {
        std::atomic<bool> stop{false};
        std::atomic<bool> done{false};
        int err = 0;
        uint64_t dsp_us = 0, wait_us = 0;
    } run;
    uint32_t key_bound[16];   /* jackpot mode: the attempt's key, then the bound */
    memcpy(key_bound, a_key8, 32);
    memcpy(key_bound + 8, bound, 32);
    const uint32_t epoch = ++g_buf.epoch;
    ctl_store(CP_PEARLX_CTL_CHECKED, 0);
    ctl_store(CP_PEARLX_CTL_STOP, 0);
    ctl_store(CP_PEARLX_CTL_EPOCH, epoch);

    g_dsp->start([&]() {
        for(const Segment& g : segments){
            if(run.stop.load()) break;
            uint64_t dsp_us = 0, wait_us = 0;
            int done = 0;
            const int err = cp_pearlx_scan_run(
                g_px, g_const64 ? nullptr : h_A_sig + (size_t)g.row0 * K_DIM, g.row0, g.rows,
                K_DIM, g_buf.rows, g_buf.cols, g.s0, kRecSlots, 0, a_seed_label, pairs_a.data(),
                g_fused_jackpot ? key_bound : nullptr, g_buf.ctl, g_buf.xr,
                kRecSlots * g_buf.xr_words, &dsp_us, &wait_us, &done);
            run.dsp_us += dsp_us;
            run.wait_us += wait_us;
            if(err){
                run.err = err;
                break;
            }
            if(done < g.launches) break;   /* stopped */
            if(ctl_load(CP_PEARLX_CTL_STATE) == CP_PEARLX_STATE_HIT) break;
        }
        run.done.store(true);
    });
    /* Launches the DSP has finished in this attempt (0 until it has seen this epoch). */
    auto finished = [&]() {
        return ctl_load(CP_PEARLX_CTL_EPOCH_ACK) == epoch ? (int)ctl_load(CP_PEARLX_CTL_LAUNCHED)
                                                          : 0;
    };

    auto report_progress = [&](int done_launches) {
        const double now = cp_now_sec();
        if(now - last_report < 5.0) return;
        char mac_buf[32];
        cp_pp_fmt_mac_rate(cp_pp_mac_rate_from_tiles(tiles_done, now - scan_t0), mac_buf,
                           sizeof(mac_buf));
        printf("[hexagon] plain_proof progress: launch %d/%d (%.1f%%) %s\n", done_launches,
               S, 100.0 * done_launches / S, mac_buf);
        fflush(stdout);
        last_report = now;
    };
    auto count_tiles = [&](int done_launches) {
        tiles_done = 0;
        for(int s = 0; s < done_launches && s < S; s++)
            tiles_done += launch_tiles(launches[s]);
    };

    if(g_fused_jackpot){
        while(!run.done.load() && !cp_job_should_cancel()){
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            count_tiles(finished());
            report_progress(finished());
        }
        wait_sec = cp_now_sec() - scan_t0;
    } else
    for(int s = 0; s < S; s++){
        const double t = cp_now_sec();
        bool cancelled = false;
        while(finished() <= s && !run.done.load()){
            if(cp_job_should_cancel()){
                cancelled = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
        wait_sec += cp_now_sec() - t;
        if(cancelled)
            break;
        if(finished() <= s){
            if(run.err){
                fprintf(stderr, "[hexagon] pearlx scan_run failed (0x%x)\n", run.err);
                rc = -2;
            }
            break;
        }
        hit = check(s);
        ctl_store(CP_PEARLX_CTL_CHECKED, (uint32_t)(s + 1));
        if(hit.found || cp_job_should_cancel())
            break;
        report_progress(s + 1);
    }
    /* Stops the DSP mid-launch after a hit or a cancel; after the last launch a no-op. */
    run.stop.store(true);
    ctl_store(CP_PEARLX_CTL_STOP, 1);
    g_dsp->wait();
    if(g_fused_jackpot){
        const int done_launches = finished();
        count_tiles(done_launches);
        if(run.err){
            fprintf(stderr, "[hexagon] pearlx scan_run failed (0x%x)\n", run.err);
            rc = -2;
        } else if(ctl_load(CP_PEARLX_CTL_EPOCH_ACK) == epoch &&
                  ctl_load(CP_PEARLX_CTL_STATE) == CP_PEARLX_STATE_HIT){
            /* The DSP's hit, recomputed on the host before it can become a share. */
            const double t = cp_now_sec();
            hit.found = 1;
            hit.t_rows = (int)ctl_load(CP_PEARLX_CTL_HIT_ROW);
            hit.t_cols = (int)ctl_load(CP_PEARLX_CTL_HIT_COL);
            for(int ms = 0; ms < kMilestones; ms++)
                hit.xor_words[ms] = ctl_load(CP_PEARLX_CTL_HIT_XOR + ms);
            if(verify_hit(hit, h_A_sig, a_seed, pairs_a.data(), a_key8, bound) != 0)
                hit.found = 0;
            check_sec += cp_now_sec() - t;
        }
    }

    const double scan_sec = cp_now_sec() - scan_t0;
    if(out_tiles_scanned) *out_tiles_scanned = tiles_done;
    cp_log_attempt_timing("hexagon", prep_sec, scan_sec, tiles_done, 0.0);
    printf("[hexagon] scan %.3fs: DSP busy %.3fs, waited for the host %.3fs; host %s "
           "%.3fs, waiting for the DSP %.3fs; hash_a %.3fs (%zu of %zu chunks)\n", scan_sec,
           run.dsp_us / 1e6, run.wait_us / 1e6, g_fused_jackpot ? "hit check" : "jackpot",
           check_sec, wait_sec, hash_sec, rehashed, (size_t)a_rows * K_DIM / 1024);
    fflush(stdout);
    if(rc != 0)
        return rc;
    if(hit.found){
        printf("[hexagon] plain_proof SHARE t_rows=%d t_cols=%d (host recompute matches DSP)\n",
               hit.t_rows, hit.t_cols);
        fflush(stdout);
        if(out_t_rows) *out_t_rows = hit.t_rows;
        if(out_t_cols) *out_t_cols = hit.t_cols;
        return 1;
    }
    if(cp_job_should_cancel())
        return -1;
    return 0;
}
