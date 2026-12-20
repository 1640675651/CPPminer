#include "cp_cpu_worker.h"

#include "cp_config.h"
#include "cp_cpu_affinity.h"
#include "cp_jackpot.hpp"
#include "cp_state.h"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_util.h"
#include "gemm/case33_gemm_xor.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct ZeroBCache {
    uint8_t job_key[32]{};
    int m = 0;
    int n = 0;
    int ready = 0;
    int salted = 0;
    uint8_t b_noise_seed[32]{};
    std::vector<int8_t> B_noisy;
} g_zero_b;

/* Constant-64 signal (default): signal A is 64 in rows 0..m-1 plus one random entropy row m that
 * the GEMM never scans, and signal B^T is all 64, so the commitment covers m + 1 rows. Operands
 * are then 64 + noise in [1, 127], which the u8s8 kernels take as is (RawU8S8: no +128 offset on
 * A, no 128 * sum(B) compensation). CP_CPU_ZERO_B=1: the older zero-B signal (zero B^T, zero A
 * except one random row per nonce, FastU8S8 with compensation). */
static int const64_enabled(void)
{
    static int on = -1;
    if(on < 0){
        const char* v = getenv("CP_CPU_ZERO_B");
        on = !(v && v[0] == '1');
    }
    return on;
}

/* Single copies: A scan buf; a_pre_/b_pre_ only in separate prepack mode. */
static std::vector<int8_t> g_A_noisy;
static Case33GemmXor g_gemm;
static Case33Isa g_isa_pref = Case33Isa::Auto;
static Case33SseTile g_sse_tile = Case33SseTile::R4C8;
static CpPrepackMode g_prepack_mode = CP_PREPACK_FUSED;

/* Signal A: the buffer the incremental keyed Merkle hash was built over (each nonce rewrites one
 * row of it) and that hash. */
static const int8_t* g_a_sig_hashed = NULL;
static int g_a_sig_m = 0;
static PearlMatrixHash* g_a_hash = NULL;

/* CP_CPU_PREP_ROWPOKE=0: regenerate and rehash the whole signal A every nonce instead of
 * replacing one random row and rehashing its chunks (same scheme as the GPU backends). */
static int prep_rowpoke_enabled(void)
{
    static int on = -1;
    if(on < 0){
        const char* v = getenv("CP_CPU_PREP_ROWPOKE");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* CP_CPU_PREP_CHECK=1: compare the incremental commitment with a full rehash every nonce. */
static int prep_check_enabled(void)
{
    static int on = -1;
    if(on < 0){
        const char* v = getenv("CP_CPU_PREP_CHECK");
        on = v && v[0] == '1';
    }
    return on;
}

static void apply_prepack_mode_to_gemm(void)
{
    switch(g_prepack_mode){
    case CP_PREPACK_REUSE:
        g_gemm.set_prepack_mode(Case33PrepackMode::ReuseScanBuf);
        break;
    case CP_PREPACK_FUSED:
        g_gemm.set_prepack_mode(Case33PrepackMode::Fused);
        break;
    default:
        g_gemm.set_prepack_mode(Case33PrepackMode::Separate);
        break;
    }
}

static void apply_simd_to_gemm(void)
{
    g_gemm.set_isa(g_isa_pref);
    g_gemm.set_sse_tile(g_sse_tile);
}

static const char* simd_isa_label(Case33Isa isa, Case33SseTile tile)
{
    (void)tile;
    switch(isa){
    case Case33Isa::Avx512Vnni: return "AVX512-VNNI";
    case Case33Isa::Avx512Bw: return "AVX512-BW";
    case Case33Isa::AvxVnniInt8: return "AVX-VNNI-INT8";
    case Case33Isa::AvxVnni: return "AVX-VNNI";
    case Case33Isa::Avx2: return "AVX2";
    case Case33Isa::Sse: return "SSSE3";
    case Case33Isa::I8mm: return "I8MM";
    case Case33Isa::DotProd: return "DotProd";
    case Case33Isa::Neon: return "NEON";
    case Case33Isa::Scalar: return "scalar";
    case Case33Isa::Auto:
    default: return "auto";
    }
}

static const char* prepack_mode_name(CpPrepackMode mode)
{
    switch(mode){
    case CP_PREPACK_REUSE: return "reuse";
    case CP_PREPACK_FUSED: return "fused";
    default: return "separate";
    }
}

static int zero_b_cache_matches(const uint8_t job_key[32], int m, int n)
{
    return g_zero_b.ready && g_zero_b.m == m && g_zero_b.n == n
        && memcmp(g_zero_b.job_key, job_key, 32) == 0;
}

static int zero_b_prepare_job(const uint8_t job_key[32], int m, int n)
{
    const int log_step = (m >= 65536 || n >= 65536) ? 1 : 0;
    double t0 = 0.0, t_step = 0.0;
    if(log_step) t0 = cp_now_sec();

    const size_t szB = (size_t)n * (size_t)K_DIM;
    g_zero_b.B_noisy.resize(szB);
    memcpy(g_zero_b.job_key, job_key, 32);
    g_zero_b.m = m;
    g_zero_b.n = n;

    /* Constant-64 B^T is never materialized: the commitment hashes it as a constant stream, the
     * B prep adds 64 to the noise, and the proof builds its sub-roots the same way. */
    const int c64 = const64_enabled();

    g_gemm.reset();
    g_gemm.set_int8_mode(c64 ? Case32Int8Mode::RawU8S8 : Case32Int8Mode::FastU8S8);
    g_gemm.set_b_signal_fill(c64 ? 64 : 0);
    apply_prepack_mode_to_gemm();
    apply_simd_to_gemm();

    if(log_step) t_step = cp_now_sec();
    if(c64)
        pearl_b_noise_seed_from_const_bt(job_key, 64, n, K_DIM, g_zero_b.salted,
                                         g_zero_b.b_noise_seed);
    else
        pearl_b_noise_seed_from_bt(job_key, NULL, n, K_DIM, g_zero_b.salted, g_zero_b.b_noise_seed);
    if(log_step){
        printf("[gen]   %s b_noise_seed done in %.1fs\n", c64 ? "constant-64" : "zero-B",
               cp_now_sec() - t_step);
        fflush(stdout);
    }

    if(g_prepack_mode == CP_PREPACK_FUSED){
        if(!g_gemm.prepare_job_b(m, n, K_DIM, &g_zero_b.B_noisy, NULL,
                                g_zero_b.b_noise_seed, R_RANK)){
            g_zero_b.ready = 0;
            fprintf(stderr, "[cpu] prepare_job_b (fused) failed\n");
            return -2;
        }
    } else {
        if(pearl_build_noisy_b(n, K_DIM, R_RANK, g_zero_b.b_noise_seed,
                              NULL, g_zero_b.B_noisy.data()) != 0){
            g_zero_b.ready = 0;
            return cp_job_should_cancel() ? -1 : -2;
        }
        if(c64){
            /* signal 64 + noise in [-63, 63]: stays in [1, 127] */
            int8_t* b = g_zero_b.B_noisy.data();
            const long long nb = (long long)szB;
            long long i;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(i = 0; i < nb; i++) b[i] = (int8_t)(b[i] + 64);
        }

        if(!g_gemm.prepare_job_b(m, n, K_DIM, &g_zero_b.B_noisy, NULL, NULL, R_RANK)){
            g_zero_b.ready = 0;
            fprintf(stderr, "[cpu] prepare_job_b failed\n");
            return -2;
        }
    }

    if(log_step){
        printf("[gen]   %s job setup done in %.1fs\n", c64 ? "constant-64" : "zero-B",
               cp_now_sec() - t0);
        fflush(stdout);
    }

    g_zero_b.ready = 1;
    return 0;
}

static int zero_b_prepare_attempt(
    const uint8_t* ab_seed, int ab_seed_len,
    const uint8_t job_key[32],
    int m, int n,
    int8_t* h_A_sig,
    uint8_t a_key_out[32])
{
    (void)ab_seed;
    (void)ab_seed_len;
    if(!h_A_sig){
        fprintf(stderr, "[cpu] mining requires h_Ap_global (A_sig buffer)\n");
        return -2;
    }

    if(!zero_b_cache_matches(job_key, m, n)){
        if(zero_b_prepare_job(job_key, m, n) != 0)
            return -1;
    }

    /* Constant-64: the commitment and the proof cover the entropy row m too; the GEMM scans m. */
    const int c64 = const64_enabled();
    const int rows = c64 ? m + 1 : m;
    const size_t szA = (size_t)rows * (size_t)K_DIM;
    g_A_noisy.resize((size_t)m * (size_t)K_DIM);

    uint8_t a_rng[32];
    if(cp_random_bytes(a_rng, sizeof(a_rng)) != 0){
        fprintf(stderr, "[cpu] CSPRNG failed for random A\n");
        return -2;
    }

    /* Only one random row changes per nonce: the values the full generator gives that row for
     * this nonce's seed. Zero-B: a random row of the m, the rest keeps earlier nonces' rows (zero
     * from launch until written). Constant-64: the entropy row m; rows 0..m-1 are set to 64 when
     * the buffer is new to this hash state and never change after that. */
    const int log_step = (m >= 65536) ? 1 : 0;
    const double t_sig = cp_now_sec();
    const int rowpoke = prep_rowpoke_enabled();
    const int incremental = rowpoke && g_a_sig_hashed == h_A_sig && g_a_sig_m == m;
    int row = -1;
    g_a_sig_hashed = NULL;
    if(c64){
        if(!incremental) memset(h_A_sig, 64, (size_t)m * K_DIM);
        int r = -1;
        if(pearl_fill_random_a_row(a_rng, (int)sizeof(a_rng), 1, K_DIM,
                                   h_A_sig + (size_t)m * K_DIM, &r) != 0)
            return -1;
        row = m;
    } else if(rowpoke ? pearl_fill_random_a_row(a_rng, (int)sizeof(a_rng), m, K_DIM, h_A_sig, &row) != 0
                      : pearl_generate_random_a(a_rng, (int)sizeof(a_rng), m, K_DIM, h_A_sig) != 0)
        return -1;
    g_a_sig_hashed = h_A_sig;
    g_a_sig_m = m;

    /* Commitment: only the row's chunks and their tree ancestors are hashed again; the first
     * nonce, a regenerated A, a new job key or another buffer hashes everything. */
    if(!g_a_hash) g_a_hash = pearl_matrix_hash_create();
    if(!incremental) pearl_matrix_hash_invalidate(g_a_hash);
    std::vector<uint64_t> dirty;
    if(incremental){
        const uint64_t base = (uint64_t)row * K_DIM;
        for(uint64_t off = 0; off < (uint64_t)K_DIM; off += 1024)
            dirty.push_back(base + off);
        dirty.push_back(base + K_DIM - 1);
    }
    uint8_t hash_a[32];
    size_t rehashed = 0;
    if(pearl_matrix_hash_digest(g_a_hash, h_A_sig, szA, job_key, dirty.data(), dirty.size(),
                                hash_a, &rehashed) != 0){
        fprintf(stderr, "[cpu] incremental hash of signal A failed; hashing it all\n");
        pearl_matrix_hash_invalidate(g_a_hash);
        pearl_keyed_digest_int8(h_A_sig, szA, job_key, hash_a);
        rehashed = szA / 1024;
    }
    if(prep_check_enabled()){
        uint8_t full[32];
        pearl_keyed_digest_int8(h_A_sig, szA, job_key, full);
        const int same = memcmp(full, hash_a, 32) == 0;
        printf("[cpu] commitment check (row %d): incremental %s the full hash\n", row,
               same ? "matches" : "DIFFERS FROM");
        if(!same){
            pearl_matrix_hash_invalidate(g_a_hash);
            memcpy(hash_a, full, 32);
        }
    }
    if(log_step){
        if(row >= 0)
            printf("[gen]   random A row %d + commitment (%zu chunks) %.3fs\n", row, rehashed,
                   cp_now_sec() - t_sig);
        else
            printf("[gen]   random A + commitment (%zu chunks) %.1fs\n", rehashed, cp_now_sec() - t_sig);
        fflush(stdout);
    }
    pearl_a_noise_seed_from_hash(g_zero_b.b_noise_seed, hash_a, (uint32_t)rows, g_zero_b.salted,
                                 a_key_out);

    if(g_prepack_mode == CP_PREPACK_FUSED){
        if(!g_gemm.prepare_attempt_a(&g_A_noisy, h_A_sig, a_key_out, R_RANK)){
            fprintf(stderr, "[cpu] prepare_attempt_a (fused) failed\n");
            return -2;
        }
    } else {
        if(pearl_build_noisy_a(m, K_DIM, R_RANK, a_key_out,
                               h_A_sig, g_A_noisy.data()) != 0){
            return cp_job_should_cancel() ? -1 : -2;
        }

        if(!g_gemm.prepare_attempt_a(&g_A_noisy, NULL, NULL, R_RANK)){
            fprintf(stderr, "[cpu] prepare_attempt_a failed\n");
            return -2;
        }
    }

    return 0;
}

} /* namespace */

extern "C" int cp_cpu_worker_handles_matrix_prep(void)
{
    return 1;
}

extern "C" void cp_cpu_worker_begin_job(const uint8_t job_key[32], int m, int n,
                                        uint32_t cert_version)
{
    g_zero_b.ready = 0;
    g_zero_b.salted = (cert_version >= 3) ? 1 : 0;
    if(zero_b_prepare_job(job_key, m, n) == 0){
        const char* b_desc = "noisy B + b_pre";
        if(g_prepack_mode == CP_PREPACK_FUSED || g_prepack_mode == CP_PREPACK_REUSE)
            b_desc = "B scan buf";
        if(const64_enabled())
            printf("[cpu] constant-64: cached %s for job (signal A, B^T = 64, entropy row %d, "
                   "raw u8s8, prepack=%s, salted=%d)\n",
                   b_desc, m, prepack_mode_name(g_prepack_mode), g_zero_b.salted);
        else
            printf("[cpu] zero-B: cached %s for job (signal B^T = 0, prepack=%s, salted=%d)\n",
                   b_desc, prepack_mode_name(g_prepack_mode), g_zero_b.salted);
        fflush(stdout);
    }
}

extern "C" void cp_cpu_worker_set_prepack_mode(CpPrepackMode mode)
{
    if(mode < CP_PREPACK_SEPARATE || mode > CP_PREPACK_FUSED)
        mode = CP_PREPACK_SEPARATE;
    g_prepack_mode = mode;
    apply_prepack_mode_to_gemm();
}

extern "C" void cp_cpu_worker_set_inplace_prepack(int on)
{
    cp_cpu_worker_set_prepack_mode(on ? CP_PREPACK_REUSE : CP_PREPACK_SEPARATE);
}

extern "C" int cp_cpu_worker_set_simd_isa(CpSimdIsa isa)
{
    switch(isa){
    case CP_SIMD_AVX512VNNI:
        g_isa_pref = Case33Isa::Avx512Vnni;
        break;
    case CP_SIMD_AVXVNNIINT8:
        g_isa_pref = Case33Isa::AvxVnniInt8;
        break;
    case CP_SIMD_AVXVNNI:
        g_isa_pref = Case33Isa::AvxVnni;
        break;
    case CP_SIMD_AVX512BW:
        g_isa_pref = Case33Isa::Avx512Bw;
        break;
    case CP_SIMD_AVX2:
        g_isa_pref = Case33Isa::Avx2;
        break;
    case CP_SIMD_SSE:
        g_isa_pref = Case33Isa::Sse;
        break;
    case CP_SIMD_SCALAR:
        g_isa_pref = Case33Isa::Scalar;
        break;
    case CP_SIMD_NEON:
        g_isa_pref = Case33Isa::Neon;
        break;
    case CP_SIMD_DOTPROD:
        g_isa_pref = Case33Isa::DotProd;
        break;
    case CP_SIMD_I8MM:
        g_isa_pref = Case33Isa::I8mm;
        break;
    case CP_SIMD_AUTO:
    case CP_SIMD_HYBRID: /* quantus-only split; the GEMM path has no hybrid mode */
    default:
        g_isa_pref = Case33Isa::Auto;
        break;
    }
    g_sse_tile = Case33SseTile::R4C8;
    apply_simd_to_gemm();
    if(!g_gemm.resolve_runtime_isa()) {
        fprintf(stderr, "[cpu] %s\n", g_gemm.simd_error());
        return -1;
    }
    return 0;
}

extern "C" void cp_cpu_worker_init(void)
{
    g_gemm.set_int8_mode(const64_enabled() ? Case32Int8Mode::RawU8S8 : Case32Int8Mode::FastU8S8);
    apply_prepack_mode_to_gemm();
    apply_simd_to_gemm();
    if(!g_gemm.resolve_runtime_isa()) {
        fprintf(stderr, "[cpu] %s\n", g_gemm.simd_error());
        return;
    }
    /* Topology first (thread count depends on it), then the team size, then the
     * pins; the bind pass sizes the pool it pins from the team size set here. */
    const int affinity_ok = (cp_cpu_affinity_init() == 0);
#ifdef _OPENMP
    {
        /* --threads N wins; otherwise respect an explicit OMP_NUM_THREADS; else
         * one thread per logical CPU the process may use. Threads fill physical
         * cores first, so --threads <= cores keeps one thread per core. Measured
         * on a Zen4 8C/16T at 8192^2: AVX2 is indifferent to SMT (~875 GMAC/s
         * either way), AVX512-VNNI gains ~30% (1.2 -> 1.6 TMAC/s) from the second
         * thread hiding dpbusd and load latency. If the topology is unknown keep
         * the runtime default. */
        int n = g_cpu_threads;
        const char* env_threads = getenv("OMP_NUM_THREADS");
        if(n <= 0 && !(env_threads && *env_threads))
            n = cp_cpu_affinity_logical_cpus();
        if(n > 0)
            omp_set_num_threads(n);
    }
#endif
    if(affinity_ok)
        cp_cpu_affinity_bind_openmp_pool();
    printf("[cpu] affinity: %s\n", cp_cpu_affinity_summary());
    printf("[cpu] fused GEMM+XOR worker (contiguous %dx%d hash tiles, %s)\n",
           Case33GemmXor::kTileRows, Case33GemmXor::kTileCols,
           const64_enabled() ? "constant-64 signal, raw u8s8" : "zero-B");
    printf("[cpu] SIMD ISA: %s\n", simd_isa_label(g_gemm.isa_used(), g_gemm.sse_tile()));
    printf("[cpu] prepack mode: %s\n", prepack_mode_name(g_prepack_mode));
    fflush(stdout);
}

extern "C" int cp_cpu_worker_proof_rows(int m)
{
    return const64_enabled() ? m + 1 : m;
}

extern "C" int cp_cpu_worker_signal_bt_fill(void)
{
    return const64_enabled() ? 64 : 0;
}

extern "C" void cp_cpu_worker_shutdown(void)
{
    g_zero_b.ready = 0;
    g_zero_b.B_noisy.clear();
    g_A_noisy.clear();
    g_gemm.reset();
    pearl_matrix_hash_free(g_a_hash);
    g_a_hash = NULL;
    g_a_sig_hashed = NULL;
}

extern "C" int cp_cpu_worker_mine_attempt(
    const uint8_t* ab_seed, int ab_seed_len,
    const uint8_t job_key[32],
    const uint32_t pool_tgt[8],
    int m, int n,
    int cpu_matrices,
    const int8_t* h_A_noisy, const int8_t* h_B_noisy,
    const uint8_t* a_key,
    int8_t* h_A_sig, int8_t* h_Bt_sig,
    int* out_t_rows, int* out_t_cols,
    uint64_t* out_tiles_scanned)
{
    (void)cpu_matrices;
    (void)h_Bt_sig;

    const double attempt_t0 = cp_now_sec();

    if(out_tiles_scanned) *out_tiles_scanned = 0;
    if(out_t_rows) *out_t_rows = -1;
    if(out_t_cols) *out_t_cols = -1;

    uint8_t a_key_local[32];
    const uint8_t* scan_key = a_key;

    if(!h_A_noisy || !h_B_noisy || !scan_key){
        if(!h_A_sig){
            fprintf(stderr, "[cpu] mine_attempt requires h_Ap_global\n");
            return -2;
        }
        if(zero_b_prepare_attempt(ab_seed, ab_seed_len, job_key, m, n,
                                  h_A_sig, a_key_local) != 0){
            return -1;
        }
        scan_key = a_key_local;
    } else {
        g_gemm.reset();
        g_gemm.set_int8_mode(Case32Int8Mode::FastU8S8);
        apply_prepack_mode_to_gemm();
        if(!g_gemm.init(m, n, K_DIM, h_A_noisy, h_B_noisy)){
            fprintf(stderr, "[cpu] GEMM init failed (host matrices)\n");
            return -1;
        }
    }

    if(m % Case33GemmXor::kMacroM != 0 || n % Case33GemmXor::kMacroN != 0){
        fprintf(stderr, "[cpu] m,n must be multiples of %dx%d (got %dx%d)\n",
                Case33GemmXor::kMacroM, Case33GemmXor::kMacroN, m, n);
        return -1;
    }

    if(!g_gemm.available()){
        fprintf(stderr, "[cpu] GEMM not ready (backend=%s)\n", g_gemm.backend());
        return -1;
    }

    uint32_t bound[8];
    cp_scale_jackpot_target(pool_tgt, bound);
    uint32_t a_key8[8];
    memcpy(a_key8, scan_key, 32);

    const int row_parts = cp_pp_num_row_parts(m, 1);
    const int col_parts = cp_pp_num_col_parts(n, 1);
    const int total_tiles = row_parts * col_parts;
    const double prep_sec = cp_now_sec() - attempt_t0;
    const double scan_t0 = cp_now_sec();

    /* The scan setup is the same for every attempt: log it once. */
    static bool scan_logged = false;
    if(!scan_logged){
        scan_logged = true;
        printf("[cpu] plain_proof scan %dx%d hash tiles, difficulty scaled by %llu\n",
               row_parts, col_parts, (unsigned long long)cp_jackpot_scale_factor());
        printf("[cpu] GEMM %s\n", g_gemm.backend());
        fflush(stdout);
    }

    std::atomic<int> found{0};
    std::atomic<uint64_t> tiles{0};
    std::atomic<int> hit_rows{-1};
    std::atomic<int> hit_cols{-1};
    std::atomic<bool> scan_done{false};
    std::mutex progress_mu;
    std::condition_variable progress_cv;
    constexpr auto kProgressInterval = std::chrono::seconds(2);

    std::thread progress_thread([&]() {
        cp_cpu_affinity_release_thread();
        uint64_t last_tiles = 0;
        double last_report = scan_t0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(progress_mu);
                if (progress_cv.wait_for(lock, kProgressInterval, [&] {
                        return scan_done.load(std::memory_order_relaxed);
                    })) {
                    break;
                }
            }
            if (found.load(std::memory_order_relaxed)) {
                break;
            }

            const uint64_t cur = tiles.load(std::memory_order_relaxed);
            const double now = cp_now_sec();
            if (cur == last_tiles && now - last_report < 1.0) {
                continue;
            }
            if (now - last_report < 1.0 && cur - last_tiles < 4096) {
                continue;
            }

            double scan_sec = now - scan_t0;
            if (scan_sec < 1e-9) {
                scan_sec = 1e-9;
            }
            int row_done = col_parts > 0
                ? (int)((cur + (uint64_t)col_parts - 1) / (uint64_t)col_parts)
                : 0;
            if (row_done > row_parts) {
                row_done = row_parts;
            }

            char mac_buf[32];
            cp_pp_fmt_mac_rate(cp_pp_mac_rate_from_tiles(cur, scan_sec),
                               mac_buf, sizeof(mac_buf));
            printf("[cpu] plain_proof progress: row parts %d/%d tiles %llu/%d (%.1f%%) %s\n",
                   row_done, row_parts,
                   (unsigned long long)cur, total_tiles,
                   total_tiles > 0 ? 100.0 * (double)cur / (double)total_tiles : 0.0,
                   mac_buf);
            fflush(stdout);
            last_tiles = cur;
            last_report = now;
        }
    });

    const bool ok = g_gemm.scan_tiles(
        [&](const uint32_t* milestone_xor, int t_rows, int t_cols) -> bool {
            tiles.fetch_add(1, std::memory_order_relaxed);
            if(found.load(std::memory_order_relaxed)) return false;
            if(cp_jackpot::tile_beats_target(milestone_xor, Case33GemmXor::kNumMilestones,
                                             a_key8, bound)){
                int expected = 0;
                if(found.compare_exchange_strong(expected, 1)){
                    hit_rows.store(t_rows, std::memory_order_relaxed);
                    hit_cols.store(t_cols, std::memory_order_relaxed);
                }
                return false;
            }
            return true;
        },
        []() -> bool { return cp_job_should_cancel() != 0; });

    const double scan_sec = cp_now_sec() - scan_t0;
    {
        std::lock_guard<std::mutex> lock(progress_mu);
        scan_done.store(true, std::memory_order_relaxed);
    }
    progress_cv.notify_all();
    if (progress_thread.joinable()) {
        progress_thread.join();
    }

    const uint64_t tiles_done = tiles.load();
    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles_done;
    }

    if(cp_job_should_cancel()){
        cp_log_attempt_timing("cpu", prep_sec, scan_sec, tiles_done, 0.0);
        return -1;
    }
    if(!ok && found.load() == 0){
        cp_log_attempt_timing("cpu", prep_sec, scan_sec, tiles_done, 0.0);
        return -1;
    }

    if(found.load()){
        const int tr = hit_rows.load();
        const int tc = hit_cols.load();
        printf("[cpu] plain_proof SHARE t_rows=%d t_cols=%d\n", tr, tc);
        fflush(stdout);
        if(out_t_rows) *out_t_rows = tr;
        if(out_t_cols) *out_t_cols = tc;
        cp_log_attempt_timing("cpu", prep_sec, scan_sec, tiles_done, 0.0);
        return 1;
    }

    cp_log_attempt_timing("cpu", prep_sec, scan_sec, tiles_done, 0.0);
    return 0;
}

/* ---- proxy worker: scan an assignment given by a remote host ---- */
namespace {
struct RemoteJob {
    uint8_t b_noise[32]{};
    int m = 0;
    int n = 0;
    int const64 = 0;
    int ready = 0;
    std::vector<int8_t> sig; /* sparse1: all-zero signal A except one row; const64: all 64 */
    int sig_row = -1;
    int sig_const64 = 0;
    std::vector<int8_t> bt64; /* const64: signal B^T, all 64 */
} g_remote;
} /* namespace */

extern "C" int cp_cpu_worker_scan_remote(int const64, int m, int n, const uint8_t seed8[8],
                                         const uint8_t a_noise[32], const uint8_t b_noise[32],
                                         const uint32_t bound_le[8], uint32_t first,
                                         uint32_t count, uint32_t* hits, int max_hits,
                                         int* n_hits, int (*stop)(void*), void* stop_ctx)
{
    if(n_hits) *n_hits = 0;
    const int c64 = const64 ? 1 : 0;
    if(m <= 0 || n <= 0 || m % 16 != 0 || n % 16 != 0 || (!c64 && !seed8))
        return -3;
    const int cols16 = n / 16;
    const uint64_t total = (uint64_t)(m / 16) * (uint64_t)cols16;
    if((uint64_t)first + count > total || count == 0)
        return -3;
    /* The GEMM works in 128x128 macro blocks. Noise depends only on the row or column index and the
     * signal row only on m, so a padded M x N scan computes the same values for every real tile;
     * tiles in the padding are ignored. */
    const int mp = (m + Case33GemmXor::kMacroM - 1) / Case33GemmXor::kMacroM * Case33GemmXor::kMacroM;
    const int np = (n + Case33GemmXor::kMacroN - 1) / Case33GemmXor::kMacroN * Case33GemmXor::kMacroN;

    /* Noisy B: once per (profile, b_noise, m, n). */
    if(!(g_remote.ready && g_remote.m == mp && g_remote.n == np && g_remote.const64 == c64 &&
         memcmp(g_remote.b_noise, b_noise, 32) == 0)){
        g_zero_b.ready = 0; /* the local mining cache no longer matches the GEMM's B */
        g_remote.ready = 0;
        g_gemm.reset();
        /* const64 operands are 64 + noise in [1, 127] on both sides: A is a valid u8 as is, so
         * the u8s8 kernels run without the +128 offset and its compensation (RawU8S8). The
         * offset path would be wrong here: (A + 128) x B can saturate vpmaddubsw's 16-bit pair
         * sums. CP_PROXY_C64_EXACT=1 uses exact s8s8 instead (A/B checks). */
        static const bool c64_exact = [] {
            const char* e = getenv("CP_PROXY_C64_EXACT");
            return e && atoi(e) != 0;
        }();
        g_gemm.set_int8_mode(!c64 ? Case32Int8Mode::FastU8S8
                                  : c64_exact ? Case32Int8Mode::ExactS8S8 : Case32Int8Mode::RawU8S8);
        g_gemm.set_b_signal_fill(0); /* the remote B^T signal is passed as a buffer */
        apply_prepack_mode_to_gemm();
        apply_simd_to_gemm();
        const int8_t* bt_sig = NULL;
        if(c64){
            g_remote.bt64.assign((size_t)np * (size_t)K_DIM, 64);
            bt_sig = g_remote.bt64.data();
        } else {
            std::vector<int8_t>().swap(g_remote.bt64);
        }
        g_zero_b.B_noisy.resize((size_t)np * (size_t)K_DIM);
        if(g_prepack_mode == CP_PREPACK_FUSED){
            if(!g_gemm.prepare_job_b(mp, np, K_DIM, &g_zero_b.B_noisy, bt_sig, b_noise, R_RANK))
                return -2;
        } else {
            if(pearl_build_noisy_b(np, K_DIM, R_RANK, b_noise, bt_sig, g_zero_b.B_noisy.data()) != 0)
                return -2;
            if(!g_gemm.prepare_job_b(mp, np, K_DIM, &g_zero_b.B_noisy, NULL, NULL, R_RANK))
                return -2;
        }
        memcpy(g_remote.b_noise, b_noise, 32);
        g_remote.m = mp;
        g_remote.n = np;
        g_remote.const64 = c64;
        g_remote.ready = 1;
    }

    /* Signal A. sparse1: zero, then this attempt's row. const64: 64 everywhere for every attempt
     * (only a_noise changes; the host's dummy row lies past the scanned rows). */
    const size_t szA = (size_t)mp * (size_t)K_DIM;
    if(g_remote.sig.size() != szA || g_remote.sig_const64 != c64){
        g_remote.sig.assign(szA, c64 ? 64 : 0);
        g_remote.sig_row = -1;
        g_remote.sig_const64 = c64;
    } else if(!c64 && g_remote.sig_row >= 0){
        memset(g_remote.sig.data() + (size_t)g_remote.sig_row * K_DIM, 0, K_DIM);
    }
    if(!c64){
        int row = -1;
        if(pearl_fill_random_a_row(seed8, 8, m, K_DIM, g_remote.sig.data(), &row) != 0)
            return -2;
        g_remote.sig_row = row;
    }
    g_a_sig_hashed = NULL; /* the local mining path rehashes its own buffer from scratch */
    g_A_noisy.resize(szA);
    if(g_prepack_mode == CP_PREPACK_FUSED){
        if(!g_gemm.prepare_attempt_a(&g_A_noisy, g_remote.sig.data(), a_noise, R_RANK))
            return -2;
    } else {
        if(pearl_build_noisy_a(mp, K_DIM, R_RANK, a_noise, g_remote.sig.data(), g_A_noisy.data()) != 0)
            return -2;
        if(!g_gemm.prepare_attempt_a(&g_A_noisy, NULL, NULL, R_RANK))
            return -2;
    }
    if(!g_gemm.available())
        return -2;

    uint32_t a_key8[8];
    memcpy(a_key8, a_noise, 32);
    std::mutex hit_mu;
    int found = 0;
    std::atomic<bool> stopped{false};
    const uint64_t lo = first, hi = (uint64_t)first + count;
    /* The GEMM scans the whole attempt; tiles outside the range are skipped for the jackpot. */
    const bool ok = g_gemm.scan_tiles(
        [&](const uint32_t* milestone_xor, int t_rows, int t_cols) -> bool {
            if(t_rows >= m || t_cols >= n) return true;
            const uint64_t unit = (uint64_t)(t_rows / 16) * (uint64_t)cols16 + (uint64_t)(t_cols / 16);
            if(unit < lo || unit >= hi) return true;
            if(cp_jackpot::tile_beats_target(milestone_xor, Case33GemmXor::kNumMilestones, a_key8,
                                             bound_le)){
                std::lock_guard<std::mutex> lk(hit_mu);
                if(found < max_hits && hits) hits[found] = (uint32_t)unit;
                found++;
            }
            return true;
        },
        [&]() -> bool {
            if(stopped.load(std::memory_order_relaxed)) return true;
            if(stop && stop(stop_ctx)){
                stopped.store(true);
                return true;
            }
            return false;
        });
    if(n_hits) *n_hits = found;
    if(stopped.load()) return 1;
    return ok ? 0 : -2;
}
