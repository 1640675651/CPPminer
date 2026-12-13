#include "cp_fp8_mine.h"
#include "cp_api.h"
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
#include "cp_cuda_loader.h"
#endif
#include "cp_fp8_cuda.h"
#if defined(CP_ENABLE_FP8_OCL) && CP_ENABLE_FP8_OCL
#include "cp_fp8_ocl.h"
#endif
#if defined(CP_ENABLE_FP8_CPU) && CP_ENABLE_FP8_CPU
#include "cp_fp8_cpu.h"
#endif
#include "cp_fp8_ffi.h"
#include "cp_fp8_gateway.h"
#include "cp_platform.h"
#include "cp_state.h"
#include "cp_util.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace {
using Job = std::unique_ptr<CpFp8GatewayJob, decltype(&cp_fp8_gateway_free)>;
using Attempt = std::unique_ptr<CpFp8ConstantAttempt, decltype(&cp_fp8_free_constant)>;

constexpr uint32_t tile_h = 16, tile_w = 16;
constexpr uint32_t hard_window = 1u << 20;

// Per-backend device worker: prepare the operands of one nonce on the GPU,
// then scan tile ranges against them (include/cp_fp8_cuda.h,
// include/cp_fp8_ocl.h). The state is opaque here.
struct GpuOps {
    int (*create)(int device, void** state, char* error, size_t error_size);
    int (*prepare)(void* state, const CpFp8PrepInput* input, uint32_t m, uint32_t n, uint32_t k,
                   char* error, size_t error_size);
    int (*prepare_poshalf)(void* state, const CpFp8HalfPrepInput* input, uint32_t m, uint32_t n, uint32_t k,
                           char* error, size_t error_size);
    int (*scan)(void* state, uint32_t h, uint32_t w, const uint8_t* key, const uint8_t* target_le,
                uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits, uint32_t capacity,
                uint32_t* found, char* error, size_t error_size);
    void (*destroy)(void* state);
    bool integer;      // emulated FP8 (default K=1024) rather than native SM120a (K=4096)
    const char* name;  // backend label for the API and log
    const char* engine;
    uint32_t columns;  // default N when not device-aligned (0: device-aligned GPU default)
    const char* (*describe)(int device);  // engine after create, or null to use `engine`
    CpFp8BuildCommitment build_commitment;
};

#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
const CpFp8CudaOps* g_cuda_ops = nullptr;
GpuOps cuda_ops = {
    [](int device, void** state, char* error, size_t size) {
        CpFp8CudaPrepared* p = nullptr;
        const int rc = g_cuda_ops->create(device, &p, error, size);
        *state = p;
        return rc;
    },
    [](void* state, const CpFp8PrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return g_cuda_ops->prepare(static_cast<CpFp8CudaPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, const CpFp8HalfPrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return g_cuda_ops->prepare_poshalf(static_cast<CpFp8CudaPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, uint32_t h, uint32_t w, const uint8_t* key, const uint8_t* target, uint64_t first,
       uint64_t count, CpFp8CudaHit* hits, uint32_t capacity, uint32_t* found, char* error, size_t size) {
        return g_cuda_ops->scan(static_cast<CpFp8CudaPrepared*>(state), h, w, key, target, first, count,
                                hits, capacity, found, error, size);
    },
    [](void* state) { g_cuda_ops->destroy(static_cast<CpFp8CudaPrepared*>(state)); },
    false, "cuda", "native SM120a", 0, nullptr, nullptr,
};
#endif

#if defined(CP_ENABLE_FP8_OCL) && CP_ENABLE_FP8_OCL
GpuOps ocl_ops = {
    [](int device, void** state, char* error, size_t size) {
        CpFp8OclPrepared* p = nullptr;
        const int rc = cp_fp8_ocl_create(device, &p, error, size);
        *state = p;
        return rc;
    },
    [](void* state, const CpFp8PrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return cp_fp8_ocl_prepare(static_cast<CpFp8OclPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, const CpFp8HalfPrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return cp_fp8_ocl_prepare_poshalf(static_cast<CpFp8OclPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, uint32_t h, uint32_t w, const uint8_t* key, const uint8_t* target, uint64_t first,
       uint64_t count, CpFp8CudaHit* hits, uint32_t capacity, uint32_t* found, char* error, size_t size) {
        return cp_fp8_ocl_scan_prepared(static_cast<CpFp8OclPrepared*>(state), h, w, key, target, first, count,
                                        hits, capacity, found, error, size);
    },
    [](void* state) { cp_fp8_ocl_destroy(static_cast<CpFp8OclPrepared*>(state)); },
    true, "opencl", "OpenCL exact FP8 emulation", 0, cp_fp8_ocl_engine, nullptr,
};
#endif

#if defined(CP_ENABLE_FP8_CPU) && CP_ENABLE_FP8_CPU
// Exact B200 GEMM on the host (src/pearl_fp8/cpu). B is packed once per B key,
// so a narrow default N keeps it small (4096 columns, K=1024: about 26 MiB).
const GpuOps cpu_ops = {
    [](int device, void** state, char* error, size_t size) {
        CpFp8CpuPrepared* p = nullptr;
        const int rc = cp_fp8_cpu_create(device, &p, error, size);
        *state = p;
        return rc;
    },
    [](void* state, const CpFp8PrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return cp_fp8_cpu_prepare(static_cast<CpFp8CpuPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, const CpFp8HalfPrepInput* input, uint32_t m, uint32_t n, uint32_t k, char* error, size_t size) {
        return cp_fp8_cpu_prepare_poshalf(static_cast<CpFp8CpuPrepared*>(state), input, m, n, k, error, size);
    },
    [](void* state, uint32_t h, uint32_t w, const uint8_t* key, const uint8_t* target, uint64_t first,
       uint64_t count, CpFp8CudaHit* hits, uint32_t capacity, uint32_t* found, char* error, size_t size) {
        return cp_fp8_cpu_scan_prepared(static_cast<CpFp8CpuPrepared*>(state), h, w, key, target, first, count,
                                        hits, capacity, found, error, size);
    },
    [](void* state) { cp_fp8_cpu_destroy(static_cast<CpFp8CpuPrepared*>(state)); },
    true, "cpu", "CPU exact FP8 GEMM", 4096,
    [](int) -> const char* {
        static char text[64];
        std::snprintf(text, sizeof(text), "CPU exact FP8 GEMM (%s)", cp_fp8_cpu_isa());
        return text;
    },
    nullptr,
};
#endif

// CUDA picks native SM120a or integer emulation per device (its loader reports
// any device, driver or plugin error). OpenCL serves both the opencl and
// onednn backends on Intel Arc.
const GpuOps* ops_for(const CpOptions& opt, CpBackendId backend, bool quiet = false)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(backend == CP_BACKEND_CUDA){
        cp_cuda_set_devices(opt.devs, 1);
        bool integer = false;
        g_cuda_ops = cp_cuda_fp8_ops(opt.devs[0], opt.fp8_integer, &integer, quiet);
        if(!g_cuda_ops) return nullptr;
        cuda_ops.integer = integer;
        cuda_ops.build_commitment = g_cuda_ops->build_commitment;
        cuda_ops.engine = integer ? "integer tensor-core emulation" : "native SM120a";
        return &cuda_ops;
    }
#endif
#if defined(CP_ENABLE_FP8_OCL) && CP_ENABLE_FP8_OCL
    if(backend == CP_BACKEND_OPENCL || backend == CP_BACKEND_ONEDNN){
        ocl_ops.name = backend == CP_BACKEND_ONEDNN ? "onednn" : "opencl";
        return &ocl_ops;
    }
#endif
#if defined(CP_ENABLE_FP8_CPU) && CP_ENABLE_FP8_CPU
    if(backend == CP_BACKEND_CPU) return &cpu_ops;
#endif
    if(!quiet) fprintf(stderr, "pearl_fp8: this build has no GPU worker for the selected backend\n");
    (void)opt;
    (void)backend;
    return nullptr;
}

// Pick a whole number of resident 128x256 block waves near the target width.
uint32_t default_columns(uint32_t m, int device, CpBackendId backend)
{
    const uint32_t target = (std::min)(uint32_t(CP_MATRIX_DIM_MAX),
                                       hard_window * tile_h * tile_w / m);
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    const int sms = backend == CP_BACKEND_CUDA ? cp_cuda_multiprocessors(device) : 0;
#else
    (void)device;
    (void)backend;
    const int sms = 0;
#endif
    if(sms <= 0) return target / 256 * 256;
    const uint32_t row_blocks = (m + 127) / 128;
    const uint32_t step = 256 * (uint32_t(sms) / std::gcd(row_blocks, uint32_t(sms)));
    return target >= step ? target / step * step : target / 256 * 256;
}

bool same_job(const CpFp8JobData& lhs, const CpFp8JobData& rhs)
{
    return !memcmp(lhs.header, rhs.header, sizeof(lhs.header)) &&
           !memcmp(lhs.parent, rhs.parent, sizeof(lhs.parent)) &&
           !memcmp(lhs.target_le, rhs.target_le, sizeof(lhs.target_le));
}

Job fetch(const CpOptions& opt, CpFp8JobData& data)
{
    char error[512]{};
    Job job(cp_fp8_gateway_fetch(opt.gateway_host, static_cast<uint16_t>(opt.gateway_port),
                                 &data, error, sizeof(error)), cp_fp8_gateway_free);
    if(!job) fprintf(stderr, "[fp8] %s\n", error);
    cp_api_set_pool_connected(job != nullptr);
    return job;
}

enum class Result { retry, job_changed, verified, failure };

// In-attempt progress for slow devices and large attempts, as the INT8 workers print it:
// while one attempt runs for more than 2 s, a helper thread prints a line every 2 s.
// The tile count advances when a scan window returns (up to 2^20 tiles per window).
class Progress {
public:
    explicit Progress(uint64_t macs_per_tile) : macs_per_tile_(macs_per_tile), thread_([this] { run(); }) {}
    ~Progress()
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void begin(uint64_t nonce, uint64_t tiles)
    {
        std::lock_guard<std::mutex> lock(mu_);
        active_ = true;
        scanning_ = false;
        start_ = last_print_ = cp_now_sec();
        nonce_ = nonce;
        tiles_total_ = tiles;
        tiles_done_ = 0;
    }
    void scanning()
    {
        std::lock_guard<std::mutex> lock(mu_);
        scanning_ = true;
        scan_start_ = cp_now_sec();
    }
    void scanned(uint64_t tiles)
    {
        std::lock_guard<std::mutex> lock(mu_);
        tiles_done_ += tiles;
        scanned_at_ = cp_now_sec();
    }
    void end()
    {
        std::lock_guard<std::mutex> lock(mu_);
        active_ = false;
    }

private:
    void run()
    {
        std::unique_lock<std::mutex> lock(mu_);
        while(!stop_){
            cv_.wait_for(lock, std::chrono::milliseconds(250));
            const double now = cp_now_sec();
            if(stop_ || !active_ || now - last_print_ < 2.0) continue;
            last_print_ = now;
            if(!scanning_){
                printf("[fp8] attempt nonce=%llu: preparing operands (%.1f s)\n",
                       static_cast<unsigned long long>(nonce_), now - start_);
            } else {
                // Rate over the scan windows that have returned so far.
                char rate[32] = "rate pending";
                const double scan = scanned_at_ - scan_start_;
                if(tiles_done_ && scan > 0)
                    cp_pp_fmt_mac_rate(double(tiles_done_) * macs_per_tile_ / scan, rate, sizeof(rate));
                printf("[fp8] plain_proof progress nonce=%llu tiles=%llu/%llu (%.0f%%) %s (%.1f s)\n",
                       static_cast<unsigned long long>(nonce_), static_cast<unsigned long long>(tiles_done_),
                       static_cast<unsigned long long>(tiles_total_),
                       tiles_total_ ? 100.0 * double(tiles_done_) / double(tiles_total_) : 0.0, rate, now - start_);
            }
            fflush(stdout);
        }
    }

    const uint64_t macs_per_tile_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false, active_ = false, scanning_ = false;
    double start_ = 0, scan_start_ = 0, scanned_at_ = 0, last_print_ = 0;
    uint64_t nonce_ = 0, tiles_total_ = 0, tiles_done_ = 0;
    std::thread thread_;  // last: starts after the fields above are initialized
};

// Times of one attempt, for the end-of-attempt log line.
struct AttemptStats {
    double prep = 0;     // host commitment + GPU operand preparation, seconds
    double scan = 0;     // scan and replay, seconds
    uint64_t tiles = 0;  // tiles scanned
};

Result scan_attempt(const CpOptions& opt, const CpFp8GatewayJob* job, const CpFp8JobData& data,
                    const uint8_t* target, uint64_t nonce, uint32_t m, uint32_t n, uint32_t k,
                    const GpuOps& gpu, void* state,
                    std::vector<CpFp8CudaHit>& hits, bool timing, Progress& progress, AttemptStats& stats)
{
    char error[512]{};
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    stats = AttemptStats{};
    progress.begin(nonce, uint64_t(m / tile_h) * (n / tile_w));
    struct EndProgress {
        Progress& p;
        ~EndProgress() { p.end(); }
    } end_progress{progress};
    double last_poll = cp_now_sec();
    const bool poshalf = opt.fp8_signal == CpFp8Signal::poshalf;
    CpFp8HalfPrepInput half{};
    auto& scan = half.base;
    const uint8_t* header = job ? data.header : nullptr;
    const uint8_t* parent = job ? data.parent : nullptr;
    Attempt attempt(cp_fp8_prepare_resident(header, parent, target, nonce, m, n, k, tile_h, tile_w,
                                            poshalf, gpu.build_commitment, opt.devs[0],
                                            &half, error, sizeof(error)), cp_fp8_free_constant);
    if(!attempt){
        fprintf(stderr, "[fp8] preparing dense V4 attempt: %s\n", error);
        return Result::failure;
    }
    const auto committed = Clock::now();
    const int ready = poshalf ? gpu.prepare_poshalf(state, &half, m, n, k, error, sizeof(error))
                              : gpu.prepare(state, &scan, m, n, k, error, sizeof(error));
    if(ready != CP_FP8_CUDA_OK){
        fprintf(stderr, "[fp8] preparing GPU operands: %s\n", error);
        return Result::failure;
    }
    const auto prepared = Clock::now();
    using Seconds = std::chrono::duration<double>;
    stats.prep = Seconds(prepared - start).count();
    progress.scanning();

    const uint64_t tiles = uint64_t(m / tile_h) * (n / tile_w);
    // With the top 16 bound bits clear, a 2^20-tile window expects at most 16 hits.
    // Easy mock and dry-run jobs stop at the first verified hit, so scan less up front.
    const bool hard_bound = scan.bound_le[31] == 0 && scan.bound_le[30] == 0;
    uint64_t window = (g_mock || g_dry_run) && !hard_bound ? hits.size() : hard_window;
    const auto capacity = static_cast<uint32_t>(hits.size());
    for(uint64_t first = 0; first < tiles; ){
        if(job && cp_now_sec() - last_poll >= 1.0){
            CpFp8JobData latest{};
            auto current = fetch(opt, latest);
            if(!current || !same_job(data, latest)) return Result::job_changed;
            last_poll = cp_now_sec();
        }
        const auto count = static_cast<uint32_t>(std::min<uint64_t>(window, tiles - first));
        uint32_t found = 0;
        if(gpu.scan(state, tile_h, tile_w, scan.jackpot_key, scan.bound_le, first, count,
                    hits.data(), capacity, &found, error, sizeof(error)) != CP_FP8_CUDA_OK || found > count){
            fprintf(stderr, "[fp8] GPU scan failed: %s\n", error);
            return Result::failure;
        }
        if(found > capacity){
            window = capacity;
            continue;
        }
        first += count;
        cp_api_add_work(double(count) * tile_h * tile_w * k);
        stats.tiles += count;
        stats.scan = Seconds(Clock::now() - prepared).count();
        progress.scanned(count);
        for(uint32_t i = 0; i < found; ++i){
            const uint8_t* proof = nullptr;
            size_t size = 0;
            const auto& hit = hits[i];
            const int rc = cp_fp8_prove_constant(attempt.get(), hit.row, hit.col, hit.hash,
                                                 &proof, &size, error, sizeof(error));
            if(rc == 0) continue; // The replayed tile failed the V4 admission policy.
            if(rc < 0){
                fprintf(stderr, "[fp8] proof or GPU digest check failed: %s\n", error);
                return Result::failure;
            }
            char hash[65];
            cp_bin_to_hex(hit.hash, sizeof(hit.hash), hash);
            printf("[fp8] verified dense V4 share nonce=%llu row=%u col=%u digest=%s proof=%zu bytes\n",
                   static_cast<unsigned long long>(nonce), hit.row, hit.col, hash, size);
            fflush(stdout);
            if(g_mock || g_dry_run) return Result::verified;

            // The share target can change without changing the proposed header.
            CpFp8JobData latest{};
            auto current = fetch(opt, latest);
            if(!current || !same_job(data, latest)) return Result::job_changed;
            const int ack = cp_fp8_gateway_submit(job, proof, size, error, sizeof(error));
            if(ack == 1){
                cp_api_on_share(1);
                printf("[fp8] gateway queued the verified proof\n");
                fflush(stdout);
            } else {
                if(ack == 0) cp_api_on_share(0);
                fprintf(stderr, "[fp8] gateway %s: %s\n", ack == 0 ? "rejected proof" : "delivery unconfirmed", error);
                // A dropped connection can occur after enqueue; never resubmit that proof.
                return Result::job_changed;
            }
        }
    }
    stats.scan = Seconds(Clock::now() - prepared).count();
    if(timing){
        using Milliseconds = std::chrono::duration<double, std::milli>;
        fprintf(stderr, "[fp8] nonce=%llu host_commit=%.3f ms gpu_prepare=%.3f ms scan_and_replay=%.3f ms\n",
                static_cast<unsigned long long>(nonce), Milliseconds(committed - start).count(),
                Milliseconds(prepared - committed).count(), Milliseconds(Clock::now() - prepared).count());
    }
    return Result::retry;
}
}

int cp_fp8_backend_usable(const CpOptions& opt, CpBackendId backend)
{
    const GpuOps* gpu = ops_for(opt, backend, true);
    if(!gpu) return 0;
    // Creating the worker state checks the device and its FP8 support.
    void* state = nullptr;
    char error[256]{};
    if(gpu->create(opt.devs[0], &state, error, sizeof(error)) != CP_FP8_CUDA_OK) return 0;
    gpu->destroy(state);
    return 1;
}

int cp_fp8_mine(const CpOptions& opt)
{
    if(opt.pool_specified || (g_mock && opt.gateway_port) || (!g_mock && !opt.gateway_port)){
        fprintf(stderr, "pearl_fp8 requires either --mock or --gateway tcp://host:port (the gateway handles pool submission)\n");
        return 1;
    }
    if(opt.ndev > 1 || opt.align_test || opt.profile_scan || opt.profile_prep || opt.simd_test || opt.prepack_test){
        fprintf(stderr, "pearl_fp8 uses one GPU per process; use --mock for a verified V4 self-test\n");
        return 1;
    }
    if(opt.cuda_mma){
        fprintf(stderr, "--cuda-mma selects an INT8 Pearl kernel; use --fp8-integer to select V4 emulation\n");
        return 1;
    }
    const uint32_t m = opt.rows(2048);
    const GpuOps* gpu = ops_for(opt, opt.backend_sel);
    if(!gpu) return 1; // The loader reported the device, driver or plugin error.
    const uint32_t n = opt.matrix_n ? opt.matrix_n
                     : gpu->columns ? (std::min)(gpu->columns, default_columns(m, opt.devs[0], opt.backend_sel))
                     : default_columns(m, opt.devs[0], opt.backend_sel);
    if(uint64_t(m) * n > CP_MATRIX_AREA_MAX){
        fprintf(stderr, "resolved FP8 matrix %u x %u exceeds the area limit of %lld cells\n",
                m, n, CP_MATRIX_AREA_MAX);
        return 1;
    }
    const uint32_t k = opt.fp8_k ? opt.fp8_k : (gpu->integer ? 1024u : 4096u);
    char error[512]{};
    void* raw_state = nullptr;
    if(gpu->create(opt.devs[0], &raw_state, error, sizeof(error)) != CP_FP8_CUDA_OK){
        fprintf(stderr, "[fp8] initializing %s worker: %s\n", gpu->name, error);
        return 1;
    }
    std::unique_ptr<void, void (*)(void*)> state(raw_state, gpu->destroy);
    const bool timing = std::getenv("CP_FP8_TIMING") != nullptr;
    const uint64_t tiles = uint64_t(m / tile_h) * (n / tile_w);
    std::vector<CpFp8CudaHit> hits(static_cast<size_t>(std::min<uint64_t>(4096, tiles)));
    cp_api_set_algo("pearl_fp8", gpu->name);
    char name[64];
    snprintf(name, sizeof(name), "%s device %d", gpu->name, opt.devs[0]);
    cp_api_add_device(name, nullptr);
    if(opt.gateway_port) cp_api_set_pool(opt.gateway_host, opt.gateway_port, 0);
    if(opt.api_port) cp_api_start(opt.api_bind, opt.api_port);
    printf("[fp8] dense V4 B200 profile, GPU-prepared %s signals, %s device %d, M=%u N=%u K=%u, tiles %ux%u\n",
           opt.fp8_signal == CpFp8Signal::poshalf ? "poshalf" : "zero", gpu->name, opt.devs[0], m, n, k, tile_h, tile_w);

    printf("[fp8] engine: %s\n", gpu->describe ? gpu->describe(opt.devs[0]) : gpu->engine);
    fflush(stdout);

    CpFp8JobData data{};
    Job job(nullptr, cp_fp8_gateway_free);
    uint64_t nonce = 0, attempts = 0;
    if(!g_mock && cp_random_u64(&nonce) != 0){
        fprintf(stderr, "[fp8] could not seed operand generation\n");
        return 1;
    }
    // Known-answer runs: start the offline mock at a fixed nonce.
    if(const char* first = std::getenv("CP_FP8_MOCK_NONCE"); g_mock && first) nonce = std::strtoull(first, nullptr, 0);
    uint32_t mock_words[8]{};
    if(g_mock && g_mock_diff_forced){
        cp_mock_target_from_difficulty(g_mock_diff, mock_words);
        if(!std::any_of(mock_words, mock_words + 8, [](uint32_t word){ return word != 0; })){
            fprintf(stderr, "[fp8] mock difficulty gives a zero target\n");
            return 1;
        }
    }
    double next_poll = 0;
    // Hashrate logging as in the INT8 miner (docs/hashrate_calculation.md):
    // - "plain_proof progress" while one attempt runs for more than 2 s (Progress thread);
    // - "attempt timing": prep and scan times, rate over scan time only;
    // - "attempts=...": cumulative rate since the job's first attempt, prep included.
    // A GPU attempt takes tens of ms, so the last two print at most every 5 s, the timing
    // line then averaging the attempts since the previous one.
    const uint64_t macs_per_tile = uint64_t(tile_h) * tile_w * k;
    Progress progress(macs_per_tile);
    AttemptStats stats, since;
    uint64_t since_attempts = 0, job_tiles = 0;
    double job_start = 0, last_report = 0;
    for(;;){
        if(!g_mock && cp_now_sec() >= next_poll){
            CpFp8JobData latest{};
            auto fresh = fetch(opt, latest);
            if(!fresh){ cp_sleep(2); continue; }
            if(!job || !same_job(latest, data)) attempts = 0;
            data = latest;
            job = std::move(fresh);
            next_poll = cp_now_sec() + 1.0;
        }
        if(g_max_nonce > 0 && attempts >= static_cast<uint64_t>(g_max_nonce)){
            if(g_mock){ fprintf(stderr, "[fp8] no verified share within --max-nonce\n"); return 1; }
            cp_sleep(1);
            continue;
        }
        const uint8_t* target = job ? data.target_le : nullptr;
        if(g_mock && g_mock_diff_forced) target = reinterpret_cast<const uint8_t*>(mock_words);
        if(attempts == 0){
            job_start = last_report = cp_now_sec();
            job_tiles = 0;
            since = AttemptStats{};
            since_attempts = 0;
        }
        ++attempts;
        const uint64_t attempt_nonce = nonce++;
        const Result rc = scan_attempt(opt, job.get(), data, target, attempt_nonce, m, n, k, *gpu, state.get(), hits,
                                       timing, progress, stats);
        if(rc == Result::failure) return 1;
        if(rc == Result::verified) return 0;
        if(rc == Result::job_changed) next_poll = 0;
        job_tiles += stats.tiles;
        if(rc != Result::retry) continue;  // a partial attempt would skew the timing average
        since.prep += stats.prep;
        since.scan += stats.scan;
        since.tiles += stats.tiles;
        ++since_attempts;
        const double now = cp_now_sec();
        if(now - last_report < 5.0) continue;
        char rate[32];
        cp_pp_fmt_mac_rate(since.scan > 0 ? double(since.tiles) * macs_per_tile / since.scan : 0, rate, sizeof(rate));
        if(since_attempts == 1){
            printf("[fp8] attempt timing: nonce=%llu prep=%.3fs scan=%.3fs %s\n",
                   static_cast<unsigned long long>(attempt_nonce), since.prep, since.scan, rate);
        } else {
            printf("[fp8] attempt timing (avg of %llu): prep=%.3fs scan=%.3fs %s\n",
                   static_cast<unsigned long long>(since_attempts), since.prep / since_attempts,
                   since.scan / since_attempts, rate);
        }
        const double elapsed = now - job_start;
        cp_pp_fmt_mac_rate(double(job_tiles) * macs_per_tile / elapsed, rate, sizeof(rate));
        printf("[fp8] attempts=%llu (%.2f/s) %s (cumulative avg, prep included)\n",
               static_cast<unsigned long long>(attempts), attempts / elapsed, rate);
        fflush(stdout);
        last_report = now;
        since = AttemptStats{};
        since_attempts = 0;
    }
}
