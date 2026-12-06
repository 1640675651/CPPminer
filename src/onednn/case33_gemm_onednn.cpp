#ifdef _WIN32
/* Before any header: the OpenCL/oneDNN headers may include <windows.h>. */
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "case33_gemm_onednn.hpp"

#include "case5_gemm_launch.hpp"
#include "case5_xor_tile.hpp"
#include "cp_config.h"
#include "cp_jackpot.hpp"
#include "cp_noise.h"
#include "cp_state.h"
#include "cp_util.h"
#include "onednn_intel_devices.hpp"

#include "gemmstone/problem.hpp"
#include "../esimd/cp_esimd_scan.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>

#ifdef _WIN32
#include <windows.h>
#undef min
#undef max
#else
#include <dlfcn.h>
#endif

namespace {

/* CP_INTEL_GEMM selects the optional signed ESIMD scan. */
const char *intel_gemm_mode() {
    const char *v = std::getenv("CP_INTEL_GEMM");
    return (v && *v) ? v : "auto";
}

void *esimd_dlopen(const std::string &path) {
#ifdef _WIN32
    /* UR's Windows proxy loads the real loader and adapters by name, outside
     * the PE import chain. Keep the trusted kernels directory in the process
     * search path for these later loads; LOAD_WITH_ALTERED_SEARCH_PATH alone
     * only resolves the initial imports. This also removes cwd from DLL search. */
    if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) return nullptr;
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos || !SetDllDirectoryA(path.substr(0, slash).c_str())) {
        return nullptr;
    }
    return reinterpret_cast<void *>(
            LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void *esimd_dlsym(void *lib, const char *name) {
#ifdef _WIN32
    return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

void esimd_dlclose(void *lib) {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(lib));
#else
    dlclose(lib);
#endif
}


/* CASE5_PREP_ASYNC=0: the fused scan waits for the attempt prep again (clFinish after the dummy row, after the
   packed A and at scan start, blocking found-flag reset), as before 2026-11-19. */
bool prep_async_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("CASE5_PREP_ASYNC");
        return !(v && v[0] == '0');
    }();
    return on;
}

/* CASE5_PIPELINE=0 keeps the synchronous GEMM -> jackpot -> read loop. */
bool pipeline_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("CASE5_PIPELINE");
        return !(v && v[0] == '0');
    }();
    return on;
}

constexpr size_t kJackpotFoundFlagOffFused = 8u * sizeof(uint32_t);
constexpr size_t kJackpotFoundCoordsOff =
        (kJackpotFoundFlagOffFused + sizeof(uint32_t) + 7u) & ~size_t(7u);
// Cooperative fused kernel: the found buffer is also bound to its tile_xor argument and carries
// the per-panel arguments at +64 (key[8], tile_cols, tr_base, tc_base, tile_count; see
// gemmstone case5_blake3.cxx kCoopBuf*). The kernel loads the first 128 bytes.
constexpr size_t kJackpotCoopArgsOff = 64;
constexpr size_t kJackpotCoopArgWords = 12;
constexpr size_t kJackpotFoundBufBytes = 128;
// CASE5_COOP_AUDIT=1: the kernel also writes per-tile digests (+4096, 32 B each) and the owner
// thread's messages (+4096 + tiles*32, 64 B each); the host recomputes every digest.
constexpr size_t kJackpotCoopAuditOff = 4096;
static_assert(kJackpotFoundCoordsOff + sizeof(uint64_t) <= kJackpotCoopArgsOff, "found buffer layout");

// Fused gemmstone kernel packs bound[+0] found[+32] coords[+40] in one buffer.
// Non-fused cp_onednn_jackpot_scan uses found_flag at buffer base (offset 0).
constexpr size_t jackpot_found_flag_off(bool fused) {
    return fused ? kJackpotFoundFlagOffFused : 0u;
}

int div_up(int a, int b) { return (a + b - 1) / b; }

int rnd_up(int a, int b) { return div_up(a, b) * b; }

// Row-major MxK with leading dimension lda (>= K); zero-pad each row if lda > K.
void pack_a_rowmajor(const int8_t *a_rm, int M, int K, int lda, int8_t *out) {
    const size_t row_bytes = static_cast<size_t>(lda);
    for (int i = 0; i < M; ++i) {
        int8_t *row = out + static_cast<size_t>(i) * row_bytes;
        std::memcpy(row, a_rm + static_cast<size_t>(i) * K, K);
        if (lda > K) {
            std::memset(row + K, 0, static_cast<size_t>(lda - K));
        }
    }
}

// pearl_build_noisy_b / CPU prepack_b_panel: B^T row-major, element (col j, k) at j*K+k.
void pack_b_colmajor(const int8_t *b_bt_rm, int K, int N, int ldb, int8_t *out) {
    std::memset(out, 0, static_cast<size_t>(ldb) * static_cast<size_t>(N));
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            out[static_cast<size_t>(j) * ldb + k] = b_bt_rm[static_cast<size_t>(j) * K + k];
        }
    }
}

// Row-major K×N with leading dimension ldb (>= N); host B^T is N×K row-major.
void pack_b_rowmajor_from_bt(const int8_t *b_bt_rm, int K, int N, int ldb, int8_t *out) {
    const size_t row_bytes = static_cast<size_t>(ldb);
    std::memset(out, 0, row_bytes * static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        int8_t *row = out + static_cast<size_t>(k) * row_bytes;
        for (int n = 0; n < N; ++n) {
            row[n] = b_bt_rm[static_cast<size_t>(n) * K + k];
        }
        if (ldb > N) {
            std::memset(row + N, 0, static_cast<size_t>(ldb - N));
        }
    }
}

// Column-major K×M with leading dimension lda (>= M); host A is row-major M×K.
void pack_a_colmajor(const int8_t *a_rm, int M, int K, int lda, int8_t *out) {
    const size_t col_stride = static_cast<size_t>(lda);
    std::memset(out, 0, col_stride * static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        int8_t *col = out + static_cast<size_t>(k) * col_stride;
        for (int i = 0; i < M; ++i) {
            col[i] = a_rm[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)];
        }
        if (lda > M) {
            std::memset(col + M, 0, static_cast<size_t>(lda - M));
        }
    }
}

int clamp_row_period_batch(int batch) {
    if (batch < 1) {
        batch = 1;
    }
    if (batch > CP_ONEDNN_PERIOD_BATCH_MAX) {
        batch = CP_ONEDNN_PERIOD_BATCH_MAX;
    }
    return batch;
}

int clamp_col_period_batch(int batch) {
    if (batch < 1) {
        batch = 1;
    }
    if (batch > CP_ONEDNN_PERIOD_BATCH_MAX) {
        batch = CP_ONEDNN_PERIOD_BATCH_MAX;
    }
    return batch;
}

} // namespace

void Case33GemmOnednn::set_row_period_batch(int batch) {
    row_period_batch_ = clamp_row_period_batch(batch);
}

void Case33GemmOnednn::set_col_period_batch(int batch) {
    col_period_batch_ = clamp_col_period_batch(batch);
}

void Case33GemmOnednn::set_fused_jackpot(bool fused) {
    if (context_ready_) {
        std::fprintf(stderr, "[onednn] set_fused_jackpot ignored after init_context\n");
        return;
    }
    fused_jackpot_ = fused;
}

void Case33GemmOnednn::set_gemm_layout(bool a_row_major, bool b_row_major) {
    if (context_ready_) {
        std::fprintf(stderr, "[onednn] set_gemm_layout ignored after init_context\n");
        return;
    }
    a_row_major_ = a_row_major;
    b_row_major_ = b_row_major;
}

int64_t Case33GemmOnednn::panel_offset_a_(int64_t row_offset) const {
    return a_row_major_ ? row_offset * static_cast<int64_t>(lda_) : row_offset;
}

int64_t Case33GemmOnednn::panel_offset_b_(int64_t col_offset) const {
    return b_row_major_ ? col_offset : col_offset * static_cast<int64_t>(ldb_);
}

Case33GemmOnednn::~Case33GemmOnednn() {
    release_esimd_();
    if (jackpot_kernel_) {
        clReleaseKernel(jackpot_kernel_);
        jackpot_kernel_ = nullptr;
    }
    if (blake3_kernel_) {
        clReleaseKernel(blake3_kernel_);
        blake3_kernel_ = nullptr;
    }
    if (jackpot_program_) {
        clReleaseProgram(jackpot_program_);
        jackpot_program_ = nullptr;
    }
    if (a_key_buf_) {
        clReleaseMemObject(a_key_buf_);
        a_key_buf_ = nullptr;
    }
    if (bound_buf_) {
        clReleaseMemObject(bound_buf_);
        bound_buf_ = nullptr;
    }
    if (found_buf_) {
        clReleaseMemObject(found_buf_);
        found_buf_ = nullptr;
    }
    if (out_rows_buf_) {
        clReleaseMemObject(out_rows_buf_);
        out_rows_buf_ = nullptr;
    }
    if (out_cols_buf_) {
        clReleaseMemObject(out_cols_buf_);
        out_cols_buf_ = nullptr;
    }
    if (kernel_) {
        clReleaseKernel(kernel_);
        kernel_ = nullptr;
    }
    if (a_buf_) {
        clReleaseMemObject(a_buf_);
        a_buf_ = nullptr;
    }
    if (b_buf_) {
        clReleaseMemObject(b_buf_);
        b_buf_ = nullptr;
    }
    if (c_buf_) {
        clReleaseMemObject(c_buf_);
        c_buf_ = nullptr;
    }
    if (tile_xor_buf_) {
        clReleaseMemObject(tile_xor_buf_);
        tile_xor_buf_ = nullptr;
    }
    for (cl_mem &buf : pipe_tile_xor_) {
        if (buf) {
            clReleaseMemObject(buf);
            buf = nullptr;
        }
    }
    if (pipe_queue_) {
        clReleaseCommandQueue(pipe_queue_);
        pipe_queue_ = nullptr;
    }
    for (cl_mem *buf : {&fpipe_args_buf_, &fpipe_zero_buf_}) {
        if (*buf) {
            clReleaseMemObject(*buf);
            *buf = nullptr;
        }
    }
    fpipe_args_cap_ = 0;
    fpipe_args_host_.clear();
    for (void *&h : fpipe_host_) {
        ocl_.read_host_free(h);
        h = nullptr;
    }
}

bool Case33GemmOnednn::setup_dims_(int M, int N, int K) {
    M_ = M;
    N_ = N;
    K_ = K;
    lda_ = a_row_major_ ? case5_ngen::pad_ld_int8(K_) : case5_ngen::pad_ld_int8(M_);
    ldb_ = b_row_major_ ? case5_ngen::pad_ld_int8(N_) : case5_ngen::pad_ld_int8(K_);
    ldc_ = case5_ngen::pad_ld_int8(M_);

    if (esimd_) {
        const auto fits_panels = [](int dim, int batch, int tile) {
            const int span = batch * CP_ESIMD_HASH_TILE;
            return dim > 0 && dim % tile == 0 && (dim <= span || span % tile == 0);
        };
        if (K_ != CP_ESIMD_K || M_ % PP_ROW_PERIOD != 0 || N_ % PP_COL_PERIOD != 0 ||
            !fits_panels(M_, row_period_batch_, esimd_tile_m_) ||
            !fits_panels(N_, col_period_batch_, esimd_tile_n_)) {
            std::fprintf(stderr, "[onednn] ESIMD needs K=%d and panels aligned to %dx%d\n",
                         CP_ESIMD_K, esimd_tile_m_, esimd_tile_n_);
            return false;
        }
        lda_ = ldb_ = K_;
        hash_tile_rows_ = M_ / CP_ESIMD_HASH_TILE;
        hash_tile_cols_ = N_ / CP_ESIMD_HASH_TILE;
        return true;
    }

    constexpr int milestone_k = 128;
    if (info_.unrollK <= 0 || (K_ % info_.unrollK) != 0) {
        std::fprintf(stderr, "[onednn] K %% unrollK != 0 (K=%d unrollK=%d)\n", K_, info_.unrollK);
        return false;
    }
    /* unrollK <= milestone_k: XOR every xor_period unrolled panels. Larger
     * (systolic) unrolls schedule the XOR every milestone_k inside the panel. */
    if (((milestone_k % info_.unrollK) != 0 && (info_.unrollK % milestone_k) != 0)
        || (K_ % milestone_k) != 0) {
        std::fprintf(stderr,
                     "[onednn] milestone_k=%d must divide or be a multiple of unrollK=%d, "
                     "and divide K=%d\n", milestone_k, info_.unrollK, K_);
        return false;
    }
    xor_period_ = info_.unrollK <= milestone_k ? milestone_k / info_.unrollK : 1;
    num_milestones_ = K_ / milestone_k;
    folded_msg_words_ = cp_jackpot::kJackpotWords;
    milestone_k_ = milestone_k;

    int threads_m = div_up(M_, info_.unrollM);
    int threads_n = div_up(N_, info_.unrollN);
    if (info_.isNMK) {
        std::swap(threads_m, threads_n);
    }
    if (info_.fusedEUs && threads_m > 1) {
        threads_m = rnd_up(threads_m, 2);
    }
    if (info_.fixedWG || threads_m > info_.wgM) {
        threads_m = rnd_up(threads_m, info_.wgM);
    }
    if (info_.fixedWG || threads_n > info_.wgN) {
        threads_n = rnd_up(threads_n, info_.wgN);
    }
    threads_n *= info_.wgExpand > 0 ? info_.wgExpand : 1;
    if (info_.isNMK) {
        tile_rows_ = threads_n;
        tile_cols_ = threads_m;
    } else {
        tile_rows_ = threads_m;
        tile_cols_ = threads_n;
    }
    tile_rows_ *= (info_.xorSubGridM > 1) ? info_.xorSubGridM : 1;
    tile_cols_ *= (info_.xorSubGridN > 1) ? info_.xorSubGridN : 1;
    tile_count_ = tile_rows_ * tile_cols_;

    const int hash_mr = info_.xorSubM;
    const int hash_nr = info_.xorSubN;
    if ((M_ % info_.unrollM) != 0 || (N_ % info_.unrollN) != 0) {
        std::fprintf(stderr,
                     "[onednn] M,N must be multiples of gemmstone unroll %dx%d (got %dx%d)\n",
                     info_.unrollM, info_.unrollN, M_, N_);
        return false;
    }
    if ((M_ % hash_mr) != 0 || (N_ % hash_nr) != 0) {
        std::fprintf(stderr,
                     "[onednn] M,N must be multiples of logical hash tile %dx%d (got %dx%d)\n",
                     hash_mr, hash_nr, M_, N_);
        return false;
    }
    if ((PP_ROW_PERIOD % hash_mr) != 0 || (PP_COL_PERIOD % hash_nr) != 0) {
        std::fprintf(stderr,
                     "[onednn] period %dx%d must be multiples of logical hash tile %dx%d\n",
                     PP_ROW_PERIOD, PP_COL_PERIOD, hash_mr, hash_nr);
        return false;
    }

    hash_tile_rows_ = M_ / hash_mr;
    hash_tile_cols_ = N_ / hash_nr;

    if ((M_ % PP_ROW_PERIOD) != 0 || (N_ % PP_COL_PERIOD) != 0) {
        std::fprintf(stderr,
                     "[onednn] M,N must be multiples of %d,%d (got %dx%d)\n", PP_ROW_PERIOD,
                     PP_COL_PERIOD, M_, N_);
        return false;
    }

    return true;
}

void Case33GemmOnednn::compute_tile_grid_(int m, int n, int &out_tile_rows, int &out_tile_cols,
                                            int &out_tile_count) const {
    // Active unroll panels only (panels are exact multiples of unroll). Do not rnd_up to WG
    // here — launch padding does not produce tile_xor stores inside the panel bounds.
    int threads_m = div_up(m, info_.unrollM);
    int threads_n = div_up(n, info_.unrollN);
    if (info_.isNMK) {
        std::swap(threads_m, threads_n);
    }
    threads_n *= info_.wgExpand > 0 ? info_.wgExpand : 1;
    if (info_.isNMK) {
        out_tile_rows = threads_n;
        out_tile_cols = threads_m;
    } else {
        out_tile_rows = threads_m;
        out_tile_cols = threads_n;
    }
    out_tile_rows *= (info_.xorSubGridM > 1) ? info_.xorSubGridM : 1;
    out_tile_cols *= (info_.xorSubGridN > 1) ? info_.xorSubGridN : 1;
    out_tile_count = out_tile_rows * out_tile_cols;
}

bool Case33GemmOnednn::ensure_matrix_bufs_() {
    const size_t a_bytes = static_cast<size_t>(lda_) *
                           static_cast<size_t>(a_row_major_ ? M_ : K_);
    const size_t b_bytes = static_cast<size_t>(ldb_) *
                           static_cast<size_t>(b_row_major_ ? K_ : N_);

    if (a_buf_ && a_buf_bytes_ != a_bytes) {
        clReleaseMemObject(a_buf_);
        a_buf_ = nullptr;
    }
    if (b_buf_ && b_buf_bytes_ != b_bytes) {
        clReleaseMemObject(b_buf_);
        b_buf_ = nullptr;
    }

    if (!a_buf_) {
        a_buf_ = ocl_.alloc_buffer(a_bytes, CL_MEM_READ_ONLY);
        if (!a_buf_) {
            std::fprintf(stderr, "[onednn] failed to allocate A buffer (%zu bytes)\n", a_bytes);
            return false;
        }
        a_buf_bytes_ = a_bytes;
    }
    if (!b_buf_) {
        b_buf_ = ocl_.alloc_buffer(b_bytes, CL_MEM_READ_ONLY);
        if (!b_buf_) {
            std::fprintf(stderr, "[onednn] failed to allocate B buffer (%zu bytes)\n", b_bytes);
            return false;
        }
        b_buf_bytes_ = b_bytes;
    }
    return true;
}

uint64_t Case33GemmOnednn::device_global_mem() const {
    cl_ulong bytes = 0;
    if (!ocl_.device ||
        clGetDeviceInfo(ocl_.device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(bytes), &bytes, nullptr) != CL_SUCCESS) {
        return 0;
    }
    return static_cast<uint64_t>(bytes);
}

bool Case33GemmOnednn::ensure_panel_tile_xor_buf_(int panel_tile_count) {
    if (panel_tile_count <= 0) {
        return false;
    }
    if (tile_xor_buf_ && panel_tile_xor_cap_ >= panel_tile_count) {
        return true;
    }
    if (tile_xor_buf_) {
        clReleaseMemObject(tile_xor_buf_);
        tile_xor_buf_ = nullptr;
    }
    const int tile_xor_words = tile_xor_words_();
    const size_t bytes =
            static_cast<size_t>(tile_xor_words) * static_cast<size_t>(panel_tile_count) *
            sizeof(uint32_t);
    tile_xor_buf_ = ocl_.alloc_buffer(bytes, CL_MEM_READ_WRITE);
    if (!tile_xor_buf_) {
        std::fprintf(stderr,
                     "[onednn] failed to allocate tile_xor panel buffer (%zu bytes, %d tiles)\n",
                     bytes, panel_tile_count);
        return false;
    }
    panel_tile_xor_cap_ = panel_tile_count;
    return true;
}

bool Case33GemmOnednn::build_jackpot_kernel_() {
    jackpot_ready_ = false;
    if (jackpot_kernel_) {
        clReleaseKernel(jackpot_kernel_);
        jackpot_kernel_ = nullptr;
    }
    if (blake3_kernel_) {
        clReleaseKernel(blake3_kernel_);
        blake3_kernel_ = nullptr;
    }
    if (jackpot_program_) {
        clReleaseProgram(jackpot_program_);
        jackpot_program_ = nullptr;
    }

    const std::string kernel_dir = cp_ocl_kernel_dir();
#ifdef _WIN32
    const std::string kernel_path = kernel_dir + "\\cp_onednn_jackpot.cl";
#else
    const std::string kernel_path = kernel_dir + "/cp_onednn_jackpot.cl";
#endif
    std::ifstream in(kernel_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "[onednn] failed to open jackpot kernel: %s\n", kernel_path.c_str());
        return false;
    }
    const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!ocl_.safe_build_program_from_source(source.c_str(), "-cl-std=CL1.2")) {
        std::fprintf(stderr, "[onednn] jackpot OpenCL build failed\n");
        return false;
    }
    jackpot_program_ = ocl_.program;
    ocl_.program = nullptr;

    jackpot_kernel_ = clCreateKernel(jackpot_program_, "cp_onednn_jackpot_scan", nullptr);
    if (!jackpot_kernel_) {
        std::fprintf(stderr, "[onednn] failed to create cp_onednn_jackpot_scan kernel\n");
        return false;
    }
    blake3_kernel_ = clCreateKernel(jackpot_program_, "cp_onednn_blake3_panel", nullptr);
    if (!blake3_kernel_) {
        std::fprintf(stderr, "[onednn] failed to create cp_onednn_blake3_panel kernel\n");
        return false;
    }
    jackpot_ready_ = true;
    return true;
}

bool Case33GemmOnednn::ensure_jackpot_bufs_() {
    if (!a_key_buf_) {
        // Host-written every attempt: READ_WRITE, not READ_ONLY (see OpenClContext::write_buffer).
        a_key_buf_ = ocl_.alloc_buffer(8 * sizeof(uint32_t), CL_MEM_READ_WRITE);
    }
    if (!bound_buf_) {
        bound_buf_ = ocl_.alloc_buffer(8 * sizeof(uint32_t), CL_MEM_READ_WRITE);
        bound_buf_valid_ = false;
    }
    if (!found_buf_) {
        found_buf_ = ocl_.alloc_buffer(kJackpotFoundBufBytes, CL_MEM_READ_WRITE);
        found_bound_valid_ = false;
    }
    if (!out_rows_buf_) {
        out_rows_buf_ = ocl_.alloc_buffer(sizeof(int), CL_MEM_READ_WRITE);
    }
    if (!out_cols_buf_) {
        out_cols_buf_ = ocl_.alloc_buffer(sizeof(int), CL_MEM_READ_WRITE);
    }
    return a_key_buf_ && bound_buf_ && found_buf_ && out_rows_buf_ && out_cols_buf_;
}

bool Case33GemmOnednn::init_context(int device_index, int platform_filter) {
    available_ = false;
    context_ready_ = false;
    release_esimd_();
    prep_.set_esimd_layout(0);
    std::snprintf(backend_, sizeof(backend_), "unavailable");

    const std::vector<OclDeviceInfo> intel_gpus =
            onednn_intel::enumerate_intel_gpus(platform_filter);
    if (intel_gpus.empty()) {
        std::fprintf(stderr,
                     "[onednn] no Intel GPU found (Case 5 needs XeLP/Gen12LP, XeHPG or Xe2)\n");
        std::snprintf(backend_, sizeof(backend_), "no Intel GPU");
        return false;
    }

    if (device_index < 0 || device_index >= static_cast<int>(intel_gpus.size())) {
        std::fprintf(stderr,
                     "[onednn] invalid --devices %d (valid: 0..%d Intel GPUs). Available:\n",
                     device_index, static_cast<int>(intel_gpus.size()) - 1);
        onednn_intel::list_intel_gpus(platform_filter);
        std::snprintf(backend_, sizeof(backend_), "invalid device index");
        return false;
    }

    const OclDeviceInfo &pick = intel_gpus[static_cast<size_t>(device_index)];
    if (!ocl_.init(pick)) {
        std::snprintf(backend_, sizeof(backend_), "OpenCL init failed");
        return false;
    }

    std::string err;
    if (!case5_ngen::is_supported_device(ocl_.context, ocl_.device, &err)) {
        std::fprintf(stderr, "[onednn] %s\n", err.c_str());
        std::snprintf(backend_, sizeof(backend_), "%s", err.c_str());
        return false;
    }

    const int init_m = g_m_active > 0 ? g_m_active : M_DIM;
    const int init_n = g_n_active > 0 ? g_n_active : N_DIM;

    /* Kernel JIT/catalog ranking uses modest probe dims (gemm_xor default 256鲁); the
     * OpenCL kernel is size-independent. Production M/N only affect host tile grids. */
    constexpr int kKernelSelectM = 256;
    constexpr int kKernelSelectN = 256;
    case5_ngen::BuildParams build_dims{kKernelSelectM, kKernelSelectN, K_DIM, 0, 0, 0,
                                       a_row_major_, b_row_major_};
    build_dims.lda = a_row_major_ ? case5_ngen::pad_ld_int8(build_dims.k)
                                  : case5_ngen::pad_ld_int8(build_dims.m);
    build_dims.ldb = b_row_major_ ? case5_ngen::pad_ld_int8(build_dims.n)
                                  : case5_ngen::pad_ld_int8(build_dims.k);
    build_dims.ldc = case5_ngen::pad_ld_int8(build_dims.m);

    // The GPU prep first: the constant-64 mode needs it (no host path) and builds a u8 kernel.
    prep_ready_ = prep_.init(&ocl_, cp_ocl_kernel_dir(), false);
    if (!prep_ready_) {
        std::fprintf(stderr, "[onednn] GPU matrix prep init failed; using CPU fallback\n");
    }
    const64_ = const64_req_ && prep_ready_ && a_row_major_ && !b_row_major_;
    const bool require_esimd = std::strcmp(intel_gemm_mode(), "esimd") == 0;
    // The ESIMD plugin scans signed zero-B operands. Keep the upstream constant-64 default.
    if ((!const64_ || require_esimd) && prep_.supports_esimd_layout() && try_init_esimd_()) {
        if (setup_dims_(init_m, init_n, K_DIM)) {
            const64_ = false;
            prep_.set_const_signal(0);
            prep_.set_esimd_layout(esimd_es_);
            info_ = {};
            info_.xorSubM = info_.xorSubN = CP_ESIMD_HASH_TILE;
            info_.unrollM = esimd_tile_m_;
            info_.unrollN = esimd_tile_n_;
            info_.strategy.systolic = true;
            device_name_ = ocl_.device_name;
            platform_name_ = ocl_.platform_name;
            device_flat_index_ = ocl_.device_flat_index;
            std::snprintf(backend_, sizeof(backend_), "ESIMD XMX scan (execution size %d, "
                          "%dx%d work-group tile, in-kernel jackpot)",
                          esimd_es_, esimd_tile_m_, esimd_tile_n_);
            context_ready_ = true;
            return true;
        }
        release_esimd_();
    }
    if (require_esimd) {
        std::snprintf(backend_, sizeof(backend_), "CP_INTEL_GEMM=esimd unavailable");
        return false;
    }
    build_dims.unsigned_ab = const64_;

    std::string ngen_err;
    kernel_ = case5_ngen::build_igemm_kernel(ocl_.context, ocl_.device, &build_dims, &info_,
                                             &ngen_err, false, fused_jackpot_, a_row_major_,
                                             b_row_major_);
    // Constant-64 needs the packed A and B layouts (their prep kernels add the constant).
    if (kernel_ && const64_ && (info_.aPackRows <= 0 || info_.bPackCols <= 0 || !info_.unsignedAB)) {
        std::fprintf(stderr, "[gemmstone] constant-64 operands need packed A and B (kernel %s: apack=%d "
                             "bpack=%d); mining with zero B and row pokes instead\n",
                     info_.strategyName ? info_.strategyName : "?", info_.aPackRows, info_.bPackCols);
        clReleaseKernel(kernel_);
        kernel_ = nullptr;
        const64_ = false;
        build_dims.unsigned_ab = false;
        kernel_ = case5_ngen::build_igemm_kernel(ocl_.context, ocl_.device, &build_dims, &info_,
                                                 &ngen_err, false, fused_jackpot_, a_row_major_,
                                                 b_row_major_);
    }
    // Xe2 has the fused jackpot only on kernels with the own-tile judge (the family kernel); when none
    // of the candidates qualifies, mine with the separate jackpot instead of not at all.
    if (!kernel_ && fused_jackpot_ && case5_ngen::is_xe2_device(ocl_.context, ocl_.device)) {
        std::fprintf(stderr, "[gemmstone] fused jackpot build failed on Xe2 (%s): using the separate jackpot\n",
                     ngen_err.c_str());
        fused_jackpot_ = false;
        ngen_err.clear();
        kernel_ = case5_ngen::build_igemm_kernel(ocl_.context, ocl_.device, &build_dims, &info_,
                                                 &ngen_err, false, fused_jackpot_, a_row_major_,
                                                 b_row_major_);
    }
    if (!kernel_) {
        std::fprintf(stderr, "[onednn] gemmstone kernel build failed: %s\n", ngen_err.c_str());
        std::snprintf(backend_, sizeof(backend_), "gemmstone build failed: %s", ngen_err.c_str());
        return false;
    }
    if (!info_.selectionLog.empty()) {
        std::fprintf(stderr, "[onednn] %s", info_.selectionLog.c_str());
    }

    if (!setup_dims_(init_m, init_n, K_DIM)) {
        return false;
    }

    c_buf_ = ocl_.alloc_buffer(sizeof(int32_t), CL_MEM_READ_WRITE);
    if (!c_buf_) {
        return false;
    }

    int32_t c_stub = 0;
    if (!ocl_.write_buffer(c_buf_, &c_stub, sizeof(c_stub))) {
        return false;
    }

    device_name_ = ocl_.device_name;
    platform_name_ = ocl_.platform_name;
    device_flat_index_ = ocl_.device_flat_index;
    const char *scan_mode = fused_jackpot_ ? (info_.jackpotCoop ? (info_.jackpotCoopSlm ? "igemm+fold16+slmSIMD8Blake3+gpuJudge"
                                                                                        : "igemm+fold16+ownTileBlake3+gpuJudge")
                                                                : "igemm+wrapGRF+case56Blake3+gpuJudge")
                            : info_.wrapMsg ? "igemm+wrapGRF+msg16+GPUjackpot"
                            : info_.fold16 ? "igemm+tileXOR+fold16+GPUjackpot"
                                           : "igemm+tileXOR+GPUjackpot";
    char layout_name[8] = {};
    case5_ngen::case5_gemm_layout_name(a_row_major_, b_row_major_, layout_name, sizeof(layout_name));
    std::snprintf(backend_, sizeof(backend_),
                  "oneDNN gemmstone %s/%s %s%s layout=%s unroll %dx%d xor %dx%d wg %dx%d "
                  "sg %d ms=%d fold=%d tiles=%dx%d hash=%dx%d slm=%d apack=%d bpack=%dx%d%s",
                  info_.hwName, info_.strategyName, scan_mode, info_.xorAccSlm ? "+slmAcc" : "", layout_name, info_.unrollM,
                  info_.unrollN, info_.xorSubM, info_.xorSubN, info_.wgM, info_.wgN,
                  info_.subgroupSize, num_milestones_, tile_xor_folded_() ? folded_msg_words_ : 0,
                  tile_rows_, tile_cols_, hash_tile_rows_, hash_tile_cols_, info_.slm, info_.aPackRows,
                  info_.bPackCols, info_.bPackCp, const64_ ? " u8 const64" : "");
    context_ready_ = true;
    prep_.set_const_signal(const64_ ? 64 : 0);
    if (!build_jackpot_kernel_()) {
        std::fprintf(stderr, "[onednn] GPU jackpot kernel init failed\n");
        return false;
    }
    available_ = false;
    return true;
}

bool Case33GemmOnednn::upload_a_(const int8_t *a_rowmajor) {
    if (!a_rowmajor) {
        return false;
    }
    const size_t raw_bytes = static_cast<size_t>(M_) * static_cast<size_t>(K_);
    const size_t bytes = static_cast<size_t>(lda_) *
                         static_cast<size_t>(a_row_major_ ? M_ : K_);
    if (a_row_major_ && info_.aPackRows > 0) {
        // gemmstone packed columns: panel p of P rows at p * P * lda (P = aPackRows, c = crosspack).
        // Untiled: (k / c) * P * c + (m % P) * c + k % c inside it. Tiled (tR rows x tC k per tile,
        // gemmstone untile() in layout_utils.cpp): (i - i%tR)*tC + (k - k%tC)*P + (i%tR)*c + (k%tC - k%c)*tR
        // + k%c with i = m % P, which is the untiled formula for tR = P, tC = K.
        const size_t P = static_cast<size_t>(info_.aPackRows);
        const size_t c = static_cast<size_t>(info_.aPackCp > 0 ? info_.aPackCp : 4);
        const size_t tR = info_.aTileR > 0 ? static_cast<size_t>(info_.aTileR) : P;
        const size_t tC = info_.aTileC > 0 ? static_cast<size_t>(info_.aTileC) : static_cast<size_t>(K_);
        a_host_.assign(bytes, 0);
        for (int m = 0; m < M_; ++m) {
            const int8_t *row = a_rowmajor + static_cast<size_t>(m) * static_cast<size_t>(K_);
            int8_t *panel = reinterpret_cast<int8_t *>(a_host_.data()) +
                            (static_cast<size_t>(m) / P) * P * static_cast<size_t>(lda_);
            const size_t i = static_cast<size_t>(m) % P;
            for (int k = 0; k < K_; ++k) {
                const size_t kk = static_cast<size_t>(k);
                panel[(i - i % tR) * tC + (kk - kk % tC) * P + (i % tR) * c + (kk % tC - kk % c) * tR + kk % c] =
                        row[k];
            }
        }
        return ocl_.write_buffer(a_buf_, a_host_.data(), bytes);
    }
    if (a_row_major_ && lda_ == K_) {
        a_host_.assign(a_rowmajor, a_rowmajor + raw_bytes);
        return ocl_.write_buffer(a_buf_, a_rowmajor, bytes);
    }
    a_host_.resize(bytes);
    if (a_row_major_) {
        pack_a_rowmajor(a_rowmajor, M_, K_, lda_, a_host_.data());
    } else {
        pack_a_colmajor(a_rowmajor, M_, K_, lda_, a_host_.data());
    }
    return ocl_.write_buffer(a_buf_, a_host_.data(), bytes);
}

bool Case33GemmOnednn::upload_b_(const int8_t *b_bt_rowmajor) {
    if (!b_bt_rowmajor) {
        return false;
    }
    const size_t bytes = static_cast<size_t>(ldb_) *
                         static_cast<size_t>(b_row_major_ ? K_ : N_);
    b_host_.resize(bytes);
    if (!b_row_major_ && info_.bPackCols > 0) {
        // gemmstone packed rows: panel p of Q columns at p * Q * ldb, element (k, n) at
        // (k / c) * Q * c + (n % Q) * c + k % c inside it. b_bt_rowmajor is B^T (column n = row n).
        const size_t Q = static_cast<size_t>(info_.bPackCols);
        const size_t c = static_cast<size_t>(info_.bPackCp > 0 ? info_.bPackCp : 1);
        std::fill(b_host_.begin(), b_host_.end(), 0);
        for (int n = 0; n < N_; ++n) {
            const int8_t *col = b_bt_rowmajor + static_cast<size_t>(n) * static_cast<size_t>(K_);
            int8_t *panel = reinterpret_cast<int8_t *>(b_host_.data()) +
                            (static_cast<size_t>(n) / Q) * Q * static_cast<size_t>(ldb_);
            for (int k = 0; k < K_; ++k) {
                panel[(static_cast<size_t>(k) / c) * Q * c + (static_cast<size_t>(n) % Q) * c +
                      static_cast<size_t>(k) % c] = col[k];
            }
        }
    } else if (b_row_major_) {
        pack_b_rowmajor_from_bt(b_bt_rowmajor, K_, N_, ldb_, b_host_.data());
    } else {
        pack_b_colmajor(b_bt_rowmajor, K_, N_, ldb_, b_host_.data());
    }
    return ocl_.write_buffer(b_buf_, b_host_.data(), bytes);
}

bool Case33GemmOnednn::prepare_job(int M, int N, int K, const int8_t *b_rowmajor) {
    available_ = false;
    if (!context_ready_ || !kernel_ || esimd_ || !b_rowmajor) {
        return false;
    }
    if (!setup_dims_(M, N, K)) {
        return false;
    }
    if (!ensure_matrix_bufs_()) {
        return false;
    }
    if (!upload_b_(b_rowmajor)) {
        return false;
    }
    available_ = true;
    return true;
}

bool Case33GemmOnednn::prepare_job_gpu(int M, int N, int K, const uint8_t b_noise_seed[32]) {
    available_ = false;
    if (!context_ready_ || (!kernel_ && !esimd_) || !b_noise_seed || !prep_ready_) {
        return false;
    }
    if (!setup_dims_(M, N, K)) {
        return false;
    }
    if (!ensure_matrix_bufs_()) {
        return false;
    }
    prep_.set_b_pack(info_.bPackCols, info_.bPackCp);
    if (!prep_.prepare_job_b_gpu(b_buf_, b_noise_seed, N_, K_, ldb_, b_row_major_)) {
        return false;
    }
    available_ = true;
    return true;
}

bool Case33GemmOnednn::prepare_job_gpu_const64(int M, int N, int K, const uint8_t job_key[32],
                                               int salted, uint8_t b_noise_seed[32],
                                               uint8_t bt_root[32],
                                               std::vector<uint8_t> *bt_subroots) {
    available_ = false;
    if (!const64_ || !context_ready_ || !kernel_ || !prep_ready_ || !job_key || !b_noise_seed ||
        !bt_root) {
        return false;
    }
    if (!setup_dims_(M, N, K) || !ensure_matrix_bufs_()) {
        return false;
    }
    if (!prep_.const_matrix_keyed_hash(N_, K_, job_key, bt_root, bt_subroots)) {
        std::fprintf(stderr, "[onednn] constant-64 B commitment failed\n");
        return false;
    }
    pearl_b_noise_seed_from_root(job_key, bt_root, N_, salted, b_noise_seed);
    prep_.set_b_pack(info_.bPackCols, info_.bPackCp);
    if (!prep_.prepare_job_b_gpu(b_buf_, b_noise_seed, N_, K_, ldb_, b_row_major_)) {
        return false;
    }
    available_ = true;
    return true;
}

bool Case33GemmOnednn::prepare_attempt_a(const int8_t *a_rowmajor) {
    if (!available_ || esimd_ || !a_rowmajor) {
        return false;
    }
    return upload_a_(a_rowmajor);
}

bool Case33GemmOnednn::prepare_attempt_gpu(const uint8_t *ab_seed, int ab_seed_len,
                                           const uint8_t job_key[32],
                                           const uint8_t b_noise_seed[32], int salted,
                                           uint8_t a_key_out[32]) {
    if (!available_ || !ab_seed || !job_key || !b_noise_seed || !prep_ready_) {   // a_key_out optional
        return false;
    }
    if (!ensure_matrix_bufs_() || !prep_.ensure_buffers(M_, N_, K_)) {
        return false;
    }
    // The prep writes packed A in panels of up to 64 rows with 4 k per dword (case33_ocl_prep.cpp).
    if (info_.aPackRows > 0 && (info_.aPackRows > 64 || info_.aPackCp != 4)) {
        std::fprintf(stderr, "[onednn] packed A %d rows x crosspack %d is not supported by the GPU prep\n",
                     info_.aPackRows, info_.aPackCp);
        return false;
    }
    prep_.set_a_pack_rows(info_.aPackRows);
    prep_.set_a_pack_tile(info_.aTileR, info_.aTileC);
    // Fused jackpot: the scan runs on the prep's in-order queue, so the prep does not wait for its kernels and
    // the first panel queues behind the A rebuild (2026-11-19: ~1.6 ms of GPU idle per attempt before).
    prep_.set_attempt_async(fused_jackpot_ && prep_async_enabled());
    return prep_.prepare_attempt_a_gpu(a_buf_, ab_seed, ab_seed_len, job_key, b_noise_seed, M_, K_,
                                       lda_, a_row_major_, salted, a_key_out);
}

bool Case33GemmOnednn::read_A_witness(const uint32_t *block_idx, int num_blocks,
                                      size_t block_bytes, uint8_t *blocks_out,
                                      uint8_t *subroots_out, uint8_t root_out[32]) const {
    if (!prep_ready_ || M_ <= 0 || K_ <= 0) {
        return false;
    }
    return prep_.read_A_witness(static_cast<size_t>(M_ + (const64_ ? 1 : 0)) * static_cast<size_t>(K_), block_idx,
                                num_blocks, block_bytes, blocks_out, subroots_out, root_out);
}

bool Case33GemmOnednn::read_A_sig(int8_t *h_A_sig) {
    if (!h_A_sig || M_ <= 0 || K_ <= 0) {
        return false;
    }
    if (prep_ready_) {
        return prep_.read_A_sig(h_A_sig, static_cast<size_t>(M_) * static_cast<size_t>(K_));
    }
    if (a_host_.empty()) {
        return false;
    }
    const size_t need = static_cast<size_t>(M_) * static_cast<size_t>(K_);
    if (a_host_.size() < need) {
        return false;
    }
    if (lda_ == K_ && a_row_major_) {
        std::memcpy(h_A_sig, a_host_.data(), need);
        return true;
    }
    if (a_row_major_) {
        for (int i = 0; i < M_; ++i) {
            std::memcpy(h_A_sig + static_cast<size_t>(i) * K_,
                        a_host_.data() + static_cast<size_t>(i) * lda_, K_);
        }
        return true;
    }
    for (int k = 0; k < K_; ++k) {
        for (int i = 0; i < M_; ++i) {
            h_A_sig[static_cast<size_t>(i) * K_ + k] =
                    a_host_[static_cast<size_t>(k) * lda_ + i];
        }
    }
    return true;
}

bool Case33GemmOnednn::run_gemm_panel_(int m_panel, int n_panel, int64_t offset_a_rows,
                                       int64_t offset_b_cols, int panel_tile_count,
                                       int panel_tile_cols, int tr_base, int tc_base,
                                       bool finish_queue, int *out_found) {
    if (!available_ || !kernel_) {
        return false;
    }
    const double trace_in = cp_now_sec();
    if (fused_jackpot_) {
        if (!found_buf_ || !bound_buf_) {
            return false;
        }
        if (!stage_found_bound_()) {   // normally already current (written once per job)
            return false;
        }
        const int zero = 0;
        if (!ocl_.write_buffer(found_buf_, &zero, sizeof(zero),
                               jackpot_found_flag_off(/*fused=*/true))) {
            return false;
        }
        const uint64_t zero_coords = 0;
        if (!ocl_.write_buffer(found_buf_, &zero_coords, sizeof(zero_coords),
                                    kJackpotFoundCoordsOff)) {
            return false;
        }
    } else if (!tile_xor_buf_) {
        return false;
    }

    // CP_ONEDNN_PANEL_WATCH=<ms> (debug): report panels slower than <ms> with their event timestamps
    // (queued -> submit -> start -> end; GPU times need CP_OCL_QUEUE_PROFILING=1).
    static const double watch_ms = [] {
        const char *v = std::getenv("CP_ONEDNN_PANEL_WATCH");
        return (v && v[0]) ? std::atof(v) : 0.0;
    }();
    // CP_ONEDNN_PANEL_TRACE=1 (debug; GPU times need CP_OCL_QUEUE_PROFILING=1): one stderr line per panel
    // with the GEMM's device start / end (ns, device clock) and the host times (s) at entry, after the
    // enqueue and after the wait, to measure the gaps between launches (the pipelined fused scan prints the
    // same lines). Profiling and these waits lengthen the synchronous loop's gaps (UHD 770: 48.40 vs 48.21 s).
    static const bool trace = [] {
        const char *v = std::getenv("CP_ONEDNN_PANEL_TRACE");
        return v && v[0] == '1';
    }();
    cl_event watch_ev = nullptr;
    const double watch_t0 = cp_now_sec();
    if (!enqueue_gemm_panel_(ocl_.queue, fused_jackpot_ ? nullptr : tile_xor_buf_, m_panel, n_panel,
                             offset_a_rows, offset_b_cols, panel_tile_count, panel_tile_cols,
                             tr_base, tc_base, 0, nullptr,
                             (watch_ms > 0 || trace) ? &watch_ev : nullptr)) {
        return false;
    }
    const double watch_t1 = cp_now_sec();
    if (finish_queue) {
        const cl_int err = clFinish(ocl_.queue);
        if (err != CL_SUCCESS) {
            std::fprintf(stderr, "[onednn] clFinish failed (%d): %s\n", err,
                         OpenClContext::error_string(err).c_str());
            if (watch_ev) clReleaseEvent(watch_ev);
            return false;
        }
    }
    if (watch_ev && trace) {
        const double trace_done = cp_now_sec();
        if (tr_base == 0 && tc_base == 0) {
            prep_.flush_trace();
        }
        clWaitForEvents(1, &watch_ev);
        cl_ulong st = 0, en = 0;
        clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_START, sizeof(st), &st, nullptr);
        clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_END, sizeof(en), &en, nullptr);
        std::fprintf(stderr, "[panel-trace] tr=%d tc=%d gpu_start=%llu gpu_end=%llu host_in=%.6f host_enq=%.6f host_done=%.6f\n",
                     tr_base, tc_base, static_cast<unsigned long long>(st), static_cast<unsigned long long>(en),
                     trace_in, watch_t1, trace_done);
    }
    if (watch_ev && watch_ms > 0) {
        const double watch_t2 = cp_now_sec();
        if ((watch_t2 - watch_t0) * 1e3 > watch_ms) {
            cl_ulong q = 0, sb = 0, st = 0, en = 0;
            cl_int status = 0;
            clGetEventInfo(watch_ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr);
            const bool prof =
                    clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_QUEUED, sizeof(q), &q, nullptr) == CL_SUCCESS &&
                    clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_SUBMIT, sizeof(sb), &sb, nullptr) == CL_SUCCESS &&
                    clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_START, sizeof(st), &st, nullptr) == CL_SUCCESS &&
                    clGetEventProfilingInfo(watch_ev, CL_PROFILING_COMMAND_END, sizeof(en), &en, nullptr) == CL_SUCCESS;
            std::fprintf(stderr,
                         "[onednn] SLOW panel tr=%d tc=%d: host enqueue %.3f s, wait %.3f s, status %d",
                         tr_base, tc_base, watch_t1 - watch_t0, watch_t2 - watch_t1, status);
            if (prof)
                std::fprintf(stderr, "; gpu queued->submit %.3f s, submit->start %.3f s, start->end %.3f s\n",
                             double(sb - q) * 1e-9, double(st - sb) * 1e-9, double(en - st) * 1e-9);
            else
                std::fprintf(stderr, " (no profiling: set CP_OCL_QUEUE_PROFILING=1)\n");
            std::fflush(stderr);
        }
    }
    if (watch_ev) {
        clReleaseEvent(watch_ev);
    }

    (void)out_found;
    return true;
}

bool Case33GemmOnednn::enqueue_gemm_panel_(cl_command_queue queue, cl_mem tile_xor, int m_panel,
                                           int n_panel, int64_t offset_a_rows,
                                           int64_t offset_b_cols, int panel_tile_count,
                                           int panel_tile_cols, int tr_base, int tc_base,
                                           cl_uint num_wait, const cl_event *wait,
                                           cl_event *done) {
    case5_ngen::LaunchBuffers bufs;
    bufs.a = a_buf_;
    bufs.b = b_buf_;
    bufs.c = c_buf_;
    bufs.tile_xor = tile_xor;
    bufs.offset_a = panel_offset_a_(offset_a_rows);
    bufs.offset_b = panel_offset_b_(offset_b_cols);
    bufs.offset_c = 0;
    bufs.lda = lda_;
    bufs.ldb = ldb_;
    bufs.ldc = ldc_;
    bufs.m = m_panel;
    bufs.n = n_panel;
    bufs.k = K_;
    bufs.tile_count = panel_tile_count;
    bufs.tile_cols = panel_tile_cols;
    bufs.xor_period = xor_period_;
    if (fused_jackpot_) {
        if (!info_.jackpotCoop && !ensure_host_scan_key_()) {   // key passed as kernel arguments
            return false;
        }
        std::memcpy(bufs.blake3_key_words, scan_jackpot_key_, sizeof(bufs.blake3_key_words));
        std::memcpy(bufs.blake3_bound_words, scan_jackpot_bound_, sizeof(bufs.blake3_bound_words));
        bufs.found_flag = found_buf_;
        bufs.tr_base = tr_base;
        bufs.tc_base = tc_base;
        // fpipe_args_staged_: the pipelined fused scan has already enqueued this panel's argument copy.
        if (info_.jackpotArgsInBuf && !fpipe_args_staged_) {
            // Wrap-GRF fused jackpot: the kernel reads this panel's tile arguments from the found buffer
            // (cooperative-path layout; the key before them is staged once at scan start).
            uint32_t args[4] = {static_cast<uint32_t>(panel_tile_cols), static_cast<uint32_t>(tr_base),
                                static_cast<uint32_t>(tc_base), static_cast<uint32_t>(panel_tile_count)};
            if (!ocl_.write_buffer(found_buf_, args, sizeof(args), kJackpotCoopArgsOff + 32)) {
                return false;
            }
        }
        if (info_.jackpotCoop) {
            // The kernel keeps only the tile_xor pointer: bind the found buffer to it and stage
            // this panel's tile arguments there (in-order queue: visible to this panel's kernel).
            // The key words before them were filled once at scan start (scan_for_share).
            uint32_t args[4] = {static_cast<uint32_t>(panel_tile_cols), static_cast<uint32_t>(tr_base),
                                static_cast<uint32_t>(tc_base), static_cast<uint32_t>(panel_tile_count)};
            if (!fpipe_args_staged_ &&
                !ocl_.write_buffer(found_buf_, args, sizeof(args), kJackpotCoopArgsOff + 32)) {
                return false;
            }
            if (info_.jackpotCoopAudit) {   // the audit may have reallocated the found buffer: restage the key
                if (!ensure_host_scan_key_() ||
                    !ocl_.write_buffer(found_buf_, scan_jackpot_key_, 32, kJackpotCoopArgsOff)) {
                    return false;
                }
            }
            if (info_.jackpotCoopAudit) {   // sentinel: an unwritten digest stays all-ones
                std::vector<uint32_t> fill(static_cast<size_t>(panel_tile_count) * 8, 0xFFFFFFFFu);
                if (!ocl_.write_buffer(found_buf_, fill.data(), fill.size() * sizeof(uint32_t),
                                       kJackpotCoopAuditOff)) {
                    return false;
                }
            }
            bufs.tile_xor = found_buf_;
        }
    }

    gemmstone::GEMMProblem problem;
    problem.Ta = problem.Ta_ext = info_.unsignedAB ? gemmstone::Type::u8 : gemmstone::Type::s8;
    problem.Tb = problem.Tb_ext = info_.unsignedAB ? gemmstone::Type::u8 : gemmstone::Type::s8;
    problem.Tc = problem.Tc_ext = gemmstone::Type::s32;
    problem.Ts = gemmstone::Type::f32;
    problem.alpha = 1;
    problem.beta = 0;
    problem.case5TileXor = true;
    problem.case5TileXorNop = false;
    problem.case5FuseJackpot = fused_jackpot_;
    problem.case5TileXorBlake3 = fused_jackpot_;
    problem.case5JackpotCoop = fused_jackpot_ && info_.jackpotCoop;   // coop keeps the tile_xor argument
    problem.A.layout = a_row_major_ ? gemmstone::MatrixLayout::T : gemmstone::MatrixLayout::N;
    problem.B.layout = b_row_major_ ? gemmstone::MatrixLayout::T : gemmstone::MatrixLayout::N;
    problem.C.layout = gemmstone::MatrixLayout::N;

    case5_ngen::LaunchDims dims =
            case5_ngen::compute_case5_launch_dims(info_, m_panel, n_panel);
    cl_int err = case5_ngen::bind_case5_kernel_args(kernel_, info_, problem, bufs, dims);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[onednn] clSetKernelArg failed (%d)\n", err);
        return false;
    }
    case5_ngen::apply_linear_order_launch_dims(info_, dims, m_panel, n_panel, K_);

    const size_t gws[2] = {dims.gws[0], dims.gws[1]};
    const size_t lws[2] = {dims.lws[0], dims.lws[1]};
    err = clEnqueueNDRangeKernel(queue, kernel_, 2, nullptr, gws, lws, num_wait, wait, done);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[onednn] enqueue failed (%d): %s\n", err,
                     OpenClContext::error_string(err).c_str());
        return false;
    }
    return true;
}

bool Case33GemmOnednn::debug_audit_tile_xor_panel_(int panel_tile_count, int panel_tile_cols,
                                                   int panel_tile_rows, int tr_base, int tc_base,
                                                   int row_batch, int col_batch) {
    if (!case5_ngen::case5_debug_tile_xor_zeros_enabled() || fused_jackpot_ || !tile_xor_buf_ ||
        panel_tile_count <= 0 || num_milestones_ <= 0) {
        return true;
    }

    static bool announced = false;
    if (!announced) {
        std::fprintf(stderr,
                     "[onednn] CASE5_DEBUG_TILE_XOR_ZEROS: auditing tile_xor before jackpot "
                     "(warn >= %.2f%% all-zero tiles per panel)\n",
                     case5_ngen::case5_debug_tile_xor_zero_warn_pct());
        std::fflush(stderr);
        announced = true;
    }

    const size_t words =
            static_cast<size_t>(tile_xor_words_()) * static_cast<size_t>(panel_tile_count);
    tile_xor_host_.resize(words);
    if (!ocl_.read_buffer(tile_xor_buf_, tile_xor_host_.data(), words * sizeof(uint32_t))) {
        std::fprintf(stderr, "[onednn] tile_xor zero audit: GPU readback failed\n");
        return false;
    }

    const case5_ngen::Case5TileXorZeroAudit audit = case5_ngen::audit_case5_tile_xor_zeros(
            tile_xor_host_.data(), tile_xor_host_.size(), tile_xor_words_(), panel_tile_count);
    case5_ngen::report_case5_tile_xor_zero_audit(audit, tr_base, tc_base, panel_tile_rows,
                                                 panel_tile_cols, row_batch, col_batch);
    return true;
}

bool Case33GemmOnednn::run_gpu_jackpot_panel_(int panel_tile_count, int panel_tile_cols,
                                              int tr_base, int tc_base, int *out_found,
                                              bool finish_queue) {
    if (!jackpot_ready_ || !jackpot_kernel_ || !tile_xor_buf_ || panel_tile_count <= 0) {
        return false;
    }
    if (!ensure_jackpot_bufs_()) {
        return false;
    }
    if (!enqueue_jackpot_panel_(ocl_.queue, tile_xor_buf_, panel_tile_count, panel_tile_cols,
                                tr_base, tc_base, 0, nullptr, nullptr)) {
        return false;
    }
    if (finish_queue) {
        const cl_int err = clFinish(ocl_.queue);
        if (err != CL_SUCCESS) {
            std::fprintf(stderr, "[onednn] jackpot clFinish failed (%d)\n", err);
            return false;
        }

        int found = 0;
        if (!ocl_.read_buffer(found_buf_, &found, sizeof(found),
                               jackpot_found_flag_off(/*fused=*/false))) {
            return false;
        }
        if (out_found) {
            *out_found = found;
        }
    }

    return true;
}

bool Case33GemmOnednn::enqueue_jackpot_panel_(cl_command_queue queue, cl_mem tile_xor,
                                              int panel_tile_count, int panel_tile_cols,
                                              int tr_base, int tc_base, cl_uint num_wait,
                                              const cl_event *wait, cl_event *done) {
    const int hash_mr = info_.xorSubM;
    const int hash_nr = info_.xorSubN;
    const int use_folded_msg = tile_xor_folded_() ? 1 : 0;
    const int jackpot_words = tile_xor_words_();
    cl_int err = CL_SUCCESS;
    int arg = 0;
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &tile_xor);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &jackpot_words);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &panel_tile_count);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &panel_tile_cols);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &tr_base);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &tc_base);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &hash_mr);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &hash_nr);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(int), &use_folded_msg);
    cl_mem key_buf = scan_key_dev_ ? prep_.a_key_buffer() : a_key_buf_;
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &key_buf);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &bound_buf_);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &found_buf_);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &out_rows_buf_);
    err |= clSetKernelArg(jackpot_kernel_, arg++, sizeof(cl_mem), &out_cols_buf_);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[onednn] jackpot clSetKernelArg failed (%d)\n", err);
        return false;
    }

    size_t local = 256;
    if (static_cast<size_t>(panel_tile_count) < local) {
        local = static_cast<size_t>(panel_tile_count);
    }
    while (local > 1 && (static_cast<size_t>(panel_tile_count) % local) != 0) {
        local >>= 1;
    }
    const size_t global = static_cast<size_t>(panel_tile_count);
    err = clEnqueueNDRangeKernel(queue, jackpot_kernel_, 1, nullptr, &global,
                                 local > 1 ? &local : nullptr, num_wait, wait, done);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "[onednn] jackpot enqueue failed (%d): %s\n", err,
                     OpenClContext::error_string(err).c_str());
        return false;
    }
    return true;
}

bool Case33GemmOnednn::run_gemm_jackpot_panel_(int m_panel, int n_panel, int64_t offset_a_rows,
                                               int64_t offset_b_cols, int panel_tile_count,
                                               int panel_tile_cols, int tr_base, int tc_base,
                                               int *out_found, int *out_t_rows, int *out_t_cols) {
    if (!run_gemm_panel_(m_panel, n_panel, offset_a_rows, offset_b_cols, panel_tile_count,
                         panel_tile_cols, tr_base, tc_base, /*finish_queue=*/true, nullptr)) {
        return false;
    }
    if (!fused_jackpot_) {
        const int panel_tile_rows =
                panel_tile_cols > 0 ? panel_tile_count / panel_tile_cols : 0;
        const int row_batch =
                info_.xorSubM > 0 ? m_panel / info_.xorSubM : 0;
        const int col_batch =
                info_.xorSubN > 0 ? n_panel / info_.xorSubN : 0;
        if (!debug_audit_tile_xor_panel_(panel_tile_count, panel_tile_cols, panel_tile_rows,
                                         tr_base, tc_base, row_batch, col_batch)) {
            return false;
        }
    }
    if (fused_jackpot_) {
        int found = 0;
        if (!ocl_.read_buffer(found_buf_, &found, sizeof(found),
                               jackpot_found_flag_off(/*fused=*/true))) {
            return false;
        }
        if (info_.jackpotCoopAudit) {
            panel_tile_cols_hint_ = panel_tile_cols;
            if (!coop_audit_panel_(panel_tile_count, tr_base, tc_base)) {
                return false;
            }
        }
        if (out_found) {
            *out_found = found ? 1 : 0;
        }
        if (found) {
            uint64_t packed_coords = 0;
            if (!ocl_.read_buffer(found_buf_, &packed_coords, sizeof(packed_coords),
                                   kJackpotFoundCoordsOff)) {
                return false;
            }
            const int t_rows = static_cast<int>(static_cast<uint32_t>(packed_coords));
            const int t_cols =
                    static_cast<int>(static_cast<uint32_t>(packed_coords >> 32));
            if (out_t_rows) {
                *out_t_rows = t_rows;
            }
            if (out_t_cols) {
                *out_t_cols = t_cols;
            }
        }
        return true;
    } else if (!run_gpu_jackpot_panel_(panel_tile_count, panel_tile_cols, tr_base, tc_base,
                                       out_found, true)) {
        return false;
    }
    if (out_found && *out_found) {
        if (out_t_rows && !ocl_.read_buffer(out_rows_buf_, out_t_rows, sizeof(int))) {
            return false;
        }
        if (out_t_cols && !ocl_.read_buffer(out_cols_buf_, out_t_cols, sizeof(int))) {
            return false;
        }
    }
    return true;
}

bool Case33GemmOnednn::ensure_coop_audit_buf_(int panel_tile_count) {
    if (coop_audit_tiles_ >= panel_tile_count) {
        return found_buf_ != nullptr;
    }
    if (found_buf_) {
        clReleaseMemObject(found_buf_);
        found_buf_ = nullptr;
    }
    const size_t bytes = kJackpotCoopAuditOff + static_cast<size_t>(panel_tile_count) * (32 + 64 + 64);
    found_buf_ = ocl_.alloc_buffer(bytes, CL_MEM_READ_WRITE);
    found_bound_valid_ = false;
    if (!found_buf_) {
        std::fprintf(stderr, "[coop audit] failed to allocate %zu bytes\n", bytes);
        return false;
    }
    coop_audit_tiles_ = panel_tile_count;
    // The bound words at +0 were written into the old buffer: restore them in the new one.
    return stage_found_bound_();
}

bool Case33GemmOnednn::stage_found_bound_() {
    if (found_bound_valid_ && std::memcmp(found_bound_val_, scan_jackpot_bound_, sizeof(found_bound_val_)) == 0) {
        return true;
    }
    found_bound_valid_ = false;
    if (!ocl_.write_buffer(found_buf_, scan_jackpot_bound_, sizeof(scan_jackpot_bound_), 0)) {
        return false;
    }
    std::memcpy(found_bound_val_, scan_jackpot_bound_, sizeof(found_bound_val_));
    found_bound_valid_ = true;
    return true;
}

bool Case33GemmOnednn::ensure_host_scan_key_() {
    if (scan_key_host_valid_) {
        return true;
    }
    if (!scan_key_dev_ || !prep_.a_key_buffer() ||
        !ocl_.read_buffer(prep_.a_key_buffer(), scan_jackpot_key_, sizeof(scan_jackpot_key_))) {
        return false;
    }
    scan_key_host_valid_ = true;
    return true;
}

bool Case33GemmOnednn::coop_audit_panel_(int panel_tile_count, int tr_base, int tc_base) {
    if (!ensure_host_scan_key_()) {
        return false;
    }
    const size_t n = static_cast<size_t>(panel_tile_count);
    std::vector<uint32_t> dig(n * 8), msg(n * 16), hmsg(n * 16);
    if (!ocl_.read_buffer(found_buf_, dig.data(), dig.size() * sizeof(uint32_t), kJackpotCoopAuditOff) ||
        !ocl_.read_buffer(found_buf_, msg.data(), msg.size() * sizeof(uint32_t),
                          kJackpotCoopAuditOff + n * 32) ||
        !ocl_.read_buffer(found_buf_, hmsg.data(), hmsg.size() * sizeof(uint32_t),
                          kJackpotCoopAuditOff + n * 96)) {
        return false;
    }
    int found = 0;
    if (!ocl_.read_buffer(found_buf_, &found, sizeof(found), jackpot_found_flag_off(true))) {
        return false;
    }
    size_t mismatch = 0, unwritten = 0, winners = 0, first_bad = n, xfer_bad = 0, hash_bad = 0;
    uint32_t snap_msg[16] = {}, snap_hmsg[16] = {}, snap_dig[8] = {}, snap_ref[8] = {};
    auto count = [&]() {
        mismatch = unwritten = winners = xfer_bad = hash_bad = 0;
        first_bad = n;
        for (size_t t = 0; t < n; ++t) {
            uint32_t ref[8];
            cp_jackpot::b3_compress64(scan_jackpot_key_, &msg[t * 16], ref);
            const bool xb = std::memcmp(&msg[t * 16], &hmsg[t * 16], 64) != 0;   // owner copy != hasher copy
            if (xb) ++xfer_bad;
            {
                uint32_t hh[8];
                cp_jackpot::b3_compress64(scan_jackpot_key_, &hmsg[t * 16], hh);
                if (std::memcmp(hh, &dig[t * 8], 32) != 0) ++hash_bad;         // digest != BLAKE3(hasher copy)
            }
            if (cp_jackpot::digest_beats_target(ref, scan_jackpot_bound_)) {
                ++winners;
            }
            bool blank = true;
            for (int w = 0; w < 8; ++w) {
                blank = blank && dig[t * 8 + w] == 0xFFFFFFFFu;
            }
            const bool mm = !blank && std::memcmp(ref, &dig[t * 8], 32) != 0;
            if (blank) ++unwritten;
            if (mm) ++mismatch;
            if ((blank || mm || xb) && first_bad == n) {
                first_bad = t;
                std::memcpy(snap_msg, &msg[t * 16], 64);
                std::memcpy(snap_hmsg, &hmsg[t * 16], 64);
                std::memcpy(snap_dig, &dig[t * 8], 32);
                std::memcpy(snap_ref, ref, 32);
            }
        }
    };
    count();
    if (mismatch || unwritten || xfer_bad || hash_bad) {
        // Pass 2: same host data again. Pass 3: re-read the device buffer. If either clears the
        // problem, the kernel output was fine and the host readback was not yet complete.
        const size_t m1 = mismatch, x1 = xfer_bad, h1 = hash_bad, u1 = unwritten, t1 = first_bad;
        count();
        std::fprintf(stderr, "[coop audit] pass1 mismatch=%zu xfer_bad=%zu hash_bad=%zu unwritten=%zu first=%zu | "
                             "pass2 mismatch=%zu xfer_bad=%zu hash_bad=%zu unwritten=%zu first=%zu\n",
                     m1, x1, h1, u1, t1, mismatch, xfer_bad, hash_bad, unwritten, first_bad);
        std::fprintf(stderr, "[coop audit] pass1 snapshot of tile %zu: owner %08x %08x .. %08x %08x | hasher %08x %08x .. %08x %08x | "
                             "H(owner) %08x.. gpu %08x..\n", t1, snap_msg[0], snap_msg[1], snap_msg[14], snap_msg[15],
                     snap_hmsg[0], snap_hmsg[1], snap_hmsg[14], snap_hmsg[15], snap_ref[0], snap_dig[0]);
        if (t1 < n) {
            std::fprintf(stderr, "[coop audit] now       of tile %zu: owner %08x %08x .. %08x %08x | hasher %08x %08x .. %08x %08x\n",
                         t1, msg[t1 * 16], msg[t1 * 16 + 1], msg[t1 * 16 + 14], msg[t1 * 16 + 15],
                         hmsg[t1 * 16], hmsg[t1 * 16 + 1], hmsg[t1 * 16 + 14], hmsg[t1 * 16 + 15]);
        }
        clFinish(ocl_.queue);
        if (ocl_.read_buffer(found_buf_, dig.data(), dig.size() * sizeof(uint32_t), kJackpotCoopAuditOff) &&
            ocl_.read_buffer(found_buf_, msg.data(), msg.size() * sizeof(uint32_t), kJackpotCoopAuditOff + n * 32) &&
            ocl_.read_buffer(found_buf_, hmsg.data(), hmsg.size() * sizeof(uint32_t), kJackpotCoopAuditOff + n * 96)) {
            count();
            std::fprintf(stderr, "[coop audit] pass3 (re-read) mismatch=%zu xfer_bad=%zu hash_bad=%zu unwritten=%zu first=%zu\n",
                         mismatch, xfer_bad, hash_bad, unwritten, first_bad);
        }
    }
    const bool ok = mismatch == 0 && unwritten == 0 && xfer_bad == 0 && hash_bad == 0
            && ((winners > 0) == (found != 0));
    std::fprintf(stderr,
                 "[coop audit] panel tr=%d tc=%d tiles=%d mismatch=%zu unwritten=%zu xfer_bad=%zu hash_bad=%zu winners=%zu found=%d%s\n",
                 tr_base, tc_base, panel_tile_count, mismatch, unwritten, xfer_bad, hash_bad, winners, found,
                 ok ? "" : "  FAIL");
    if (!ok && first_bad < n) {
        const size_t t = first_bad;
        std::fprintf(stderr, "[coop audit] first bad tile sid=%zu msg[0]=%08x gpu=%08x..%08x\n", t,
                     msg[t * 16], dig[t * 8], dig[t * 8 + 7]);
        // Position: panel tile (row, col); work group = 16 tile rows x (2 threads x 4 sub-tiles) cols.
        const int cols = panel_tile_cols_hint_ > 0 ? panel_tile_cols_hint_ : 1;
        const size_t tr = t / cols, tc = t % cols;
        const int lidM = int(tr % 16), lidN = int((tc % 8) / 4), fi = int(tc % 4);
        const int lidFlat = lidN * 16 + lidM, tileInWg = lidFlat * 4 + fi;
        std::fprintf(stderr, "[coop audit]   tile (%zu,%zu) wg (%zu,%zu) lidFlat=%d fi=%d tileInWg=%d "
                             "(hash thread %d lane %d at 8 lanes, %d/%d at 16)\n",
                     tr, tc, tr / 16, tc / 8, lidFlat, fi, tileInWg, tileInWg / 8, tileInWg % 8,
                     tileInWg / 16, tileInWg % 16);
        const bool stale = coop_audit_prev_msg_.size() == msg.size() &&
                std::memcmp(&coop_audit_prev_msg_[t * 16], &msg[t * 16], 64) == 0;
        std::fprintf(stderr, "[coop audit]   audit message slot %s the previous panel's\n",
                     stale ? "UNCHANGED since (stale copy: owner's audit store missed)" : "differs from");
        size_t match = n;
        for (size_t u = 0; u < n && match == n; ++u) {
            uint32_t h[8];
            cp_jackpot::b3_compress64(scan_jackpot_key_, &msg[u * 16], h);
            if (std::memcmp(h, &dig[t * 8], 32) == 0) match = u;
        }
        if (match < n)
            std::fprintf(stderr, "[coop audit]   GPU digest = BLAKE3 of tile %zu's message (mapping/slot error)\n", match);
        else
            std::fprintf(stderr, "[coop audit]   GPU digest matches no tile's message (corrupted message or digest)\n");
        bool zero = true;
        for (int w = 0; w < 16; ++w) zero = zero && msg[t * 16 + w] == 0;
        if (zero) std::fprintf(stderr, "[coop audit]   audit message is all zero\n");
        std::fprintf(stderr, "[coop audit]   owner copy : %08x %08x %08x %08x %08x %08x %08x %08x ...\n",
                     msg[t * 16], msg[t * 16 + 1], msg[t * 16 + 2], msg[t * 16 + 3], msg[t * 16 + 4],
                     msg[t * 16 + 5], msg[t * 16 + 6], msg[t * 16 + 7]);
        std::fprintf(stderr, "[coop audit]   hasher copy: %08x %08x %08x %08x %08x %08x %08x %08x ...\n",
                     hmsg[t * 16], hmsg[t * 16 + 1], hmsg[t * 16 + 2], hmsg[t * 16 + 3], hmsg[t * 16 + 4],
                     hmsg[t * 16 + 5], hmsg[t * 16 + 6], hmsg[t * 16 + 7]);
        uint32_t hh[8];
        cp_jackpot::b3_compress64(scan_jackpot_key_, &hmsg[t * 16], hh);
        std::fprintf(stderr, "[coop audit]   digest %s BLAKE3(hasher copy)\n",
                     std::memcmp(hh, &dig[t * 8], 32) == 0 ? "==" : "!=");
    }
    coop_audit_prev_msg_.swap(msg);
    return ok;
}

bool Case33GemmOnednn::scan_tile_xor_panel_host_(const uint32_t a_key8[8], const uint32_t bound[8],
                                            int panel_tile_rows, int panel_tile_cols,
                                            int panel_tile_count, int tr_base, int tc_base,
                                            int *out_found, int *out_t_rows, int *out_t_cols,
                                            uint64_t *out_tiles_scanned,
                                            const std::function<bool()> &should_cancel,
                                            const std::function<void(uint64_t)> &on_progress) {
    uint64_t tiles_scanned = out_tiles_scanned ? *out_tiles_scanned : 0;
    int found = 0;
    int hit_rows = -1;
    int hit_cols = -1;

    for (int tr = 0; tr < panel_tile_rows && !found; ++tr) {
        if (should_cancel && should_cancel()) {
            return false;
        }
        for (int tc = 0; tc < panel_tile_cols && !found; ++tc) {
            if (should_cancel && should_cancel()) {
                return false;
            }
            const size_t spatial_id =
                    static_cast<size_t>(tr) * static_cast<size_t>(panel_tile_cols) +
                    static_cast<size_t>(tc);

            // tile_xor is tile-major: a tile's words are contiguous (sid * words + w).
            uint32_t msg[cp_jackpot::kJackpotWords];
            if (tile_xor_folded_()) {
                for (int w = 0; w < folded_msg_words_; ++w) {
                    msg[w] = tile_xor_host_[case5_ngen::case5_tile_xor_index(
                            case5_ngen::kCase5TileXorLayout, w, folded_msg_words_,
                            static_cast<int>(spatial_id), panel_tile_count)];
                }
            } else {
                uint32_t milestone_xor[K_DIM / R_RANK];
                for (int ms = 0; ms < num_milestones_; ++ms) {
                    milestone_xor[ms] = tile_xor_host_[case5_ngen::case5_tile_xor_index(
                            case5_ngen::kCase5TileXorLayout, ms, num_milestones_,
                            static_cast<int>(spatial_id), panel_tile_count)];
                }
                cp_jackpot::fold_milestones(milestone_xor, num_milestones_, msg);
            }

            ++tiles_scanned;
            if (on_progress) {
                on_progress(tiles_scanned);
            }
            uint32_t digest[8];
            cp_jackpot::b3_compress64(a_key8, msg, digest);
            if (!cp_jackpot::digest_beats_target(digest, bound)) {
                continue;
            }

            const int lr = tr_base + tr;
            const int lc = tc_base + tc;

            found = 1;
            hit_rows = lr * info_.xorSubM;
            hit_cols = lc * info_.xorSubN;
        }
    }

    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles_scanned;
    }
    if (out_found && found) {
        *out_found = 1;
    }
    if (found) {
        if (out_t_rows) {
            *out_t_rows = hit_rows;
        }
        if (out_t_cols) {
            *out_t_cols = hit_cols;
        }
    }
    return true;
}

/* CASE5_PROFILE_SCAN=1: GPU timestamps of every GEMM / jackpot kernel of a pipelined attempt,
 * summarized once per attempt (busy, idle, overlap). Diagnostic only. */
static bool profile_scan_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("CASE5_PROFILE_SCAN");
        return v && v[0] && v[0] != '0';
    }();
    return on;
}

bool Case33GemmOnednn::try_init_esimd_() {
    const char *mode = intel_gemm_mode();
    const bool required = !std::strcmp(mode, "esimd");
    if (!std::strcmp(mode, "gemmstone")) {
        return false;
    }
    if (fused_jackpot_ || !a_row_major_ || b_row_major_) {
        if (required) {
            std::fprintf(stderr, "[onednn] ESIMD scan needs layout TN without --fused-jackpot\n");
        }
        return false;
    }
#ifdef _WIN32
    const std::string path = cp_ocl_kernel_dir() + "\\cp_esimd.dll";
#else
    const std::string path = cp_ocl_kernel_dir() + "/libcp_esimd.so";
#endif
    void *lib = esimd_dlopen(path);
    if (!lib) {
        if (required) {
            std::fprintf(stderr, "[onednn] cannot load %s\n", path.c_str());
        }
        return false;
    }
    auto version = reinterpret_cast<cp_esimd_abi_version_fn>(esimd_dlsym(lib, "cp_esimd_abi_version"));
    auto create = reinterpret_cast<cp_esimd_create_fn>(esimd_dlsym(lib, "cp_esimd_create"));
    void *panel = esimd_dlsym(lib, "cp_esimd_scan_panel");
    void *wait = esimd_dlsym(lib, "cp_esimd_wait");
    void *destroy = esimd_dlsym(lib, "cp_esimd_destroy");
    if (!version || !create || !panel || !wait || !destroy || version() != CP_ESIMD_ABI_VERSION) {
        std::fprintf(stderr, "[onednn] %s: missing symbols or ABI mismatch\n", path.c_str());
        esimd_dlclose(lib);
        return false;
    }
    CpEsimdInfo info{};
    char err[256] = {};
    CpEsimdScan *scan = create(ocl_.context, ocl_.device, ocl_.queue, &info, err, sizeof(err));
    if (!scan) {
        if (required) {
            std::fprintf(stderr, "[onednn] ESIMD scan unavailable: %s\n", err);
        }
        esimd_dlclose(lib);
        return false;
    }
    if ((info.exec_size != 8 && info.exec_size != 16) ||
        info.tile_m <= 0 || info.tile_m % CP_ESIMD_HASH_TILE != 0 ||
        info.tile_n <= 0 || info.tile_n % CP_ESIMD_HASH_TILE != 0) {
        reinterpret_cast<cp_esimd_destroy_fn>(destroy)(scan);
        esimd_dlclose(lib);
        return false;
    }
    esimd_found_ = ocl_.alloc_buffer(4 * sizeof(int), CL_MEM_READ_WRITE);
    if (!esimd_found_) {
        reinterpret_cast<cp_esimd_destroy_fn>(destroy)(scan);
        esimd_dlclose(lib);
        return false;
    }
    esimd_lib_ = lib;
    esimd_scan_ = scan;
    esimd_panel_fn_ = panel;
    esimd_wait_fn_ = wait;
    esimd_destroy_fn_ = destroy;
    esimd_es_ = info.exec_size;
    esimd_tile_m_ = info.tile_m;
    esimd_tile_n_ = info.tile_n;
    esimd_ = true;
    return true;
}

void Case33GemmOnednn::release_esimd_() {
    if (esimd_scan_) {
        reinterpret_cast<cp_esimd_destroy_fn>(esimd_destroy_fn_)(esimd_scan_);
        esimd_scan_ = nullptr;
    }
    if (esimd_found_) {
        clReleaseMemObject(esimd_found_);
        esimd_found_ = nullptr;
    }
    if (esimd_lib_) {
        esimd_dlclose(esimd_lib_);
        esimd_lib_ = nullptr;
    }
    esimd_ = false;
}

bool Case33GemmOnednn::scan_esimd_(const uint32_t *a_key, const uint32_t *bound,
                                   int *out_found, int *out_t_rows, int *out_t_cols,
                                   uint64_t *out_tiles_scanned,
                                   const std::function<bool()> &should_cancel,
                                   const std::function<void(uint64_t)> &on_progress) {
    uint32_t device_key[8];
    if (!a_key) {
        if (!ocl_.read_buffer(prep_.a_key_buffer(), device_key, sizeof(device_key))) {
            return false;
        }
        a_key = device_key;
    }
    int hit[4] = {};
    if (!ocl_.write_buffer(esimd_found_, hit, sizeof(hit))) {
        return false;
    }
    auto scan_panel = reinterpret_cast<cp_esimd_scan_panel_fn>(esimd_panel_fn_);
    uint64_t tiles = 0;
    for (int r = 0; r < hash_tile_rows_ && !hit[0]; r += row_period_batch_) {
        const int rows = std::min(row_period_batch_, hash_tile_rows_ - r);
        for (int c = 0; c < hash_tile_cols_ && !hit[0]; c += col_period_batch_) {
            if (should_cancel && should_cancel()) {
                return false;
            }
            const int cols = std::min(col_period_batch_, hash_tile_cols_ - c);
            void *done = nullptr;
            const int rc = scan_panel(esimd_scan_, a_buf_, b_buf_, esimd_found_,
                                      r * CP_ESIMD_HASH_TILE, c * CP_ESIMD_HASH_TILE,
                                      rows * CP_ESIMD_HASH_TILE, cols * CP_ESIMD_HASH_TILE,
                                      a_key, bound, &done);
            cl_event event = static_cast<cl_event>(done);
            // The next panel can write the same record, so complete this read first.
            const bool ok = rc == 0 && event &&
                    clEnqueueReadBuffer(ocl_.queue, esimd_found_, CL_TRUE, 0, sizeof(hit), hit,
                                        1, &event, nullptr) == CL_SUCCESS;
            if (event) {
                clReleaseEvent(event);
            }
            if (!ok) {
                reinterpret_cast<cp_esimd_wait_fn>(esimd_wait_fn_)(esimd_scan_);
                return false;
            }
            tiles += static_cast<uint64_t>(rows) * cols;
            if (on_progress) {
                on_progress(tiles);
            }
        }
    }
    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles;
    }
    if (hit[0]) {
        if (out_found) {
            *out_found = 1;
        }
        if (out_t_rows) {
            *out_t_rows = hit[1];
        }
        if (out_t_cols) {
            *out_t_cols = hit[2];
        }
    }
    return true;
}

bool Case33GemmOnednn::ensure_pipeline_(int panel_tile_count) {
    if (!pipe_queue_) {
        cl_int err = CL_SUCCESS;
        cl_command_queue_properties props = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
        if (profile_scan_enabled())
            props |= CL_QUEUE_PROFILING_ENABLE;
        pipe_queue_ = OpenClContext::create_queue(ocl_.context, ocl_.device, props, &err);
        if (!pipe_queue_ || err != CL_SUCCESS) {
            pipe_queue_ = nullptr;
            return false;
        }
    }
    if (pipe_tile_xor_[0] && pipe_tile_xor_[1] && pipe_tile_xor_cap_ >= panel_tile_count) {
        return true;
    }
    const size_t bytes = static_cast<size_t>(tile_xor_words_()) *
                         static_cast<size_t>(panel_tile_count) * sizeof(uint32_t);
    for (cl_mem &buf : pipe_tile_xor_) {
        if (buf) {
            clReleaseMemObject(buf);
        }
        buf = ocl_.alloc_buffer(bytes, CL_MEM_READ_WRITE);
        if (!buf) {
            return false;
        }
    }
    pipe_tile_xor_cap_ = panel_tile_count;
    return true;
}

/* GEMM panel i and the jackpot of panel i-1 overlap on an out-of-order queue:
 * jackpot i waits for GEMM i, GEMM i waits for the jackpot that last read its
 * tile_xor buffer (i-2), and the host only waits for panel i-1's found flag.
 * Returns 1 done, 0 error/cancel, -1 pipeline unavailable. */
int Case33GemmOnednn::scan_pipelined_(int *out_found, int *out_t_rows, int *out_t_cols,
                                      uint64_t *out_tiles_scanned,
                                      const std::function<bool()> &should_cancel,
                                      const std::function<void(uint64_t)> &on_progress) {
    struct Panel {
        int m, n, tile_count, tile_cols, tr_base, tc_base;
        int64_t off_a, off_b;
    };
    std::vector<Panel> panels;
    int max_tiles = 0;
    for (int rpi0 = 0; rpi0 < hash_tile_rows_; rpi0 += row_period_batch_) {
        const int row_batch = std::min(row_period_batch_, hash_tile_rows_ - rpi0);
        for (int cpi0 = 0; cpi0 < hash_tile_cols_; cpi0 += col_period_batch_) {
            const int col_batch = std::min(col_period_batch_, hash_tile_cols_ - cpi0);
            Panel p{};
            p.m = row_batch * info_.xorSubM;
            p.n = col_batch * info_.xorSubN;
            int tile_rows = 0;
            compute_tile_grid_(p.m, p.n, tile_rows, p.tile_cols, p.tile_count);
            p.tr_base = rpi0;
            p.tc_base = cpi0;
            p.off_a = static_cast<int64_t>(rpi0) * info_.xorSubM;
            p.off_b = static_cast<int64_t>(cpi0) * info_.xorSubN;
            max_tiles = std::max(max_tiles, p.tile_count);
            panels.push_back(p);
        }
    }
    if (panels.empty() || !ensure_pipeline_(max_tiles)) {
        return -1;
    }
    pipe_found_host_[0] = pipe_found_host_[1] = 0;

    auto release = [](cl_event &e) {
        if (e) {
            clReleaseEvent(e);
            e = nullptr;
        }
    };
    cl_event gemm_ev[2] = {}, jp_ev[2] = {}, rd_ev[2] = {};
    const size_t flag_off = jackpot_found_flag_off(/*fused=*/false);
    uint64_t tiles_scanned = 0;
    int found = 0;
    bool ok = true;
    const bool profile = profile_scan_enabled();
    std::vector<cl_event> prof_gemm, prof_jp;
    const auto host_t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < panels.size() && !found && ok; ++i) {
        if (should_cancel && should_cancel()) {
            ok = false;
            break;
        }
        const int s = static_cast<int>(i & 1);
        const Panel &p = panels[i];
        cl_event prev_reader = jp_ev[s];
        cl_event gemm_done = nullptr;
        if (!enqueue_gemm_panel_(pipe_queue_, pipe_tile_xor_[s], p.m, p.n, p.off_a, p.off_b,
                                 p.tile_count, p.tile_cols, p.tr_base, p.tc_base,
                                 prev_reader ? 1 : 0, prev_reader ? &prev_reader : nullptr,
                                 &gemm_done)) {
            ok = false;
            break;
        }
        release(jp_ev[s]);
        release(gemm_ev[s]);
        gemm_ev[s] = gemm_done;
        release(rd_ev[s]);
        // The jackpot flag is shared by both slots.
        const cl_event jackpot_wait[] = {gemm_ev[s], rd_ev[s ^ 1]};
        if (!enqueue_jackpot_panel_(pipe_queue_, pipe_tile_xor_[s], p.tile_count, p.tile_cols,
                                    p.tr_base, p.tc_base, i ? 2 : 1, jackpot_wait, &jp_ev[s]) ||
            clEnqueueReadBuffer(pipe_queue_, found_buf_, CL_FALSE, flag_off, sizeof(int),
                                &pipe_found_host_[s], 1, &jp_ev[s], &rd_ev[s]) != CL_SUCCESS) {
            ok = false;
            break;
        }
        if (profile) {
            clRetainEvent(gemm_ev[s]);
            clRetainEvent(jp_ev[s]);
            prof_gemm.push_back(gemm_ev[s]);
            prof_jp.push_back(jp_ev[s]);
        }
        clFlush(pipe_queue_);
        if (i >= 1) {
            const int ps = s ^ 1;
            if (clWaitForEvents(1, &rd_ev[ps]) != CL_SUCCESS) {
                ok = false;
                break;
            }
            tiles_scanned += static_cast<uint64_t>(panels[i - 1].tile_count);
            if (on_progress) {
                on_progress(tiles_scanned);
            }
            found = pipe_found_host_[ps] != 0;
        }
    }
    ok = clFinish(pipe_queue_) == CL_SUCCESS && ok;
    if (profile && !prof_gemm.empty()) {
        const double host_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - host_t0).count();
        struct Iv { cl_ulong s, e; int kind; };
        std::vector<Iv> iv;
        auto get = [&](cl_event ev, int kind) {
            cl_ulong s = 0, e = 0;
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(s), &s, nullptr);
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(e), &e, nullptr);
            iv.push_back({s, e, kind});
        };
        for (cl_event ev : prof_gemm) get(ev, 0);
        for (cl_event ev : prof_jp) get(ev, 1);
        double gemm_ms = 0, jp_ms = 0, gemm_max = 0, gemm_min = 1e30;
        for (const Iv &v : iv) {
            const double d = (v.e - v.s) * 1e-6;
            if (v.kind == 0) { gemm_ms += d; gemm_max = std::max(gemm_max, d); gemm_min = std::min(gemm_min, d); }
            else jp_ms += d;
        }
        std::vector<Iv> sorted = iv;
        std::sort(sorted.begin(), sorted.end(), [](const Iv &a, const Iv &b) { return a.s < b.s; });
        cl_ulong span_s = sorted.front().s, span_e = 0, cur_e = sorted.front().s;
        double busy_ms = 0;
        for (const Iv &v : sorted) {
            span_e = std::max(span_e, v.e);
            if (v.s > cur_e) { busy_ms += (v.e - v.s) * 1e-6; cur_e = v.e; }
            else if (v.e > cur_e) { busy_ms += (v.e - cur_e) * 1e-6; cur_e = v.e; }
        }
        const double span_ms = (span_e - span_s) * 1e-6;
        std::fprintf(stderr,
                     "[onednn] profile: panels=%zu host=%.1f ms gpu span=%.1f busy=%.1f idle=%.1f | "
                     "GEMM sum=%.1f (%.3f..%.3f ms) jackpot sum=%.1f overlap=%.1f ms\n",
                     prof_gemm.size(), host_s * 1e3, span_ms, busy_ms, span_ms - busy_ms, gemm_ms,
                     gemm_min, gemm_max, jp_ms, gemm_ms + jp_ms - busy_ms);
        for (cl_event ev : prof_gemm) clReleaseEvent(ev);
        for (cl_event ev : prof_jp) clReleaseEvent(ev);
    }
    if (ok && !found) {
        const int last = static_cast<int>((panels.size() - 1) & 1);
        ok = clWaitForEvents(1, &rd_ev[last]) == CL_SUCCESS;
        if (ok) {
            tiles_scanned += static_cast<uint64_t>(panels.back().tile_count);
            if (on_progress) {
                on_progress(tiles_scanned);
            }
            found = pipe_found_host_[last] != 0;
        }
    }
    for (int s = 0; s < 2; ++s) {
        release(gemm_ev[s]);
        release(jp_ev[s]);
        release(rd_ev[s]);
    }
    if (!ok) {
        return 0;
    }
    if (found) {
        if (out_t_rows && !ocl_.read_buffer(out_rows_buf_, out_t_rows, sizeof(int))) {
            return 0;
        }
        if (out_t_cols && !ocl_.read_buffer(out_cols_buf_, out_t_cols, sizeof(int))) {
            return 0;
        }
    }
    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles_scanned;
    }
    if (out_found) {
        *out_found = found;
    }
    return 1;
}

bool Case33GemmOnednn::ensure_fused_pipeline_(int panel_count) {
    if (!fpipe_zero_buf_) {
        fpipe_zero_buf_ = ocl_.alloc_buffer(16, CL_MEM_READ_WRITE);
        const uint32_t zero[4] = {};
        if (!fpipe_zero_buf_ || !ocl_.write_buffer(fpipe_zero_buf_, zero, sizeof(zero))) {
            return false;
        }
    }
    if (!fpipe_args_buf_ || fpipe_args_cap_ < panel_count) {
        if (fpipe_args_buf_) {
            clReleaseMemObject(fpipe_args_buf_);
        }
        fpipe_args_buf_ = ocl_.alloc_buffer(static_cast<size_t>(panel_count) * 16, CL_MEM_READ_WRITE);
        fpipe_args_host_.clear();   // the new buffer holds nothing yet
        if (!fpipe_args_buf_) {
            fpipe_args_cap_ = 0;
            return false;
        }
        fpipe_args_cap_ = panel_count;
    }
    for (void *&h : fpipe_host_) {
        if (!h && !(h = ocl_.read_host_alloc(16))) {
            return false;
        }
    }
    return true;
}

/* Fused jackpot with two panels in flight (the OpenCL backend's scheme). The synchronous loop finishes the
 * queue after every panel, reads the found flag and writes the next panel's resets and tile arguments, each a
 * transfer the host waits for: the GPU idles ~0.2-0.6 ms per panel boundary (more with queue profiling on).
 * 2026-11-19, mock mining against CASE5_PIPELINE=0: A770 +0.42% (gaps 1.34 -> 0.03 ms traced), UHD 770 +0.1%,
 * B580 neutral (-0.06% over 7 rounds: at its power cap the removed idle time comes back as clock). Here every
 * per-panel step is queued on the in-order queue without a host wait: the tile arguments of all panels are
 * uploaded when they change (they depend only on the sizes), each panel copies its 16 bytes to
 * found_buf_[96..111] and zeros the found flag / coordinates on the device, and found_buf_[32..47] (flag, pad,
 * coordinates) is read back asynchronously into a per-slot host block. The host waits only for the previous
 * panel's read, so the next panel is always queued behind the running one. After a hit the one panel already
 * queued runs to completion (no early-out in the kernel); its writes cannot reach the hit's snapshot.
 * Returns 1 done, 0 error/cancel, -1 not available (the synchronous loop runs instead). */
int Case33GemmOnednn::scan_fused_pipelined_(int *out_found, int *out_t_rows, int *out_t_cols,
                                            uint64_t *out_tiles_scanned,
                                            const std::function<bool()> &should_cancel,
                                            const std::function<void(uint64_t)> &on_progress) {
    struct Panel {
        int m, n, tile_count, tile_cols, tr_base, tc_base;
        int64_t off_a, off_b;
    };
    std::vector<Panel> panels;
    std::vector<uint32_t> args;
    for (int rpi0 = 0; rpi0 < hash_tile_rows_; rpi0 += row_period_batch_) {
        const int row_batch = std::min(row_period_batch_, hash_tile_rows_ - rpi0);
        for (int cpi0 = 0; cpi0 < hash_tile_cols_; cpi0 += col_period_batch_) {
            const int col_batch = std::min(col_period_batch_, hash_tile_cols_ - cpi0);
            Panel p{};
            p.m = row_batch * info_.xorSubM;
            p.n = col_batch * info_.xorSubN;
            int tile_rows = 0;
            compute_tile_grid_(p.m, p.n, tile_rows, p.tile_cols, p.tile_count);
            p.tr_base = rpi0;
            p.tc_base = cpi0;
            p.off_a = static_cast<int64_t>(rpi0) * info_.xorSubM;
            p.off_b = static_cast<int64_t>(cpi0) * info_.xorSubN;
            panels.push_back(p);
            args.insert(args.end(), {static_cast<uint32_t>(p.tile_cols), static_cast<uint32_t>(p.tr_base),
                                     static_cast<uint32_t>(p.tc_base), static_cast<uint32_t>(p.tile_count)});
        }
    }
    const bool args_in_buf = info_.jackpotCoop || info_.jackpotArgsInBuf;
    if (panels.empty() || !ensure_jackpot_bufs_() || !ensure_fused_pipeline_(static_cast<int>(panels.size()))) {
        return -1;
    }
    // The panel arguments depend only on the problem and panel sizes: upload them when they change (a
    // blocking write every attempt cost ~0.3 ms at the attempt boundary).
    if (args_in_buf && args != fpipe_args_host_) {
        fpipe_args_host_.clear();
        if (!ocl_.write_buffer(fpipe_args_buf_, args.data(), args.size() * sizeof(uint32_t))) {
            return 0;
        }
        fpipe_args_host_ = args;
    }

    static const bool trace = [] {   // CP_ONEDNN_PANEL_TRACE=1: same lines as the synchronous path
        const char *v = std::getenv("CP_ONEDNN_PANEL_TRACE");
        return v && v[0] == '1';
    }();
    auto release = [](cl_event &e) {
        if (e) {
            clReleaseEvent(e);
            e = nullptr;
        }
    };
    cl_event rd_ev[2] = {}, gemm_ev[2] = {};
    double host_in[2] = {}, host_enq[2] = {};
    uint64_t tiles_scanned = 0;
    int found = 0, found_rows = -1, found_cols = -1;
    bool ok = true;
    // Settles panel j (slot s): its read is complete. Returns false on a wait error.
    auto settle = [&](size_t j, int s) {
        if (clWaitForEvents(1, &rd_ev[s]) != CL_SUCCESS) {
            return false;
        }
        if (trace && gemm_ev[s]) {
            if (panels[j].tr_base == 0 && panels[j].tc_base == 0) {
                prep_.flush_trace();   // this attempt's prep kernels, before its first panel
            }
            cl_ulong st = 0, en = 0;
            clGetEventProfilingInfo(gemm_ev[s], CL_PROFILING_COMMAND_START, sizeof(st), &st, nullptr);
            clGetEventProfilingInfo(gemm_ev[s], CL_PROFILING_COMMAND_END, sizeof(en), &en, nullptr);
            std::fprintf(stderr, "[panel-trace] tr=%d tc=%d gpu_start=%llu gpu_end=%llu host_in=%.6f host_enq=%.6f host_done=%.6f\n",
                         panels[j].tr_base, panels[j].tc_base, static_cast<unsigned long long>(st),
                         static_cast<unsigned long long>(en), host_in[s], host_enq[s], cp_now_sec());
        }
        release(rd_ev[s]);
        release(gemm_ev[s]);
        tiles_scanned += static_cast<uint64_t>(panels[j].tile_count);
        if (on_progress) {
            on_progress(tiles_scanned);
        }
        uint32_t snap[4];
        std::memcpy(snap, fpipe_host_[s], sizeof(snap));
        if (snap[0] != 0) {
            found = 1;
            found_rows = static_cast<int>(snap[2]);
            found_cols = static_cast<int>(snap[3]);
        }
        return true;
    };

    fpipe_args_staged_ = args_in_buf;
    for (size_t i = 0; i < panels.size() && !found && ok; ++i) {
        if (should_cancel && should_cancel()) {
            ok = false;
            break;
        }
        const int s = static_cast<int>(i & 1);
        const Panel &p = panels[i];
        host_in[s] = cp_now_sec();
        // Device-side resets and this panel's tile arguments, queued behind the previous panel.
        ok = ocl_.copy_buffer(fpipe_zero_buf_, 0, found_buf_, jackpot_found_flag_off(/*fused=*/true), 4) &&
             ocl_.copy_buffer(fpipe_zero_buf_, 0, found_buf_, kJackpotFoundCoordsOff, 8) &&
             (!args_in_buf || ocl_.copy_buffer(fpipe_args_buf_, i * 16, found_buf_, kJackpotCoopArgsOff + 32, 16)) &&
             enqueue_gemm_panel_(ocl_.queue, nullptr, p.m, p.n, p.off_a, p.off_b, p.tile_count, p.tile_cols,
                                 p.tr_base, p.tc_base, 0, nullptr, trace ? &gemm_ev[s] : nullptr) &&
             ocl_.enqueue_read_async(found_buf_, jackpot_found_flag_off(/*fused=*/true), 16, fpipe_host_[s],
                                     &rd_ev[s]);
        host_enq[s] = cp_now_sec();
        if (!ok) {
            break;
        }
        clFlush(ocl_.queue);
        if (i >= 1) {
            ok = settle(i - 1, s ^ 1);
        }
    }
    if (ok && !found && rd_ev[(panels.size() - 1) & 1]) {
        ok = settle(panels.size() - 1, static_cast<int>((panels.size() - 1) & 1));
    }
    fpipe_args_staged_ = false;
    clFinish(ocl_.queue);   // the panel queued after a hit, and everything on error / cancel
    for (int s = 0; s < 2; ++s) {
        release(rd_ev[s]);
        release(gemm_ev[s]);
    }
    if (!ok) {
        return 0;
    }
    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles_scanned;
    }
    if (out_found) {
        *out_found = found;
    }
    if (found) {
        if (out_t_rows) {
            *out_t_rows = found_rows;
        }
        if (out_t_cols) {
            *out_t_cols = found_cols;
        }
    }
    return 1;
}

bool Case33GemmOnednn::scan_for_share(const uint32_t a_key8[8], const uint32_t bound[8],
                                      int *out_found, int *out_t_rows, int *out_t_cols,
                                      uint64_t *out_tiles_scanned,
                                      const std::function<bool()> &should_cancel,
                                      const std::function<void(uint64_t)> &on_progress) {
    if (!available_ || !bound) {   // a_key8 == nullptr: key on the device (see below)
        return false;
    }
    if (out_found) {
        *out_found = 0;
    }
    if (out_t_rows) {
        *out_t_rows = -1;
    }
    if (out_t_cols) {
        *out_t_cols = -1;
    }
    if (out_tiles_scanned) {
        *out_tiles_scanned = 0;
    }

    if (esimd_) {
        return scan_esimd_(a_key8, bound, out_found, out_t_rows, out_t_cols,
                           out_tiles_scanned, should_cancel, on_progress);
    }
    if (!jackpot_ready_) {
        return false;
    }
    if (!ensure_jackpot_bufs_()) {
        return false;
    }

    // a_key8 == nullptr: the key is the A noise seed the GPU prep left in prep_.a_key_buffer();
    // kernels read it there and host-side users fetch it on demand (ensure_host_scan_key_).
    scan_key_dev_ = (a_key8 == nullptr);
    scan_key_host_valid_ = !scan_key_dev_;
    if (scan_key_dev_) {
        if (!prep_ready_ || !prep_.a_key_buffer()) {
            return false;
        }
        // The separate jackpot pipeline reads the key on another queue: the prep must be complete. The fused
        // scan stays on the prep's in-order queue and does not wait.
        if (!fused_jackpot_ || !prep_async_enabled()) {
            clFinish(ocl_.queue);
        }
    } else {
        std::memcpy(scan_jackpot_key_, a_key8, sizeof(scan_jackpot_key_));
        if (!ocl_.write_buffer(a_key_buf_, a_key8, 8 * sizeof(uint32_t))) {
            return false;
        }
    }
    std::memcpy(scan_jackpot_bound_, bound, sizeof(scan_jackpot_bound_));

    // The bound follows the pool target: write the device copies only when it changed.
    if (!bound_buf_valid_ || std::memcmp(bound_buf_val_, bound, sizeof(bound_buf_val_)) != 0) {
        bound_buf_valid_ = false;
        if (!ocl_.write_buffer(bound_buf_, bound, 8 * sizeof(uint32_t))) {
            return false;
        }
        std::memcpy(bound_buf_val_, bound, sizeof(bound_buf_val_));
        bound_buf_valid_ = true;
    }
    if (fused_jackpot_) {
        if (!stage_found_bound_()) {   // found_buf_[0..31] holds the bound in fused mode
            return false;
        }
        if (info_.jackpotCoop || info_.jackpotArgsInBuf) {   // these kernels read their key from the found buffer
            const bool ok = scan_key_dev_
                    ? ocl_.copy_buffer(prep_.a_key_buffer(), 0, found_buf_, kJackpotCoopArgsOff, 32)
                    : ocl_.write_buffer(found_buf_, a_key8, 32, kJackpotCoopArgsOff);
            if (!ok) {
                return false;
            }
        }
    }
    // The fused loops reset the found flag before every panel; the separate jackpot flag is reset here.
    const int zero = 0;
    if ((!fused_jackpot_ || !prep_async_enabled()) &&
        !ocl_.write_buffer(found_buf_, &zero, sizeof(zero), jackpot_found_flag_off(fused_jackpot_))) {
        return false;
    }

    if (!fused_jackpot_ && pipeline_enabled() &&
        !case5_ngen::case5_debug_tile_xor_zeros_enabled()) {
        const int rc = scan_pipelined_(out_found, out_t_rows, out_t_cols, out_tiles_scanned,
                                       should_cancel, on_progress);
        if (rc >= 0) {
            return rc != 0;
        }
        /* rc < 0: pipeline resources unavailable, use the synchronous loop. */
    }
    // Fused jackpot: two panels in flight (CASE5_PIPELINE=0: synchronous loop). The coop audit reads every
    // panel's digests after it, so it keeps the synchronous loop.
    if (fused_jackpot_ && pipeline_enabled() && !info_.jackpotCoopAudit) {
        const int rc = scan_fused_pipelined_(out_found, out_t_rows, out_t_cols, out_tiles_scanned,
                                             should_cancel, on_progress);
        if (rc >= 0) {
            return rc != 0;
        }
    }

    const int row_periods = hash_tile_rows_;
    const int col_periods = hash_tile_cols_;
    const int total_tiles = hash_tile_rows_ * hash_tile_cols_;
    int found = 0;
    uint64_t tiles_scanned = 0;

    for (int rpi0 = 0; rpi0 < row_periods && !found; rpi0 += row_period_batch_) {
        if (should_cancel && should_cancel()) {
            return false;
        }

        int row_batch = row_period_batch_;
        if (rpi0 + row_batch > row_periods) {
            row_batch = row_periods - rpi0;
        }

        for (int cpi0 = 0; cpi0 < col_periods && !found; cpi0 += col_period_batch_) {
            if (should_cancel && should_cancel()) {
                return false;
            }

            int col_batch = col_period_batch_;
            if (cpi0 + col_batch > col_periods) {
                col_batch = col_periods - cpi0;
            }

            const int hash_mr = info_.xorSubM;
            const int hash_nr = info_.xorSubN;
            const int m_panel = row_batch * hash_mr;
            const int n_panel = col_batch * hash_nr;
            const int64_t offset_a_rows = static_cast<int64_t>(rpi0) * hash_mr;
            const int64_t offset_b_cols = static_cast<int64_t>(cpi0) * hash_nr;

            int panel_tile_rows = 0;
            int panel_tile_cols = 0;
            int panel_tile_count = 0;
            compute_tile_grid_(m_panel, n_panel, panel_tile_rows, panel_tile_cols, panel_tile_count);

            if (fused_jackpot_) {
                if (!ensure_jackpot_bufs_()) {
                    return false;
                }
                if (info_.jackpotCoopAudit && !ensure_coop_audit_buf_(panel_tile_count)) {
                    return false;
                }
            } else if (!ensure_panel_tile_xor_buf_(panel_tile_count)) {
                return false;
            }

            const int tr_base = rpi0;
            const int tc_base = cpi0;
            int panel_found = 0;
            int panel_t_rows = -1;
            int panel_t_cols = -1;
            if (!run_gemm_jackpot_panel_(m_panel, n_panel, offset_a_rows, offset_b_cols,
                                         panel_tile_count, panel_tile_cols, tr_base, tc_base,
                                         &panel_found, &panel_t_rows, &panel_t_cols)) {
                return false;
            }

            tiles_scanned += static_cast<uint64_t>(panel_tile_count);
            if (on_progress) {
                on_progress(tiles_scanned);
            }

            if (panel_found) {
                found = 1;
                if (out_t_rows) {
                    *out_t_rows = panel_t_rows;
                }
                if (out_t_cols) {
                    *out_t_cols = panel_t_cols;
                }
            }
        }
    }

    if (out_tiles_scanned) {
        *out_tiles_scanned = tiles_scanned;
    }
    if (out_found) {
        *out_found = found ? 1 : 0;
    }
    if (!found && tiles_scanned != static_cast<uint64_t>(total_tiles)) {
        std::fprintf(stderr,
                     "[onednn] incomplete scan: tiles %llu/%d (row_batch=%d col_batch=%d)\n",
                     static_cast<unsigned long long>(tiles_scanned), total_tiles, row_period_batch_,
                     col_period_batch_);
        return false;
    }
    return true;
}
