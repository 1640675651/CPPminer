#pragma once

#include "case32_gemm.hpp"
#include "cp_config.h"

#include <cstdint>
#include <functional>
#include <vector>

enum class Case33PrepackMode {
    Separate,     /* row-major noisy + persistent a_pre_/b_pre_ */
    ReuseScanBuf, /* row-major noisy + prepack swap into scan buffer */
    Fused,        /* noise injection directly into scan/prepack layout */
};

/* ISA preference for micro-kernel dispatch. */
enum class Case33Isa {
    Auto,    /* architecture-specific best ISA, else scalar */
    Avx512Vnni, /* prefer AVX512-VNNI (EVEX vpdpbusd); fall back if unavailable */
    AvxVnniInt8, /* AVX-VNNI-INT8 vpdpbssd 16x4 asm kernel: signed A, no u8s8 offset or
                  * B compensation (needs a build with the 16x4 assembly) */
    AvxVnni, /* prefer AVX-VNNI vpdpbusd; fall back if unavailable */
    Avx512Bw, /* prefer base AVX-512 (F+BW, zmm vpmaddubsw); fall back if unavailable */
    Avx2,    /* prefer AVX2 maddubs; fall back if unavailable */
    Sse,     /* force SSSE3 path (disable AVX2); tile via Case33SseTile */
    I8mm,    /* force AArch64 I8MM (smmla) path */
    DotProd, /* force AArch64 DotProd path */
    Neon,    /* force AArch64 Advanced SIMD path */
    Scalar,  /* force scalar reference ukernel */
};

/* SSSE3 register-tile shape inside the fixed 8x16 semantic/pack tile. */
enum class Case33SseTile {
    R4C8,  /* 4x8 (default): two row-halves x two col-groups */
    R8C8,  /* 8x8: both row-halves live across K for one col-group */
    R4C16, /* 4x16: one row-half x all 16 cols (better A reuse) */
};

// Case 3.3: Case 3.2 8x16 ukernel + milestoned tile XOR over 16x16 hash tiles
// (CP_TILE_LAYOUT_CONTIGUOUS_16x16): two vertically adjacent 8x16 micro tiles, or four
// 16x4 column quarters with the 16x4 kernels.
// tile_xor[milestone * tile_count + spatial_tile_id], spatial ids over 16x16 tiles.
// Pearl jackpot milestones are every R_RANK along K (GEMM KR may be larger).
struct Case33GemmXor {
    static constexpr int kNumMilestones = K_DIM / R_RANK;
    static constexpr int kMR = Case32Gemm::kMR;
    static constexpr int kNR = Case32Gemm::kNR;
    static constexpr int kKR = Case32Gemm::kKR;
    /* Hash tile: rows/cols of C whose cells XOR into one word per milestone. */
    static constexpr int kTileRows = 2 * kMR;
    static constexpr int kTileCols = kNR;
    static constexpr int kMacroM = Case32Gemm::kMacroM;
    static constexpr int kMacroN = Case32Gemm::kMacroN;
    static constexpr int kPackRank = 4;

    static_assert(K_DIM % R_RANK == 0, "K must be a multiple of noise rank");
    static_assert(R_RANK % kPackRank == 0, "noise rank must be a multiple of pack rank");
    static_assert(kKR == R_RANK, "GEMM KR must equal pearl noise rank");
    static_assert(kNumMilestones == K_DIM / kKR, "one milestone per KR panel");

    void set_int8_mode(Case32Int8Mode mode) { int8_mode_ = mode; }
    /* Fused B prep (prepare_job_b with a noise seed) given b_signal = NULL: every signal byte is
     * this value, so a constant signal B^T (64 for constant-64 signals) needs no n x K buffer. */
    void set_b_signal_fill(int8_t v) { b_signal_fill_ = v; }
    void set_prepack_mode(Case33PrepackMode mode) { prepack_mode_ = mode; }
    Case33PrepackMode prepack_mode() const { return prepack_mode_; }
    void set_inplace_prepack(bool on) {
        prepack_mode_ = on ? Case33PrepackMode::ReuseScanBuf : Case33PrepackMode::Separate;
    }
    bool inplace_prepack() const {
        return prepack_mode_ != Case33PrepackMode::Separate;
    }

    void set_isa(Case33Isa isa) { isa_pref_ = isa; }
    void set_sse_tile(Case33SseTile tile) { sse_tile_ = tile; }
    Case33Isa isa() const { return isa_pref_; }
    Case33Isa isa_used() const { return isa_used_; }
    /* True when the resolved ISA runs the u8s8 fast path, i.e. A is packed with
     * the +128 offset and B carries compensation sums. ARM kernels are s8s8. */
    bool fast_u8s8_active() const { return use_fast_u8s8_(); }
    /* True when a 16x4 assembly kernel (Case 3.5 port) runs: AVX-VNNI u8s8 or AVX-VNNI-INT8.
     * Packed B is then quarter-major (each 4-column slice contiguous over K), and each kernel
     * call XORs its 16x4 block straight into its 16x16 hash tile's milestone words. */
    bool tile16x4_active() const;
    Case33SseTile sse_tile() const { return sse_tile_; }
    /* Resolve the requested ISA against compiled and runtime capabilities. */
    bool resolve_runtime_isa();
    const char *simd_error() const { return simd_error_; }

    bool init(int M, int N, int K, const int8_t *a, const int8_t *b);
    /* Zero-B CPU: B once per job, A each attempt. */
    bool prepare_job_b(int M, int N, int K, std::vector<int8_t> *b_buf,
                       const int8_t *b_signal, const uint8_t *b_noise_seed, int rank);
    bool prepare_attempt_a(std::vector<int8_t> *a_buf, const int8_t *a_signal,
                           const uint8_t *a_noise_seed, int rank);
    void reset();

    bool available() const { return available_; }

    void run();
    void run_gemm_only();

    /* on_tile gets each 16x16 hash tile's milestone words and its first row and column. */
    bool scan_tiles(const std::function<bool(const uint32_t *milestone_xor, int t_rows,
                                             int t_cols)> &on_tile,
                    const std::function<bool()> &should_cancel = {});

    const std::vector<uint32_t> &tile_xor() const { return tile_xor_; }
    const char *backend() const { return backend_; }
    int num_threads() const { return num_threads_; }
    size_t tile_count() const { return tile_count_; }
    int tile_cols() const { return tile_cols_; }

private:
    bool setup_dims_(int M, int N, int K);
    /* u8 x s8 kernels: FastU8S8 (A + 128, compensated) or RawU8S8 (A as is). */
    bool use_fast_u8s8_() const {
        return (int8_mode_ == Case32Int8Mode::FastU8S8 ||
                int8_mode_ == Case32Int8Mode::RawU8S8) &&
               (isa_used_ == Case33Isa::Avx512Vnni || isa_used_ == Case33Isa::AvxVnni ||
                isa_used_ == Case33Isa::Avx512Bw || isa_used_ == Case33Isa::Avx2 ||
                isa_used_ == Case33Isa::Sse);
    }
    /* The u8s8 kernels with A + 128 at prepack and the 128 * sum(B) compensation. */
    bool offset_u8s8_() const {
        return use_fast_u8s8_() && int8_mode_ == Case32Int8Mode::FastU8S8;
    }
    const int32_t *b_comp_or_null_() const {
        return b_comp_ms_.empty() ? nullptr : b_comp_ms_.data();
    }
    void update_backend_label_();
    bool fused_noisy_prepack_a_(const int8_t *a_signal, const uint8_t *a_noise_seed,
                                int rank, std::vector<int8_t> *scan);
    bool fused_noisy_prepack_b_(const int8_t *b_signal, const uint8_t *b_noise_seed,
                                int rank, std::vector<int8_t> *scan);

    bool available_ = false;
    bool b_job_ready_ = false;
    Case33PrepackMode prepack_mode_ = Case33PrepackMode::Separate;
    const char *backend_ = "unavailable";
    int num_threads_ = 1;
    Case32Int8Mode int8_mode_ = Case32Int8Mode::FastU8S8;
    int8_t b_signal_fill_ = 0;
    Case33Isa isa_pref_ = Case33Isa::Auto;
    Case33Isa isa_used_ = Case33Isa::Scalar;
    Case33SseTile sse_tile_ = Case33SseTile::R4C8;

    int M_ = 0;
    int N_ = 0;
    int K_ = 0;
    int milestone_k_ = 0;
    int blocks_per_milestone_ = 0;
    int tile_cols_ = 0;
    int blocks_k_ = 0;
    int macro_rows_ = 0;
    int macro_cols_ = 0;
    size_t tile_count_ = 0;

    int8_t *a_scan_ = nullptr;
    int8_t *b_scan_ = nullptr;
    std::vector<int8_t> a_pre_;
    std::vector<int8_t> b_pre_;
    /* u8s8: -128 * sum(B) per [milestone][column]; with the 16x4 kernel instead its
     * subtracted corrections, 128 * sum(B) per [16-col tile][4-col quarter][milestone][4]. */
    std::vector<int32_t> b_comp_ms_;
    std::vector<uint32_t> tile_xor_;
    char backend_buf_[192] = {};
    char simd_error_[160] = {};
};

int case33_test_inplace_prepack(int M, int N, int K);
int case33_test_fused_prepack(int M, int N, int K, int rank);
/* Compare every compiled/runtime-supported SIMD implementation with scalar. */
int case33_test_simd_parity();
