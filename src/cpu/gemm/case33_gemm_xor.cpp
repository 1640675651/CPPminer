#include "case33_gemm_xor.hpp"
#include "case33_cpu_features.hpp"
#include "case33_gemm_xor_dotprod.hpp"
#include "case33_gemm_xor_i8mm.hpp"
#include "case33_gemm_xor_neon.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__i386__) || defined(__x86_64__)
#define CASE33_X86 1
#include "case33_gemm_xor_avx512vnni.hpp"
#include "case33_gemm_xor_avx512bw.hpp"
#include "case33_gemm_xor_avxvnni.hpp"
#include "case33_gemm_xor_avx2.hpp"
#include "case33_gemm_xor_ssse3.hpp"
#else
#define CASE33_X86 0
#endif

#include "cp_job_ctrl.h"
#include "cp_noise.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

constexpr int kMR = Case33GemmXor::kMR;
constexpr int kNR = Case33GemmXor::kNR;
constexpr int kKR = Case33GemmXor::kKR;
constexpr int kTileRows = Case33GemmXor::kTileRows;
constexpr int kTileCols = Case33GemmXor::kTileCols;
static_assert(kTileRows == 2 * kMR && kTileCols == kNR,
              "16x16 hash tile = two vertically adjacent 8x16 micro tiles");
constexpr int kMacroM = Case33GemmXor::kMacroM;
constexpr int kMacroN = Case33GemmXor::kMacroN;
constexpr int kMicroPerMacroM = kMacroM / kMR;
constexpr int kMicroPerMacroN = kMacroN / kNR;
constexpr int kNumMilestones = Case33GemmXor::kNumMilestones;
constexpr int kPanelA = kKR * kMR;
constexpr int kPanelB = kKR * kNR;
constexpr int kColsPerGroup = 8;
constexpr int kRank = 4;
constexpr int kKGroups = kKR / kRank;

bool resolve_isa(Case33Isa pref, Case33Isa *out, char *error, size_t error_size) {
    const Case33CpuFeatures features = case33_detect_cpu_features();
    const bool avx512_vnni = CASE33_X86 && features.avx512_vnni;
    const bool avx_vnni = CASE33_X86 && features.avx_vnni;
    /* AVX-VNNI-INT8 only has the 16x4 assembly kernel. */
#if defined(CP_HAVE_AVXVNNI_16X4_ASM)
    const bool avx_vnni_int8_built = true;
#else
    const bool avx_vnni_int8_built = false;
#endif
    const bool avx_vnni_int8 = avx_vnni_int8_built && CASE33_X86 && features.avx_vnni_int8;
    const bool avx512_bw = CASE33_X86 && features.avx512_bw;
    const bool avx2 = CASE33_X86 && features.avx2;
    const bool ssse3 = CASE33_X86 && features.ssse3;
    /* Without CP_HAVE_I8MM_KERNEL the I8MM TU is an empty stub (MSVC or NO_I8MM=ON),
     * so it must never be selected. */
#if defined(CP_HAVE_I8MM_KERNEL)
    const bool i8mm_built = true;
#else
    const bool i8mm_built = false;
#endif
    const bool i8mm = i8mm_built && case33_is_aarch64_build() && features.i8mm;
    const bool dotprod = case33_is_aarch64_build() && features.dotprod;
    const bool neon = case33_is_aarch64_build() && features.neon;
    switch (pref) {
    case Case33Isa::Avx512Vnni:
        if (avx512_vnni) { *out = Case33Isa::Avx512Vnni; return true; }
        break;
    case Case33Isa::AvxVnniInt8:
        if (avx_vnni_int8) { *out = Case33Isa::AvxVnniInt8; return true; }
        break;
    case Case33Isa::AvxVnni:
        if (avx_vnni) { *out = Case33Isa::AvxVnni; return true; }
        break;
    case Case33Isa::Avx512Bw:
        if (avx512_bw) { *out = Case33Isa::Avx512Bw; return true; }
        break;
    case Case33Isa::Avx2:
        if (avx2) { *out = Case33Isa::Avx2; return true; }
        break;
    case Case33Isa::Sse:
        if (ssse3) { *out = Case33Isa::Sse; return true; }
        break;
    case Case33Isa::I8mm:
        if (i8mm) { *out = Case33Isa::I8mm; return true; }
        break;
    case Case33Isa::DotProd:
        if (dotprod) { *out = Case33Isa::DotProd; return true; }
        break;
    case Case33Isa::Neon:
        if (neon) { *out = Case33Isa::Neon; return true; }
        break;
    case Case33Isa::Scalar:
        *out = Case33Isa::Scalar;
        return true;
    case Case33Isa::Auto:
    default:
        if (avx512_vnni) *out = Case33Isa::Avx512Vnni;
        else if (avx_vnni_int8) *out = Case33Isa::AvxVnniInt8;
        else if (avx_vnni) *out = Case33Isa::AvxVnni;
        else if (avx512_bw) *out = Case33Isa::Avx512Bw;
        else if (avx2) *out = Case33Isa::Avx2;
        else if (ssse3) *out = Case33Isa::Sse;
        else if (i8mm) *out = Case33Isa::I8mm;
        else if (dotprod) *out = Case33Isa::DotProd;
        else if (neon) *out = Case33Isa::Neon;
        else *out = Case33Isa::Scalar;
        return true;
    }
    if (pref == Case33Isa::AvxVnniInt8 && !avx_vnni_int8_built) {
        std::snprintf(error, error_size,
                      "AVX-VNNI-INT8 kernel not compiled into this build (its 16x4 assembly "
                      "is built for 64-bit MSVC and ELF targets only)");
        return false;
    }
    if (pref == Case33Isa::I8mm && !i8mm_built) {
        std::snprintf(error, error_size,
                      "I8MM kernel not compiled into this build (built with NO_I8MM=ON, "
                      "or MSVC)");
        return false;
    }
    std::snprintf(error, error_size, "requested SIMD ISA is unavailable on this build or CPU");
    return false;
}

int detect_thread_count() {
#if defined(_OPENMP)
    const int n = omp_get_max_threads();
    return n > 0 ? n : 1;
#else
    return 1;
#endif
}

/* I8MM consumes two rows (or two B columns) of eight signed bytes per vector.
 * Write this order directly from row-major inputs, once per packed panel. */
void pack_i8mm_group(const int8_t *src, int K, int8_t *dst) {
    static_assert(kMR == 8 && kColsPerGroup == 8 && kKR % 8 == 0);
    for (int k = 0; k < kKR; k += 8) {
        for (int r = 0; r < 8; ++r) {
            std::memcpy(dst + k * 8 + r * 8, src + static_cast<size_t>(r) * K + k, 8);
        }
    }
}

void pack_a_panel(const int8_t *a, int row0, int k_base, int K, int8_t *a_tile,
                  bool offset_a128, bool i8mm) {
    if (i8mm) {
        pack_i8mm_group(a + static_cast<size_t>(row0) * K + k_base, K, a_tile);
        return;
    }
    constexpr int kRowsPerVector = 8;
    for (int rg = 0; rg < kMR / kRowsPerVector; ++rg) {
        for (int kg = 0; kg < kKR / kRank; ++kg) {
            int8_t *dst = a_tile + (rg * (kKR / kRank) + kg) * 32;
            for (int r = 0; r < kRowsPerVector; ++r) {
                for (int ko = 0; ko < kRank; ++ko) {
                    int8_t v =
                            a[static_cast<size_t>(row0 + rg * kRowsPerVector + r) *
                                      static_cast<size_t>(K) +
                              static_cast<size_t>(k_base + kg * kRank + ko)];
                    if (offset_a128) {
                        v = static_cast<int8_t>(static_cast<uint8_t>(v) + 128u);
                    }
                    dst[r * kRank + ko] = v;
                }
            }
        }
    }
}

void pack_b_panel(const int8_t *b, int col0, int k_base, int K, int8_t *b_tile,
                  bool i8mm) {
    if (i8mm) {
        for (int jg = 0; jg < kNR / kColsPerGroup; ++jg) {
            const size_t col = static_cast<size_t>(col0 + jg * kColsPerGroup);
            pack_i8mm_group(b + col * K + k_base, K, b_tile + jg * kColsPerGroup * kKR);
        }
        return;
    }
    constexpr int kKGroups = kKR / kRank;
    for (int jg = 0; jg < kNR / kColsPerGroup; ++jg) {
        for (int kg = 0; kg < kKGroups; ++kg) {
            int8_t *dst = b_tile + (jg * kKGroups + kg) * 32;
            for (int c = 0; c < kColsPerGroup; ++c) {
                for (int ko = 0; ko < kRank; ++ko) {
                    dst[c * kRank + ko] =
                            b[static_cast<size_t>(k_base + kg * kRank + ko) +
                              static_cast<size_t>(col0 + jg * kColsPerGroup + c) *
                                      static_cast<size_t>(K)];
                }
            }
        }
    }
}

void prepack_a_all(const int8_t *a, int M, int K, int blocks_k, bool offset_a128,
                   std::vector<int8_t> *out, bool i8mm = false) {
    const int tile_rows = M / kMR;
    out->assign(static_cast<size_t>(tile_rows) * static_cast<size_t>(blocks_k) *
                        static_cast<size_t>(kPanelA),
                0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int tr = 0; tr < tile_rows; ++tr) {
        for (int kb = 0; kb < blocks_k; ++kb) {
            const size_t idx =
                    (static_cast<size_t>(tr) * static_cast<size_t>(blocks_k) +
                     static_cast<size_t>(kb)) *
                    static_cast<size_t>(kPanelA);
            pack_a_panel(a, tr * kMR, kb * kKR, K, out->data() + idx, offset_a128, i8mm);
        }
    }
}

void prepack_b_all(const int8_t *b, int N, int K, int blocks_k, int tile_cols,
                   std::vector<int8_t> *out, bool i8mm = false) {
    out->assign(static_cast<size_t>(tile_cols) * static_cast<size_t>(blocks_k) *
                        static_cast<size_t>(kPanelB),
                0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int tc = 0; tc < tile_cols; ++tc) {
        for (int kb = 0; kb < blocks_k; ++kb) {
            const size_t idx =
                    (static_cast<size_t>(tc) * static_cast<size_t>(blocks_k) +
                     static_cast<size_t>(kb)) *
                    static_cast<size_t>(kPanelB);
            pack_b_panel(b, tc * kNR, kb * kKR, K, out->data() + idx, i8mm);
        }
    }
}

const char *prepack_mode_tag(Case33PrepackMode mode) {
    switch (mode) {
    case Case33PrepackMode::ReuseScanBuf:
        return " reuse-scan";
    case Case33PrepackMode::Fused:
        return " fused-prepack";
    default:
        return "";
    }
}

const char *sse_tile_name(Case33SseTile tile) {
    switch (tile) {
    case Case33SseTile::R8C8: return "8x8regs";
    case Case33SseTile::R4C16: return "4x16regs";
    case Case33SseTile::R4C8:
    default: return "4x8regs";
    }
}

void compute_b_compensation_milestones(const int8_t *b, int K, int N, int num_milestones,
                                       int milestone_k, std::vector<int32_t> *out) {
    out->assign(static_cast<size_t>(num_milestones) * static_cast<size_t>(N), 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int ms = 0; ms < num_milestones; ++ms) {
        const int k0 = ms * milestone_k;
        for (int j = 0; j < N; ++j) {
            int32_t sum = 0;
            for (int k = k0; k < k0 + milestone_k; ++k) {
                sum += static_cast<int32_t>(
                        b[static_cast<size_t>(k) + static_cast<size_t>(j) * K]);
            }
            (*out)[static_cast<size_t>(ms) * static_cast<size_t>(N) +
                   static_cast<size_t>(j)] = -128 * sum;
        }
    }
}

/* XOR of one 8x16 micro tile (half of a 16x16 hash tile). */
uint32_t xor_tile(const int32_t *tile_c) {
    uint32_t x = 0u;
    for (int i = 0; i < kMR * kNR; ++i) {
        x ^= static_cast<uint32_t>(tile_c[i]);
    }
    return x;
}

void scalar_panel_accum(const int8_t *a_tile, const int8_t *b_tile, int32_t *vals,
                        bool use_fast_u8s8) {
    (void)use_fast_u8s8;
    for (int j = 0; j < kNR; ++j) {
        for (int i = 0; i < kMR; ++i) {
            for (int kg = 0; kg < kKGroups; ++kg) {
                for (int ko = 0; ko < kRank; ++ko) {
                    const size_t a_idx =
                            static_cast<size_t>(kg) * 32 + static_cast<size_t>(i * kRank + ko);
                    const int32_t a = static_cast<int32_t>(a_tile[a_idx]);
                    const size_t b_idx =
                            (static_cast<size_t>(j / kColsPerGroup) *
                                             static_cast<size_t>(kKGroups) +
                             static_cast<size_t>(kg)) *
                                            32 +
                            static_cast<size_t>(j % kColsPerGroup) * 4 +
                            static_cast<size_t>(ko);
                    vals[j * kMR + i] += a * static_cast<int32_t>(b_tile[b_idx]);
                }
            }
        }
    }
}

void scalar_micro_gemm_xor_fused_k(const int8_t *a_base, const int8_t *b_base, int blocks_k,
                                   int blocks_per_milestone, int num_milestones, int N,
                                   int global_col0, size_t spatial_tile_id, size_t tile_count,
                                   const int32_t *b_comp_ms, bool use_fast_u8s8,
                                   bool xor_after_milestone, uint32_t *tile_xor_out) {
    /* Cumulative C tile (never cleared). One KR panel == one milestone. */
    int32_t vals[kNR * kMR] = {};
    int ms = 0;
    (void)blocks_per_milestone;

    for (int kb = 0; kb < blocks_k; ++kb) {
        scalar_panel_accum(a_base + static_cast<size_t>(kb) * kPanelA,
                           b_base + static_cast<size_t>(kb) * kPanelB, vals, use_fast_u8s8);

        if (use_fast_u8s8 && b_comp_ms) {
            const int32_t *b_comp_slice =
                    b_comp_ms + static_cast<size_t>(ms) * static_cast<size_t>(N);
            for (int j = 0; j < kNR; ++j) {
                const int32_t comp = b_comp_slice[global_col0 + j];
                for (int i = 0; i < kMR; ++i) {
                    vals[j * kMR + i] += comp;
                }
            }
        }
        if (xor_after_milestone) {
            tile_xor_out[static_cast<size_t>(ms) * tile_count + spatial_tile_id] =
                    xor_tile(vals);
        }
        ++ms;
    }
    (void)num_milestones;
}



void micro_gemm_xor_fused_k(const int8_t *a_base, const int8_t *b_base, int blocks_k,
                            int blocks_per_milestone, int num_milestones, int N,
                            int global_col0, size_t spatial_tile_id, size_t tile_count,
                            const int32_t *b_comp_ms, bool use_fast_u8s8, Case33Isa isa,
                            Case33SseTile sse_tile, bool xor_after_milestone,
                            uint32_t *tile_xor_out) {
#if CASE33_X86
    if (isa == Case33Isa::Avx512Vnni) {
        case33_avx512vnni_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                                 num_milestones, N, global_col0,
                                                 spatial_tile_id, tile_count, b_comp_ms,
                                                 use_fast_u8s8, xor_after_milestone,
                                                 tile_xor_out);
        return;
    }
    if (isa == Case33Isa::AvxVnni) {
        case33_avxvnni_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                              num_milestones, N, global_col0, spatial_tile_id,
                                              tile_count, b_comp_ms, use_fast_u8s8,
                                              xor_after_milestone, tile_xor_out);
        return;
    }
    /* AVX512-BW only has a two-tile (zmm 16x16) kernel; single tiles (pair disabled via
     * CP_AVX512_PAIR=0, odd tail) run the AVX2 kernel, which every AVX512BW CPU supports. */
    if (isa == Case33Isa::Avx2 || isa == Case33Isa::Avx512Bw) {
        case33_avx2_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                           num_milestones, N, global_col0, spatial_tile_id,
                                           tile_count, b_comp_ms, use_fast_u8s8,
                                           xor_after_milestone, tile_xor_out);
        return;
    }
    if (isa == Case33Isa::Sse) {
        case33_ssse3_micro_gemm_xor_fused_k(
                a_base, b_base, blocks_k, blocks_per_milestone, num_milestones, N,
                global_col0, spatial_tile_id, tile_count, b_comp_ms, use_fast_u8s8, sse_tile,
                xor_after_milestone, tile_xor_out);
        return;
    }
#endif
    if (isa == Case33Isa::I8mm) {
        case33_i8mm_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                            num_milestones, spatial_tile_id, tile_count,
                                            xor_after_milestone, tile_xor_out);
        return;
    }
    if (isa == Case33Isa::DotProd) {
        case33_dotprod_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                               num_milestones, spatial_tile_id, tile_count,
                                               xor_after_milestone, tile_xor_out);
        return;
    }
    if (isa == Case33Isa::Neon) {
        case33_neon_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                            num_milestones, spatial_tile_id, tile_count,
                                            xor_after_milestone, tile_xor_out);
        return;
    }
    scalar_micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone,
                                  num_milestones, N, global_col0, spatial_tile_id, tile_count,
                                  b_comp_ms, use_fast_u8s8, xor_after_milestone, tile_xor_out);
}

void micro_gemm_xor_milestones(const int8_t *a_base, const int8_t *b_base, int blocks_k,
                               int blocks_per_milestone, int num_milestones, int N,
                               int global_col0, size_t spatial_tile_id, size_t tile_count,
                               const int32_t *b_comp_ms, bool use_fast_u8s8, Case33Isa isa,
                               Case33SseTile sse_tile, bool xor_after_milestone,
                               uint32_t *tile_xor_out) {
    micro_gemm_xor_fused_k(a_base, b_base, blocks_k, blocks_per_milestone, num_milestones,
                           N, global_col0, spatial_tile_id, tile_count, b_comp_ms,
                           use_fast_u8s8, isa, sse_tile, xor_after_milestone, tile_xor_out);
}

/* AVX512-VNNI and AVX512-BW can fuse two vertically adjacent 8x16 tiles into one 16x16 zmm
 * block that shares every B broadcast; tile geometry and milestone schedule are unchanged. */
bool micro_gemm_xor_pair_capable(Case33Isa isa) {
#if CASE33_X86
    return (isa == Case33Isa::Avx512Vnni || isa == Case33Isa::Avx512Bw) &&
           case33_avx512vnni_pair_enabled();
#else
    (void)isa;
    return false;
#endif
}

void micro_gemm_xor_milestones_pair(const int8_t *a_base0, const int8_t *a_base1,
                                    const int8_t *b_base, int blocks_k,
                                    int blocks_per_milestone, int num_milestones, int N,
                                    int global_col0, size_t spatial_tile_id0,
                                    size_t spatial_tile_id1, size_t tile_count,
                                    const int32_t *b_comp_ms, bool use_fast_u8s8,
                                    Case33Isa isa, bool xor_after_milestone,
                                    uint32_t *tile_xor_out) {
#if CASE33_X86
    if (isa == Case33Isa::Avx512Bw) {
        case33_avx512bw_micro_gemm_xor_fused_k_x2(
                a_base0, a_base1, b_base, blocks_k, blocks_per_milestone, num_milestones, N,
                global_col0, spatial_tile_id0, spatial_tile_id1, tile_count, b_comp_ms,
                use_fast_u8s8, xor_after_milestone, tile_xor_out);
        return;
    }
    case33_avx512vnni_micro_gemm_xor_fused_k_x2(
            a_base0, a_base1, b_base, blocks_k, blocks_per_milestone, num_milestones, N,
            global_col0, spatial_tile_id0, spatial_tile_id1, tile_count, b_comp_ms,
            use_fast_u8s8, xor_after_milestone, tile_xor_out);
#else
    (void)isa; (void)a_base0; (void)a_base1; (void)b_base; (void)blocks_k; (void)blocks_per_milestone;
    (void)num_milestones; (void)N; (void)global_col0; (void)spatial_tile_id0;
    (void)spatial_tile_id1; (void)tile_count; (void)b_comp_ms; (void)use_fast_u8s8;
    (void)xor_after_milestone; (void)tile_xor_out;
#endif
}

/* 16x4 register-tile kernels ported from gemm_xor_benchmark Case 3.5, all assembly
 * (case33_avxvnni_16x4_*.asm/.S, generated by case33_avxvnni_16x4_gen.py), in builds with it:
 * AVX-VNNI, AVX2 and SSSE3 u8s8, and AVX-VNNI-INT8 s8s8 (its only kernel). The u8s8 ones run
 * in the fast mode only (exact s8s8 keeps the 8x16 kernels), and CP_AVXVNNI_16X4=0,
 * CP_AVX2_16X4=0 or CP_SSSE3_16X4=0 falls back to that ISA's 8x16 kernel, as do builds
 * without the assembly. Hash tiles are 16x16: each 16x4 kernel call XORs its block's milestone
 * words straight into the tile's [K/128] array, so the four column quarters need no fold pass. */
bool env_enabled(const char *name) {
    const char *env = std::getenv(name);
    return !(env && std::atoi(env) == 0);
}

enum class Tile16x4 { None, U8S8, S8S8, Avx2U8S8, Ssse3U8S8 };

Tile16x4 tile16x4_kernel(Case33Isa isa, bool use_fast_u8s8) {
#if defined(CP_HAVE_AVXVNNI_16X4_ASM)
    static const bool avxvnni = env_enabled("CP_AVXVNNI_16X4");
    if (isa == Case33Isa::AvxVnniInt8) {
        return Tile16x4::S8S8;
    }
    if (isa == Case33Isa::AvxVnni && use_fast_u8s8 && avxvnni) {
        return Tile16x4::U8S8;
    }
    static const bool avx2 = env_enabled("CP_AVX2_16X4");
    static const bool ssse3 = env_enabled("CP_SSSE3_16X4");
    if (isa == Case33Isa::Avx2 && use_fast_u8s8 && avx2) {
        return Tile16x4::Avx2U8S8;
    }
    if (isa == Case33Isa::Sse && use_fast_u8s8 && ssse3) {
        return Tile16x4::Ssse3U8S8;
    }
#endif
    (void)isa;
    (void)use_fast_u8s8;
    return Tile16x4::None;
}

constexpr int kQuarterCols = 4;
constexpr int kQuarters = kNR / kQuarterCols;
constexpr int kQuarterPanel = kKGroups * kQuarterCols * kRank; /* bytes per K panel */
static_assert(kNR == 2 * kColsPerGroup && kQuarterPanel * kQuarters == kPanelB,
              "16x4 quarter layout assumes 16-column B panels of two 8-column groups");

/* Packed B, per 16-column tile [K panel][8-col group][K/4][8 cols][4 K bytes], rewritten in
 * place to [4-col quarter][K panel][K/4][4 cols][4 K bytes]: each quarter the 16x4 kernel
 * reads is contiguous over all of K, as in Case 3.5. */
void relayout_b_quarters(int8_t *b, int tile_cols, int blocks_k) {
    const size_t tile_bytes = static_cast<size_t>(blocks_k) * kPanelB;
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<int8_t> src(tile_bytes);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int tc = 0; tc < tile_cols; ++tc) {
            int8_t *tile = b + static_cast<size_t>(tc) * tile_bytes;
            std::memcpy(src.data(), tile, tile_bytes);
            int8_t *dst = tile;
            for (int q = 0; q < kQuarters; ++q) {
                for (int kb = 0; kb < blocks_k; ++kb) {
                    const int8_t *group = src.data() + static_cast<size_t>(kb) * kPanelB +
                                          (q / 2) * (kKGroups * kColsPerGroup * kRank) +
                                          (q % 2) * kQuarterCols * kRank;
                    for (int kg = 0; kg < kKGroups; ++kg) {
                        std::memcpy(dst, group + kg * kColsPerGroup * kRank,
                                    kQuarterCols * kRank);
                        dst += kQuarterCols * kRank;
                    }
                }
            }
        }
    }
}

/* Per-panel corrections the 16x4 kernel subtracts, [16-col tile][quarter][K panel][4 cols]:
 * 128 * sum(B) over the panel, i.e. minus the 8x16 kernels' b_comp_ms ([milestone][N]). */
void build_corrections_16x4(const std::vector<int32_t> &b_comp_ms, int N, int blocks_k,
                            std::vector<int32_t> *out) {
    out->resize(static_cast<size_t>(N) * blocks_k);
    int32_t *dst = out->data();
    for (int tc = 0; tc < N / kNR; ++tc) {
        for (int q = 0; q < kQuarters; ++q) {
            for (int kb = 0; kb < blocks_k; ++kb) {
                const int32_t *src = b_comp_ms.data() + static_cast<size_t>(kb) * N +
                                     tc * kNR + q * kQuarterCols;
                for (int c = 0; c < kQuarterCols; ++c) {
                    *dst++ = static_cast<int32_t>(0u - static_cast<uint32_t>(src[c]));
                }
            }
        }
    }
}

#if defined(CP_HAVE_AVXVNNI_16X4_ASM)
extern "C" void case33_avxvnni_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                        uint32_t *out, const int32_t *correction);
extern "C" void case33_avxvnni_int8_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                             uint32_t *out);
extern "C" void case33_avx2_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                     uint32_t *out, const int32_t *correction);
extern "C" void case33_ssse3_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                      uint32_t *out, const int32_t *correction);
extern "C" void case33_avxvnni_raw_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                            uint32_t *out);
extern "C" void case33_avx2_raw_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                         uint32_t *out);
extern "C" void case33_ssse3_raw_16x4_xor(const int8_t *a, const int8_t *b, int blocks,
                                          uint32_t *out);

/* One 16x4 tile over all of K: rows 0-7 from the packed 8-row tile a, rows 8-15 from the next
 * one; tile_xor[kb] ^= the XOR of its 64 cells after panel kb. correction: the quarter's
 * (build_corrections_16x4) for the u8s8 kernels, else unused. */
inline void run_16x4(Tile16x4 kernel, const int8_t *a, const int8_t *b_quarter, int blocks_k,
                     const int32_t *correction, uint32_t *tile_xor) {
    switch (kernel) {
    case Tile16x4::S8S8:
        case33_avxvnni_int8_16x4_xor(a, b_quarter, blocks_k, tile_xor);
        break;
    /* No correction: RawU8S8 (A as is), the uncorrected twins. */
    case Tile16x4::U8S8:
        if (correction) case33_avxvnni_16x4_xor(a, b_quarter, blocks_k, tile_xor, correction);
        else case33_avxvnni_raw_16x4_xor(a, b_quarter, blocks_k, tile_xor);
        break;
    case Tile16x4::Avx2U8S8:
        if (correction) case33_avx2_16x4_xor(a, b_quarter, blocks_k, tile_xor, correction);
        else case33_avx2_raw_16x4_xor(a, b_quarter, blocks_k, tile_xor);
        break;
    case Tile16x4::Ssse3U8S8:
        if (correction) case33_ssse3_16x4_xor(a, b_quarter, blocks_k, tile_xor, correction);
        else case33_ssse3_raw_16x4_xor(a, b_quarter, blocks_k, tile_xor);
        break;
    default:
        break;
    }
}

/* One 128x128 macro block with a 16x4 kernel, in Case 3.5's order for it:
 *   - AVX-VNNI(-INT8), column-outer: per 16-column tile, each B quarter (16 KiB at K=4096)
 *     sweeps the macro's eight 16-row groups while it is hot in L1, and A streams from L2;
 *   - AVX2 / SSSE3, rows-outer: each 16-row A strip (64 KiB at K=4096) stays cache-resident
 *     while the macro's B quarters stream (Case 3.5 measured 0.97 vs 0.87 TOPS for AVX2).
 * Each kernel call XORs its block into its 16x16 hash tile's milestone words;
 * emit(hash_row, tile_col, milestone_xor) runs for each tile (hash_row in 16-row units) once
 * its four quarters are done. corrections: the u8s8 kernels' (build_corrections_16x4), null
 * for s8s8. Returns false as soon as stop() or emit asks to stop. */
template <typename Emit, typename Stop>
bool macro_16x4(Tile16x4 kernel, const int8_t *a_pre, const int8_t *b_pre, int blocks_k,
                int im, int jm, const int32_t *corrections, Emit &&emit, Stop &&stop) {
    constexpr int kHashPerMacroM = kMacroM / kTileRows;
    const size_t a_tile_stride = static_cast<size_t>(blocks_k) * kPanelA;
    const size_t quarter_bytes = static_cast<size_t>(blocks_k) * kQuarterPanel;
    const size_t quarter_corr = static_cast<size_t>(blocks_k) * kQuarterCols;
    const int tr0 = im * kMicroPerMacroM;
    const int hr0 = im * kHashPerMacroM;
    /* h: hash-tile row in the macro (8-row A tiles 2h and 2h+1). */
    const auto quarter = [&](int tc_global, int q, int h, uint32_t *tile_xor) {
        const size_t qi = static_cast<size_t>(tc_global) * kQuarters + q;
        run_16x4(kernel, a_pre + static_cast<size_t>(tr0 + 2 * h) * a_tile_stride,
                 b_pre + qi * quarter_bytes, blocks_k,
                 kernel != Tile16x4::S8S8 && corrections ? corrections + qi * quarter_corr
                                                         : nullptr,
                 tile_xor);
    };

    if (kernel == Tile16x4::Avx2U8S8 || kernel == Tile16x4::Ssse3U8S8) {
        for (int h = 0; h < kHashPerMacroM; ++h) {
            for (int tc = 0; tc < kMicroPerMacroN; ++tc) {
                if (stop()) {
                    return false;
                }
                const int tc_global = jm * kMicroPerMacroN + tc;
                uint32_t acc[kNumMilestones] = {};
                for (int q = 0; q < kQuarters; ++q) {
                    quarter(tc_global, q, h, acc);
                }
                if (!emit(hr0 + h, tc_global, acc)) {
                    return false;
                }
            }
        }
        return true;
    }

    for (int tc = 0; tc < kMicroPerMacroN; ++tc) {
        if (stop()) {
            return false;
        }
        const int tc_global = jm * kMicroPerMacroN + tc;
        uint32_t acc[kHashPerMacroM][kNumMilestones] = {};
        for (int q = 0; q < kQuarters; ++q) {
            for (int h = 0; h < kHashPerMacroM; ++h) {
                quarter(tc_global, q, h, acc[h]);
            }
        }
        for (int h = 0; h < kHashPerMacroM; ++h) {
            if (!emit(hr0 + h, tc_global, acc[h])) {
                return false;
            }
        }
    }
    return true;
}
#endif

/* One 16x16 hash tile with the 8x16 kernels: micro tiles a_base (rows 0-7) and the next A tile
 * (rows 8-15) against b_base, as one pair call where the ISA has one, then XORed into
 * hash_xor[kNumMilestones]. Without xor_after_milestone (GEMM only) hash_xor is all zero. */
void hash_tile_8x16(const int8_t *a_base, size_t a_tile_stride, const int8_t *b_base,
                    int blocks_k, int blocks_per_milestone, int num_milestones, int N,
                    int micro_col0, const int32_t *b_comp_ms, bool use_fast_u8s8,
                    Case33Isa isa, Case33SseTile sse_tile, bool pair, bool xor_after_milestone,
                    uint32_t *hash_xor) {
    /* With tile_count 1, tile 0's milestones land in [0, kNumMilestones) and tile 1's in
     * [kNumMilestones, 2 * kNumMilestones). */
    uint32_t halves[2 * kNumMilestones] = {};
    if (pair) {
        micro_gemm_xor_milestones_pair(a_base, a_base + a_tile_stride, b_base, blocks_k,
                                       blocks_per_milestone, num_milestones, N, micro_col0,
                                       /*spatial_tile_id0=*/0,
                                       /*spatial_tile_id1=*/kNumMilestones,
                                       /*tile_count=*/1, b_comp_ms, use_fast_u8s8, isa,
                                       xor_after_milestone, halves);
    } else {
        for (int r = 0; r < 2; ++r) {
            micro_gemm_xor_milestones(a_base + r * a_tile_stride, b_base, blocks_k,
                                      blocks_per_milestone, num_milestones, N, micro_col0,
                                      /*spatial_tile_id=*/static_cast<size_t>(r) *
                                              kNumMilestones,
                                      /*tile_count=*/1, b_comp_ms, use_fast_u8s8, isa,
                                      sse_tile, xor_after_milestone, halves);
        }
    }
    for (int ms = 0; ms < kNumMilestones; ++ms) {
        hash_xor[ms] = halves[ms] ^ halves[kNumMilestones + ms];
    }
}

// Case 3.2 macro schedule: 2D OpenMP (dynamic) over macro blocks, tc outer / tr inner (B reuse).
void run_hardcoded_macro_xor(const int8_t *a_pre, const int8_t *b_pre, int N, int blocks_k,
                             int blocks_per_milestone, int num_milestones, int macro_rows,
                             int macro_cols, int tile_cols, size_t tile_count,
                             const int32_t *b_comp_ms, bool use_fast_u8s8, Case33Isa isa,
                             Case33SseTile sse_tile, bool xor_after_milestone,
                             std::vector<uint32_t> *out) {
    const size_t a_tile_stride =
            static_cast<size_t>(blocks_k) * static_cast<size_t>(kPanelA);
    const size_t b_tile_stride =
            static_cast<size_t>(blocks_k) * static_cast<size_t>(kPanelB);
    const int macro_blocks = macro_cols * macro_rows;
    const bool pair = micro_gemm_xor_pair_capable(isa);

#if defined(CP_HAVE_AVXVNNI_16X4_ASM)
    /* The 16x4 kernels always XOR (cheap); GEMM-only callers just ignore the result.
     * For u8s8, b_comp_ms holds their per-quarter corrections (build_corrections_16x4). */
    const Tile16x4 tile16x4 = tile16x4_kernel(isa, use_fast_u8s8);
    if (tile16x4 != Tile16x4::None) {
        (void)xor_after_milestone;
        uint32_t *dst = out->data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int mb = 0; mb < macro_blocks; ++mb) {
            macro_16x4(
                    tile16x4, a_pre, b_pre, blocks_k, mb % macro_rows, mb / macro_rows, b_comp_ms,
                    [&](int hr, int tc, const uint32_t *ms_xor) {
                        const size_t id = static_cast<size_t>(hr) * tile_cols + tc;
                        for (int ms = 0; ms < kNumMilestones; ++ms) {
                            dst[static_cast<size_t>(ms) * tile_count + id] = ms_xor[ms];
                        }
                        return true;
                    },
                    [] { return false; });
        }
        return;
    }
#endif

    /* Dynamic: rebalance across hybrid P/E cores. Chunk 1: one 128x128 macro is
     * ~67M MAC (~1 ms/core), so per-chunk dispatch (an atomic add) is noise, while
     * a large chunk starves the pool on small matrices (8k×8k = 4096 macros gave a
     * single chunk, i.e. one thread did the whole scan) and leaves a multi-second
     * tail at 128k×128k. */
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int mb = 0; mb < macro_blocks; ++mb) {
        const int jm = mb / macro_rows;
        const int im = mb % macro_rows;
        const int col0 = jm * kMacroN;
        const int tc0 = jm * kMicroPerMacroN;
        const int tr0 = im * kMicroPerMacroM;

        for (int tc = 0; tc < kMicroPerMacroN; ++tc) {
            const int tc_global = tc0 + tc;
            const int micro_col0 = col0 + tc * kNR;
            const int8_t *b_base =
                    b_pre + static_cast<size_t>(tc_global) * b_tile_stride;

            /* 8x16 micro tiles tr and tr+1 form one 16x16 hash tile. */
            for (int tr = 0; tr < kMicroPerMacroM; tr += 2) {
                const int tr_global = tr0 + tr;
                const int8_t *a_base =
                        a_pre + static_cast<size_t>(tr_global) * a_tile_stride;
                const size_t spatial_tile_id =
                        static_cast<size_t>(tr_global / 2) * static_cast<size_t>(tile_cols) +
                        static_cast<size_t>(tc_global);
                uint32_t hash_xor[kNumMilestones];
                hash_tile_8x16(a_base, a_tile_stride, b_base, blocks_k, blocks_per_milestone,
                               num_milestones, N, micro_col0, b_comp_ms, use_fast_u8s8, isa,
                               sse_tile, pair, xor_after_milestone, hash_xor);
                if (xor_after_milestone) {
                    for (int ms = 0; ms < kNumMilestones; ++ms) {
                        (*out)[static_cast<size_t>(ms) * tile_count + spatial_tile_id] =
                                hash_xor[ms];
                    }
                }
            }
        }
    }
}

void run_fused_impl(const int8_t *a_pre, const int8_t *b_pre, int N, int blocks_k,
                    int blocks_per_milestone, int num_milestones, int macro_rows,
                    int macro_cols, int tile_cols, size_t tile_count,
                    const int32_t *b_comp_ms, bool use_fast_u8s8, Case33Isa isa,
                    Case33SseTile sse_tile, bool xor_after_milestone,
                    std::vector<uint32_t> *out) {
    out->assign(static_cast<size_t>(num_milestones) * tile_count, 0u);
    run_hardcoded_macro_xor(a_pre, b_pre, N, blocks_k, blocks_per_milestone, num_milestones,
                            macro_rows, macro_cols, tile_cols, tile_count, b_comp_ms,
                            use_fast_u8s8, isa, sse_tile, xor_after_milestone, out);
}

bool run_online_tile_scan(
        const int8_t *a_pre, const int8_t *b_pre, int N, int blocks_k,
        int blocks_per_milestone, int num_milestones, int macro_rows, int macro_cols,
        const int32_t *b_comp_ms, bool use_fast_u8s8, Case33Isa isa,
        Case33SseTile sse_tile,
        const std::function<bool(const uint32_t *milestone_xor, int t_rows, int t_cols)>
                &on_tile,
        const std::function<bool()> &should_cancel) {
    const size_t a_tile_stride =
            static_cast<size_t>(blocks_k) * static_cast<size_t>(kPanelA);
    const size_t b_tile_stride =
            static_cast<size_t>(blocks_k) * static_cast<size_t>(kPanelB);
    const int macro_blocks = macro_cols * macro_rows;
    const bool pair = micro_gemm_xor_pair_capable(isa);
    std::atomic<int> stop{0};

#if defined(CP_HAVE_AVXVNNI_16X4_ASM)
    /* For u8s8, b_comp_ms holds the 16x4 kernels' per-quarter corrections
     * (build_corrections_16x4). */
    const Tile16x4 tile16x4 = tile16x4_kernel(isa, use_fast_u8s8);
    if (tile16x4 != Tile16x4::None) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int mb = 0; mb < macro_blocks; ++mb) {
            const bool done = macro_16x4(
                    tile16x4, a_pre, b_pre, blocks_k, mb % macro_rows, mb / macro_rows, b_comp_ms,
                    [&](int hr, int tc, const uint32_t *ms_xor) {
                        return on_tile(ms_xor, hr * kTileRows, tc * kTileCols);
                    },
                    [&] {
                        if (stop.load(std::memory_order_relaxed)) {
                            return true;
                        }
                        if (should_cancel && should_cancel()) {
                            stop.store(1, std::memory_order_relaxed);
                            return true;
                        }
                        return false;
                    });
            if (!done) {
                stop.store(1, std::memory_order_relaxed);
            }
        }
        return !(should_cancel && should_cancel());
    }
#endif

    /* Dynamic, chunk 1: see run_hardcoded_macro_xor. With chunk 4096 an 8k×8k
     * scan (exactly 4096 macros) ran on ONE thread (118 GMAC/s = one Zen4 core)
     * and 16k×16k on four; the ~1 ms macro makes per-block dispatch free. */
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int mb = 0; mb < macro_blocks; ++mb) {
        if (stop.load(std::memory_order_relaxed)) {
            continue;
        }
        if (should_cancel && should_cancel()) {
            stop.store(1, std::memory_order_relaxed);
            continue;
        }

        const int jm = mb / macro_rows;
        const int im = mb % macro_rows;
        const int col0 = jm * kMacroN;
        const int tc0 = jm * kMicroPerMacroN;
        const int row0 = im * kMacroM;
        const int tr0 = im * kMicroPerMacroM;

        for (int tc = 0; tc < kMicroPerMacroN && !stop.load(std::memory_order_relaxed);
             ++tc) {
            const int tc_global = tc0 + tc;
            const int micro_col0 = col0 + tc * kNR;
            const int8_t *b_base =
                    b_pre + static_cast<size_t>(tc_global) * b_tile_stride;

            /* 8x16 micro tiles tr and tr+1 form one 16x16 hash tile. */
            for (int tr = 0; tr < kMicroPerMacroM; tr += 2) {
                if (stop.load(std::memory_order_relaxed)) {
                    break;
                }
                if (should_cancel && should_cancel()) {
                    stop.store(1, std::memory_order_relaxed);
                    break;
                }

                const int tr_global = tr0 + tr;
                const int micro_row0 = row0 + tr * kMR;
                const int8_t *a_base =
                        a_pre + static_cast<size_t>(tr_global) * a_tile_stride;
                uint32_t hash_xor[kNumMilestones];
                hash_tile_8x16(a_base, a_tile_stride, b_base, blocks_k, blocks_per_milestone,
                               num_milestones, N, micro_col0, b_comp_ms, use_fast_u8s8, isa,
                               sse_tile, pair, true, hash_xor);
                if (!on_tile(hash_xor, micro_row0, micro_col0)) {
                    stop.store(1, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }

    return !(should_cancel && should_cancel());
}

int case33_test_inplace_prepack_impl(int M, int N, int K) {
    if (M % kMR != 0 || N % kNR != 0 || K % kKR != 0) {
        return 2;
    }
    const int blocks_k = K / kKR;
    const int tile_cols = N / kNR;

    std::vector<int8_t> row_a(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<int8_t> row_b(static_cast<size_t>(K) * static_cast<size_t>(N));
    for (size_t i = 0; i < row_a.size(); ++i) {
        row_a[i] = static_cast<int8_t>((i * 17u + 3u) & 0xffu);
    }
    for (size_t i = 0; i < row_b.size(); ++i) {
        row_b[i] = static_cast<int8_t>((i * 31u + 7u) & 0xffu);
    }

    std::vector<int8_t> ref_a;
    std::vector<int8_t> ref_b;
    prepack_a_all(row_a.data(), M, K, blocks_k, true, &ref_a);
    prepack_b_all(row_b.data(), N, K, blocks_k, tile_cols, &ref_b);

    std::vector<int8_t> inp_a = row_a;
    std::vector<int8_t> inp_b = row_b;
    std::vector<int8_t> tmp_a;
    std::vector<int8_t> tmp_b;
    prepack_a_all(inp_a.data(), M, K, blocks_k, true, &tmp_a);
    prepack_b_all(inp_b.data(), N, K, blocks_k, tile_cols, &tmp_b);
    std::swap(inp_a, tmp_a);
    std::swap(inp_b, tmp_b);

    if (inp_a != ref_a || inp_b != ref_b) {
        return 1;
    }
    return 0;
}

int case33_test_fused_prepack_impl(int M, int N, int K, int rank) {
    if (M % kMR != 0 || N % kNR != 0 || K % kKR != 0) {
        return 2;
    }
    const int blocks_k = K / kKR;
    const int tile_cols = N / kNR;

    std::vector<int8_t> sig_a(static_cast<size_t>(M) * static_cast<size_t>(K));
    for (size_t i = 0; i < sig_a.size(); ++i) {
        sig_a[i] = static_cast<int8_t>((i * 17u + 3u) & 0x3fu);
    }

    uint8_t seed_a[32]{};
    uint8_t seed_b[32]{};
    for (int i = 0; i < 32; ++i) {
        seed_a[i] = static_cast<uint8_t>(i + 1u);
        seed_b[i] = static_cast<uint8_t>(i + 33u);
    }

    std::vector<int8_t> noisy_a(sig_a.size());
    std::vector<int8_t> noisy_b(static_cast<size_t>(K) * static_cast<size_t>(N));
    if (pearl_build_noisy_a(M, K, rank, seed_a, sig_a.data(), noisy_a.data()) != 0) {
        return 3;
    }
    if (pearl_build_noisy_b(N, K, rank, seed_b, nullptr, noisy_b.data()) != 0) {
        return 3;
    }

    Case33GemmXor gemm;
    gemm.set_int8_mode(Case32Int8Mode::FastU8S8);
    gemm.set_prepack_mode(Case33PrepackMode::Fused);
    if (!gemm.resolve_runtime_isa()) {
        return 4;
    }

    /* The reference must pack A the way the resolved ISA expects: x86 u8s8
     * kernels take A+128, ARM and scalar take signed A. I8MM uses groups of eight. */
    std::vector<int8_t> ref_a;
    std::vector<int8_t> ref_b;
    prepack_a_all(noisy_a.data(), M, K, blocks_k, gemm.fast_u8s8_active(), &ref_a,
                  gemm.isa_used() == Case33Isa::I8mm);
    prepack_b_all(noisy_b.data(), N, K, blocks_k, tile_cols, &ref_b,
                  gemm.isa_used() == Case33Isa::I8mm);
    if (gemm.tile16x4_active()) {
        relayout_b_quarters(ref_b.data(), tile_cols, blocks_k);
    }

    std::vector<int8_t> fused_b;
    std::vector<int8_t> fused_a;
    if (!gemm.prepare_job_b(M, N, K, &fused_b, nullptr, seed_b, rank)) {
        return 4;
    }
    if (!gemm.prepare_attempt_a(&fused_a, sig_a.data(), seed_a, rank)) {
        return 4;
    }
    if (fused_a != ref_a || fused_b != ref_b) {
        return 1;
    }

    /* Same tile XOR as the separate path, including fused B compensation sums. */
    Case33GemmXor sep;
    sep.set_int8_mode(Case32Int8Mode::FastU8S8);
    sep.set_prepack_mode(Case33PrepackMode::Separate);
    if (!sep.prepare_job_b(M, N, K, &noisy_b, nullptr, nullptr, rank) ||
        !sep.prepare_attempt_a(&noisy_a, nullptr, nullptr, rank)) {
        return 4;
    }
    sep.run();
    gemm.run();
    if (sep.tile_xor().empty() || gemm.tile_xor() != sep.tile_xor()) {
        return 5;
    }
    return 0;
}

} // namespace

int case33_test_inplace_prepack(int M, int N, int K) {
    return case33_test_inplace_prepack_impl(M, N, K);
}

int case33_test_fused_prepack(int M, int N, int K, int rank) {
    return case33_test_fused_prepack_impl(M, N, K, rank);
}

int case33_test_simd_parity() {
    constexpr int kTestM = Case33GemmXor::kMacroM;
    constexpr int kTestN = Case33GemmXor::kMacroN;
    std::vector<int8_t> a(static_cast<size_t>(kTestM) * K_DIM);
    std::vector<int8_t> b(static_cast<size_t>(K_DIM) * kTestN);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = static_cast<int8_t>(static_cast<int>(i * 17u % 127u) - 63);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = static_cast<int8_t>(static_cast<int>(i * 29u % 127u) - 63);

    for (Case32Int8Mode mode : {Case32Int8Mode::FastU8S8, Case32Int8Mode::ExactS8S8}) {
        Case33GemmXor scalar;
        scalar.set_isa(Case33Isa::Scalar);
        scalar.set_int8_mode(mode);
        if (!scalar.init(kTestM, kTestN, K_DIM, a.data(), b.data())) return 1;
        scalar.run();
        const std::vector<uint32_t> expected = scalar.tile_xor();

        const char *mode_name = mode == Case32Int8Mode::FastU8S8 ? "u8s8" : "exact s8s8";
        for (Case33Isa isa : {Case33Isa::Sse, Case33Isa::Avx2, Case33Isa::AvxVnni,
                               Case33Isa::AvxVnniInt8, Case33Isa::Avx512Vnni, Case33Isa::Avx512Bw, Case33Isa::I8mm,
                               Case33Isa::DotProd, Case33Isa::Neon}) {
            const char *isa_name = isa == Case33Isa::Sse          ? "SSSE3"
                                   : isa == Case33Isa::Avx2       ? "AVX2"
                                   : isa == Case33Isa::AvxVnni    ? "AVX-VNNI"
                                   : isa == Case33Isa::AvxVnniInt8 ? "AVX-VNNI-INT8"
                                   : isa == Case33Isa::Avx512Vnni ? "AVX512-VNNI"
                                   : isa == Case33Isa::Avx512Bw   ? "AVX512-BW"
                                   : isa == Case33Isa::I8mm       ? "I8MM"
                                   : isa == Case33Isa::DotProd    ? "DotProd"
                                                                  : "NEON";
            Case33GemmXor candidate;
            candidate.set_isa(isa);
            candidate.set_int8_mode(mode);
            if (!candidate.resolve_runtime_isa()) {
                std::printf("[cpu] SIMD parity %-13s %-10s skipped (unavailable)\n", isa_name,
                            mode_name);
                continue;
            }
            if (!candidate.init(kTestM, kTestN, K_DIM, a.data(), b.data())) return 1;
            candidate.run();
            const bool ok = candidate.tile_xor() == expected;
            /* AVX512-BW has no vpsignb: exact s8s8 runs the AVX2 kernel per tile.
             * AVX-VNNI-INT8 multiplies signed bytes directly in either mode. */
            const char *note = isa == Case33Isa::Avx512Bw && mode != Case32Int8Mode::FastU8S8
                                       ? " (uses AVX2 path)"
                               : isa == Case33Isa::AvxVnniInt8 ? " (always s8s8)"
                                                               : "";
            std::printf("[cpu] SIMD parity %-13s %-10s %s%s\n", isa_name, mode_name,
                        ok ? "matches scalar" : "MISMATCH", note);
            if (!ok) return 2;
        }
    }

    /* Raw u8s8 (proxy const64 scans): operands 64 + noise, i.e. both in [1, 127]. */
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = static_cast<int8_t>(1 + static_cast<int>(i * 17u % 127u));
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = static_cast<int8_t>(1 + static_cast<int>(i * 29u % 127u));
    Case33GemmXor scalar;
    scalar.set_isa(Case33Isa::Scalar);
    scalar.set_int8_mode(Case32Int8Mode::ExactS8S8);
    if (!scalar.init(kTestM, kTestN, K_DIM, a.data(), b.data())) return 1;
    scalar.run();
    const std::vector<uint32_t> expected = scalar.tile_xor();
    for (Case33Isa isa : {Case33Isa::Sse, Case33Isa::Avx2, Case33Isa::AvxVnni,
                           Case33Isa::Avx512Vnni, Case33Isa::Avx512Bw}) {
        const char *isa_name = isa == Case33Isa::Sse          ? "SSSE3"
                               : isa == Case33Isa::Avx2       ? "AVX2"
                               : isa == Case33Isa::AvxVnni    ? "AVX-VNNI"
                               : isa == Case33Isa::Avx512Vnni ? "AVX512-VNNI"
                                                              : "AVX512-BW";
        Case33GemmXor candidate;
        candidate.set_isa(isa);
        candidate.set_int8_mode(Case32Int8Mode::RawU8S8);
        if (!candidate.resolve_runtime_isa()) {
            std::printf("[cpu] SIMD parity %-13s %-10s skipped (unavailable)\n", isa_name,
                        "raw u8s8");
            continue;
        }
        if (!candidate.init(kTestM, kTestN, K_DIM, a.data(), b.data())) return 1;
        candidate.run();
        const bool ok = candidate.tile_xor() == expected;
        std::printf("[cpu] SIMD parity %-13s %-10s %s (operands 1..127)\n", isa_name, "raw u8s8",
                    ok ? "matches scalar" : "MISMATCH");
        if (!ok) return 2;
    }
    return 0;
}

bool Case33GemmXor::setup_dims_(int M, int N, int K) {
    M_ = M;
    N_ = N;
    K_ = K;
    milestone_k_ = R_RANK;
    blocks_k_ = K / kKR;
    blocks_per_milestone_ = 1;
    tile_cols_ = N / kTileCols;
    tile_count_ = static_cast<size_t>(M / kTileRows) * static_cast<size_t>(tile_cols_);
    macro_rows_ = M / kMacroM;
    macro_cols_ = N / kMacroN;

    if (M % kMacroM != 0 || N % kMacroN != 0) {
        return false;
    }
    if (M % kTileRows != 0 || N % kTileCols != 0 || K % kKR != 0) {
        return false;
    }
    if (K % R_RANK != 0 || (K / R_RANK) != kNumMilestones || kKR != R_RANK) {
        return false;
    }
    return true;
}

bool Case33GemmXor::tile16x4_active() const {
    return tile16x4_kernel(isa_used_, use_fast_u8s8_()) != Tile16x4::None;
}

bool Case33GemmXor::resolve_runtime_isa() {
    simd_error_[0] = '\0';
    return resolve_isa(isa_pref_, &isa_used_, simd_error_, sizeof(simd_error_));
}

void Case33GemmXor::update_backend_label_() {
    if (!resolve_runtime_isa()) {
        backend_ = "unavailable SIMD ISA";
        return;
    }
    const bool use_fast = use_fast_u8s8_();
    const char *prepack = prepack_mode_tag(prepack_mode_);
#if defined(_OPENMP)
    const char *par = "OpenMP";
#else
    const char *par = "serial";
#endif
    const char *dot = !use_fast ? "exact s8s8" : offset_u8s8_() ? "u8s8" : "raw u8s8";
    if (isa_used_ == Case33Isa::Avx512Vnni) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, AVX512-VNNI 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    } else if (isa_used_ == Case33Isa::Avx512Bw) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, AVX512-BW 16x16 (2x 8x16) KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    } else if (tile16x4_active()) {
        const Tile16x4 kernel = tile16x4_kernel(isa_used_, use_fast);
        const bool int8 = kernel == Tile16x4::S8S8;
        const bool vnni = kernel == Tile16x4::S8S8 || kernel == Tile16x4::U8S8;
        const char *name = int8                            ? "AVX-VNNI-INT8"
                           : kernel == Tile16x4::U8S8      ? "AVX-VNNI"
                           : kernel == Tile16x4::Avx2U8S8  ? "AVX2"
                                                           : "SSSE3";
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, %s 16x4 asm (16x16 hash tiles), "
                      "%s KR=%d%s",
                      par, kMacroM, kMacroN, int8 ? "s8s8" : dot, name,
                      vnni ? "interleaved XOR" : "rows-outer", kKR, prepack);
    } else if (isa_used_ == Case33Isa::AvxVnni) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, AVX-VNNI 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    } else if (isa_used_ == Case33Isa::Avx2) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, AVX2 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    } else if (isa_used_ == Case33Isa::Sse) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, SSSE3 %s/8x16tile KR=%d%s",
                      par, kMacroM, kMacroN, dot, sse_tile_name(sse_tile_), kKR, prepack);
    } else if (isa_used_ == Case33Isa::I8mm) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K exact s8s8+XOR, I8MM smmla 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, kKR, prepack);
    } else if (isa_used_ == Case33Isa::DotProd) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K exact s8s8+XOR, DotProd 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, kKR, prepack);
    } else if (isa_used_ == Case33Isa::Neon) {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, NEON 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    } else {
        std::snprintf(backend_buf_, sizeof(backend_buf_),
                      "ukernel %s %dx%d 2D-par fused-K %s+XOR, scalar 8x16 KR=%d%s",
                      par, kMacroM, kMacroN, dot, kKR, prepack);
    }
    backend_ = backend_buf_;
}

void Case33GemmXor::reset() {
    available_ = false;
    b_job_ready_ = false;
    backend_ = "unavailable";
    a_scan_ = nullptr;
    b_scan_ = nullptr;
    a_pre_.clear();
    b_pre_.clear();
    b_comp_ms_.clear();
    tile_xor_.clear();
}

bool Case33GemmXor::fused_noisy_prepack_b_(const int8_t *b_signal,
                                           const uint8_t *b_noise_seed, int rank,
                                           std::vector<int8_t> *scan) {
    if (!b_noise_seed || !scan) {
        return false;
    }
    const int tile_cols = N_ / kNR;
    scan->assign(static_cast<size_t>(tile_cols) * static_cast<size_t>(blocks_k_) *
                         static_cast<size_t>(kPanelB),
                 0);

    std::vector<uint32_t> pairs(static_cast<size_t>(K_) * 2u);
    pearl_build_perm_pairs_b(b_noise_seed, K_, rank, pairs.data());

    /* No signal buffer: every column's signal is the constant fill (none when it is zero). */
    std::vector<int8_t> fill_col;
    if (!b_signal && b_signal_fill_ != 0) {
        fill_col.assign(static_cast<size_t>(K_), b_signal_fill_);
    }

    const bool use_fast = offset_u8s8_(); /* compensation; RawU8S8 needs none */
    b_comp_ms_.clear();
    if (use_fast) {
        b_comp_ms_.assign(static_cast<size_t>(kNumMilestones) * static_cast<size_t>(N_), 0);
    }

    std::atomic<int> aborted{0};
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<int8_t> el(static_cast<size_t>(rank));
        std::vector<int8_t> nr(static_cast<size_t>(K_));
        std::vector<int8_t> stripe(static_cast<size_t>(kNR) * static_cast<size_t>(K_));
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 4)
#endif
        for (int tc = 0; tc < tile_cols; ++tc) {
            if (aborted.load(std::memory_order_relaxed)) {
                continue;
            }
            if ((tc & 255) == 0 && cp_job_should_cancel()) {
                aborted.store(1, std::memory_order_relaxed);
                continue;
            }
            const int col0 = tc * kNR;
            for (int c = 0; c < kNR; ++c) {
                const int col = col0 + c;
                const int8_t *sig =
                        b_signal ? b_signal + static_cast<size_t>(col) * static_cast<size_t>(K_)
                                 : fill_col.empty() ? nullptr : fill_col.data();
                pearl_fuse_noise_row_b_buf(col, K_, rank, b_noise_seed, pairs.data(), sig,
                                           stripe.data() + static_cast<size_t>(c) * K_,
                                           el.data(), nr.data());
                if (use_fast) {
                    for (int ms = 0; ms < kNumMilestones; ++ms) {
                        const int k0 = ms * milestone_k_;
                        int32_t sum = 0;
                        for (int l = k0; l < k0 + milestone_k_; ++l) {
                            sum += static_cast<int32_t>(
                                    stripe[static_cast<size_t>(c) * K_ + static_cast<size_t>(l)]);
                        }
                        b_comp_ms_[static_cast<size_t>(ms) * static_cast<size_t>(N_) +
                                   static_cast<size_t>(col)] = -128 * sum;
                    }
                }
            }
            for (int kb = 0; kb < blocks_k_; ++kb) {
                const size_t idx = (static_cast<size_t>(tc) * static_cast<size_t>(blocks_k_) +
                                    static_cast<size_t>(kb)) *
                                   static_cast<size_t>(kPanelB);
                pack_b_panel(stripe.data(), 0, kb * kKR, K_, scan->data() + idx,
                             isa_used_ == Case33Isa::I8mm);
            }
        }
    }
    return aborted.load(std::memory_order_relaxed) == 0;
}

bool Case33GemmXor::fused_noisy_prepack_a_(const int8_t *a_signal,
                                           const uint8_t *a_noise_seed, int rank,
                                           std::vector<int8_t> *scan) {
    if (!a_signal || !a_noise_seed || !scan) {
        return false;
    }
    const int tile_rows = M_ / kMR;
    scan->assign(static_cast<size_t>(tile_rows) * static_cast<size_t>(blocks_k_) *
                         static_cast<size_t>(kPanelA),
                 0);

    std::vector<uint32_t> pairs(static_cast<size_t>(K_) * 2u);
    pearl_build_perm_pairs_a(a_noise_seed, K_, rank, pairs.data());
    const bool offset_a128 = offset_u8s8_();

    std::atomic<int> aborted{0};
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        std::vector<int8_t> el(static_cast<size_t>(rank));
        std::vector<int8_t> nr(static_cast<size_t>(K_));
        std::vector<int8_t> stripe(static_cast<size_t>(kMR) * static_cast<size_t>(K_));
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 4)
#endif
        for (int tr = 0; tr < tile_rows; ++tr) {
            if (aborted.load(std::memory_order_relaxed)) {
                continue;
            }
            if ((tr & 255) == 0 && cp_job_should_cancel()) {
                aborted.store(1, std::memory_order_relaxed);
                continue;
            }
            const int row0 = tr * kMR;
            for (int r = 0; r < kMR; ++r) {
                const int row = row0 + r;
                pearl_fuse_noise_row_a_buf(
                        row, K_, rank, a_noise_seed, pairs.data(),
                        a_signal + static_cast<size_t>(row) * static_cast<size_t>(K_),
                        stripe.data() + static_cast<size_t>(r) * static_cast<size_t>(K_),
                        el.data(), nr.data());
            }
            for (int kb = 0; kb < blocks_k_; ++kb) {
                const size_t idx = (static_cast<size_t>(tr) * static_cast<size_t>(blocks_k_) +
                                    static_cast<size_t>(kb)) *
                                   static_cast<size_t>(kPanelA);
                pack_a_panel(stripe.data(), 0, kb * kKR, K_, scan->data() + idx, offset_a128,
                             isa_used_ == Case33Isa::I8mm);
            }
        }
    }
    return aborted.load(std::memory_order_relaxed) == 0;
}

bool Case33GemmXor::prepare_job_b(int M, int N, int K, std::vector<int8_t> *b_buf,
                                  const int8_t *b_signal, const uint8_t *b_noise_seed,
                                  int rank) {
    available_ = false;
    b_job_ready_ = false;
    num_threads_ = detect_thread_count();

    if (!b_buf || !setup_dims_(M, N, K)) {
        return false;
    }
    if (!resolve_runtime_isa()) {
        return false;
    }

    const bool use_fast = use_fast_u8s8_();

    if (prepack_mode_ == Case33PrepackMode::Fused) {
        if (!b_noise_seed || !fused_noisy_prepack_b_(b_signal, b_noise_seed, rank, b_buf)) {
            return false;
        }
        b_pre_.clear();
        b_scan_ = b_buf->data();
    } else {
        if (b_buf->empty()) {
            return false;
        }
        const int8_t *b_row = b_buf->data();
        if (!use_fast && (isa_used_ == Case33Isa::Avx512Vnni || isa_used_ == Case33Isa::Avx512Bw ||
                          isa_used_ == Case33Isa::AvxVnni || isa_used_ == Case33Isa::Avx2 ||
                          isa_used_ == Case33Isa::Sse)) {
            for (size_t i = 0, count = static_cast<size_t>(K_) * N_; i < count; ++i) {
                if (b_row[i] == INT8_MIN) {
                    return false;
                }
            }
        }

        b_comp_ms_.clear();
        if (offset_u8s8_()) {
            compute_b_compensation_milestones(b_row, K_, N_, kNumMilestones, milestone_k_,
                                              &b_comp_ms_);
        }
        if (prepack_mode_ == Case33PrepackMode::ReuseScanBuf) {
            std::vector<int8_t> prepacked;
            prepack_b_all(b_row, N_, K_, blocks_k_, N_ / kNR, &prepacked,
                          isa_used_ == Case33Isa::I8mm);
            std::swap(*b_buf, prepacked);
            b_pre_.clear();
            b_scan_ = b_buf->data();
        } else {
            prepack_b_all(b_row, N_, K_, blocks_k_, N / kNR, &b_pre_,
                          isa_used_ == Case33Isa::I8mm);
            b_scan_ = b_pre_.data();
        }
    }
    if (tile16x4_active()) {
        relayout_b_quarters(b_scan_, N_ / kNR, blocks_k_);
        if (offset_u8s8_()) {
            std::vector<int32_t> corrections;
            build_corrections_16x4(b_comp_ms_, N_, blocks_k_, &corrections);
            b_comp_ms_.swap(corrections);
        }
    }
    tile_xor_.clear();
    update_backend_label_();
    b_job_ready_ = true;
    return true;
}

bool Case33GemmXor::prepare_attempt_a(std::vector<int8_t> *a_buf, const int8_t *a_signal,
                                      const uint8_t *a_noise_seed, int rank) {
    if (!b_job_ready_ || !a_buf) {
        return false;
    }

    const bool use_fast = use_fast_u8s8_();
    if (prepack_mode_ == Case33PrepackMode::Fused) {
        if (!a_signal || !a_noise_seed ||
            !fused_noisy_prepack_a_(a_signal, a_noise_seed, rank, a_buf)) {
            return false;
        }
        a_pre_.clear();
        a_scan_ = a_buf->data();
    } else {
        if (a_buf->empty()) {
            return false;
        }
        if (prepack_mode_ == Case33PrepackMode::ReuseScanBuf) {
            std::vector<int8_t> prepacked;
            prepack_a_all(a_buf->data(), M_, K_, blocks_k_, offset_u8s8_(), &prepacked,
                          isa_used_ == Case33Isa::I8mm);
            std::swap(*a_buf, prepacked);
            a_pre_.clear();
            a_scan_ = a_buf->data();
        } else if (use_fast) {
            prepack_a_all(a_buf->data(), M_, K_, blocks_k_, offset_u8s8_(), &a_pre_,
                          isa_used_ == Case33Isa::I8mm);
            a_scan_ = a_pre_.data();
        } else {
            prepack_a_all(a_buf->data(), M_, K_, blocks_k_, false, &a_pre_,
                          isa_used_ == Case33Isa::I8mm);
            a_scan_ = a_pre_.data();
        }
    }
    available_ = true;
    return true;
}

bool Case33GemmXor::init(int M, int N, int K, const int8_t *a, const int8_t *b) {
    reset();
    set_int8_mode(int8_mode_);
    if (!a || !b) {
        return false;
    }
    const Case33PrepackMode saved_mode = prepack_mode_;
    prepack_mode_ = Case33PrepackMode::Separate;

    std::vector<int8_t> b_buf(static_cast<size_t>(K) * static_cast<size_t>(N));
    memcpy(b_buf.data(), b, b_buf.size());
    if (!prepare_job_b(M, N, K, &b_buf, nullptr, nullptr, 256)) {
        prepack_mode_ = saved_mode;
        return false;
    }

    std::vector<int8_t> a_buf(static_cast<size_t>(M) * static_cast<size_t>(K));
    memcpy(a_buf.data(), a, a_buf.size());
    const bool ok = prepare_attempt_a(&a_buf, nullptr, nullptr, 256);
    prepack_mode_ = saved_mode;
    return ok;
}

void Case33GemmXor::run() {
    if (!available_) {
        return;
    }
    const bool use_fast = use_fast_u8s8_();
    run_fused_impl(a_scan_, b_scan_, N_, blocks_k_, blocks_per_milestone_,
                   kNumMilestones, macro_rows_, macro_cols_, tile_cols_, tile_count_,
                   b_comp_or_null_(), use_fast, isa_used_, sse_tile_, true, &tile_xor_);
}

bool Case33GemmXor::scan_tiles(
        const std::function<bool(const uint32_t *milestone_xor, int t_rows, int t_cols)>
                &on_tile,
        const std::function<bool()> &should_cancel) {
    if (!available_ || !on_tile || !a_scan_ || !b_scan_) {
        return false;
    }
    const bool use_fast = use_fast_u8s8_();
    return run_online_tile_scan(a_scan_, b_scan_, N_, blocks_k_,
                                blocks_per_milestone_, kNumMilestones, macro_rows_,
                                macro_cols_, b_comp_or_null_(), use_fast, isa_used_,
                                sse_tile_, on_tile, should_cancel);
}

void Case33GemmXor::run_gemm_only() {
    if (!available_) {
        return;
    }
    const bool use_fast = use_fast_u8s8_();
    run_fused_impl(a_scan_, b_scan_, N_, blocks_k_, blocks_per_milestone_,
                   kNumMilestones, macro_rows_, macro_cols_, tile_cols_, tile_count_,
                   b_comp_or_null_(), use_fast, isa_used_, sse_tile_, false, &tile_xor_);
}
