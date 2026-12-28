#include "case33_gemm_xor_i8mm.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_MATMUL_INT8)
#include "case33_gemm_xor.hpp"

#include <arm_neon.h>

namespace {
constexpr int kMR = Case33GemmXor::kMR;
constexpr int kNR = Case33GemmXor::kNR;
constexpr int kKR = Case33GemmXor::kKR;
constexpr int kPanelA = kKR * kMR;
constexpr int kPanelB = kKR * kNR;
constexpr int kKGroups = kKR / 8;
constexpr int kColsPerGroup = 8;
constexpr int kColGroups = kNR / kColsPerGroup;

static_assert(kMR == 8, "I8MM kernel assumes 8 rows per micro tile");
static_assert(kNR % kColsPerGroup == 0, "I8MM kernel assumes 8-column groups");
static_assert(kKR % 8 == 0, "I8MM consumes 8 k per step");

/* XOR all 32-bit lanes of the 16 accumulators of one 8x8 column group. */
inline uint32_t xor_accumulators(const int32x4_t (*acc)[4]) {
    int32x4_t x0 = veorq_s32(veorq_s32(acc[0][0], acc[0][1]), veorq_s32(acc[0][2], acc[0][3]));
    int32x4_t x1 = veorq_s32(veorq_s32(acc[1][0], acc[1][1]), veorq_s32(acc[1][2], acc[1][3]));
    int32x4_t x2 = veorq_s32(veorq_s32(acc[2][0], acc[2][1]), veorq_s32(acc[2][2], acc[2][3]));
    int32x4_t x3 = veorq_s32(veorq_s32(acc[3][0], acc[3][1]), veorq_s32(acc[3][2], acc[3][3]));
    const uint32x4_t x = vreinterpretq_u32_s32(veorq_s32(veorq_s32(x0, x1), veorq_s32(x2, x3)));
    const uint32x2_t h = veor_u32(vget_low_u32(x), vget_high_u32(x));
    return vget_lane_u32(h, 0) ^ vget_lane_u32(h, 1);
}
} // namespace

/* Exact s8s8 8x16 micro tile over all KR panels of one K sweep, one milestone per panel,
 * using the ARMv8.6 I8MM signed 8-bit matrix multiply-accumulate (smmla).
 *
 * smmla (vmmlaq_s32(acc, A, B)) treats A as a 2x8 int8 matrix (row 0 = bytes 0-7,
 * row 1 = bytes 8-15), B as an 8x2 int8 matrix stored column-major (col 0 = bytes 0-7,
 * col 1 = bytes 8-15) and accumulates the 2x2 int32 product row-major:
 *   acc[0] += A.row0 . B.col0   acc[1] += A.row0 . B.col1
 *   acc[2] += A.row1 . B.col0   acc[3] += A.row1 . B.col1
 * i.e. 32 MAC per instruction (sdot: 16).
 *
 * Panels store 8 rows (A) or columns (B) of 8 k per 64-byte group, in
 * SMMLA operand order. Each 8-column half of B spans kKR * 8 bytes.
 * The 4 row pairs by 4 column pairs give 16 SMMLA per 8 k.
 *
 * Accumulator layout: acc[rp][cp] holds
 *   [ C(2rp, 2cp)  C(2rp, 2cp+1)  C(2rp+1, 2cp)  C(2rp+1, 2cp+1) ]
 * for rows 2rp,2rp+1 and columns jg*8 + 2cp, 2cp+1. Each lane is the int32 wrap-around
 * sum of all products up to the current panel, order-independent, hence bit-identical to
 * the scalar reference's vals[]. The milestone XOR is element-wise over the 128 tile values
 * (XOR is commutative, so the lane order does not matter); the two column groups cover
 * disjoint elements, so XOR-ing the first pass' result with the second pass' result equals
 * xor_tile(vals) of the reference. */
void case33_i8mm_micro_gemm_xor_fused_k(
        const int8_t *a_base, const int8_t *b_base, int blocks_k, int blocks_per_milestone,
        int num_milestones, size_t spatial_tile_id, size_t tile_count, bool xor_after_milestone,
        uint32_t *tile_xor_out) {
    (void)blocks_per_milestone;
    (void)num_milestones;
    for (int jg = 0; jg < kColGroups; ++jg) {
        int32x4_t acc[4][4];
        for (int rp = 0; rp < 4; ++rp)
            for (int cp = 0; cp < 4; ++cp) acc[rp][cp] = vdupq_n_s32(0);

        for (int ms = 0; ms < blocks_k; ++ms) {
            const int8_t *a_tile = a_base + static_cast<size_t>(ms) * kPanelA;
            const int8_t *b_tile = b_base + static_cast<size_t>(ms) * kPanelB +
                                   static_cast<size_t>(jg) * kKR * kColsPerGroup;
            for (int kg = 0; kg < kKGroups; ++kg) {
                const int8_t *a_group = a_tile + static_cast<size_t>(kg) * 64;
                const int8_t *b_group = b_tile + static_cast<size_t>(kg) * 64;
                const int8x16_t A01 = vld1q_s8(a_group);
                const int8x16_t A23 = vld1q_s8(a_group + 16);
                const int8x16_t A45 = vld1q_s8(a_group + 32);
                const int8x16_t A67 = vld1q_s8(a_group + 48);
                const int8x16_t B01 = vld1q_s8(b_group);
                const int8x16_t B23 = vld1q_s8(b_group + 16);
                const int8x16_t B45 = vld1q_s8(b_group + 32);
                const int8x16_t B67 = vld1q_s8(b_group + 48);

                acc[0][0] = vmmlaq_s32(acc[0][0], A01, B01);
                acc[0][1] = vmmlaq_s32(acc[0][1], A01, B23);
                acc[0][2] = vmmlaq_s32(acc[0][2], A01, B45);
                acc[0][3] = vmmlaq_s32(acc[0][3], A01, B67);
                acc[1][0] = vmmlaq_s32(acc[1][0], A23, B01);
                acc[1][1] = vmmlaq_s32(acc[1][1], A23, B23);
                acc[1][2] = vmmlaq_s32(acc[1][2], A23, B45);
                acc[1][3] = vmmlaq_s32(acc[1][3], A23, B67);
                acc[2][0] = vmmlaq_s32(acc[2][0], A45, B01);
                acc[2][1] = vmmlaq_s32(acc[2][1], A45, B23);
                acc[2][2] = vmmlaq_s32(acc[2][2], A45, B45);
                acc[2][3] = vmmlaq_s32(acc[2][3], A45, B67);
                acc[3][0] = vmmlaq_s32(acc[3][0], A67, B01);
                acc[3][1] = vmmlaq_s32(acc[3][1], A67, B23);
                acc[3][2] = vmmlaq_s32(acc[3][2], A67, B45);
                acc[3][3] = vmmlaq_s32(acc[3][3], A67, B67);
            }
            if (xor_after_milestone) {
                uint32_t *out = tile_xor_out + static_cast<size_t>(ms) * tile_count + spatial_tile_id;
                const uint32_t x = xor_accumulators(acc);
                if (jg == 0) *out = x;
                else *out ^= x;
            }
        }
    }
}
#else
void case33_i8mm_micro_gemm_xor_fused_k(
        const std::int8_t *, const std::int8_t *, int, int, int, std::size_t, std::size_t, bool,
        std::uint32_t *) {}
#endif
