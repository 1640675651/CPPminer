// Pearl V4 exact FP8 arithmetic: CPU reference.
//
// Bit-exact port of upstream pearl-research-labs/pearl @683a6d98
// zk-pow/src/v4/api/{utils.rs,dtype.rs}: the B200 (`kind::f8f6f4`) FP8 MMA
// datapath, the E4M3FN encoder and the 16-lane ticket fold. Backend kernels
// are checked against this file; this file is checked against the upstream
// fixtures (tests/pearl_fp8_fixtures.inc).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pearl_fp8 {

constexpr int kGroupProducts = 32;   // MMA_GROUP_PRODUCTS
constexpr int kJackpotEntries = 16;  // JACKPOT_ENTRIES

// Exact decode of one finite E4M3FN byte.
float fp8_to_f32(uint8_t x);

// FP32 -> E4M3FN, ties to even, signed zero kept, finite overflow saturates
// to +-448. Returns -1 for NaN/inf (upstream rejects those).
int f32_to_fp8(float x);

// B200 FP8 matmul. `a` is m x k, `b` is n x k (both row-major; b holds the
// transposed operand). `carry`, if non-null, is the m x n FP32 carry-in.
// Writes m x n FP32 bit patterns to `out`. Returns false if a carry-in is
// non-finite or a result would overflow FP32 (upstream panics/errs there).
bool b200_matmul(const uint8_t *a, const uint8_t *b, const uint32_t *carry,
                 uint32_t *out, int m, int n, int k);

// Same, recording each cell's FP32 accumulator after every group
// (ceil(k/32) values per cell, last == final) - what the jackpot policy reads.
bool b200_matmul_partials(const uint8_t *a, const uint8_t *b, int m, int n, int k,
                          std::vector<std::vector<uint32_t>> &partials);

// Ticket message for one h x w tile given as row-major FP32 bits. Lanes are
// 16 consecutive row-major chunks; each lane starts at 0 and folds
// lane = rotl32(lane * 0x9E3779B1 + bits, 13). Writes 64 bytes (LE lanes).
void tile_fold(const uint32_t *tile_bits, int tile_elems, uint8_t out[64]);

}  // namespace pearl_fp8
