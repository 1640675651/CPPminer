// Internal: integer model of the B200 FP8 accumulation group, shared by the scalar
// and SIMD paths. Not part of the public interface (see b200_gemm.hpp).
//
// Fixed-point convention. An e4m3 value is sig * 2^(e - 10) with sig in [0, 15] and
// e in [1, 15] (subnormals use e = 1). Operands are held as V = +-sig << (e - 1), an
// integer in units of 2^-9. Products, their sums and the running accumulator C are
// integers in units of 2^-18, and every exponent below is a bit position on that grid:
//
//   lo(V)          lowest set bit of an operand            product: lo_a + lo_b
//   xs             4 + e_a + e_b of the largest product    (its stored, unnormalised exponent)
//   top(C)         highest set bit of the accumulator
//   tau            max(top(C), xs) - 25                    the window's least significant bit
//
// One group collapses to RZ24(trunc(C, tau) + sum_u trunc(a_u * b_u, tau)), where trunc
// drops magnitude bits below 2^tau and RZ24 keeps the top 24 bits (FP32, toward zero).
#pragma once

// The SIMD kernels need 64-bit x86; every other CPU (ARM) runs the scalar path.
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define FP8_X86_64 1
#else
#define FP8_X86_64 0
#endif

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace fp8::detail {

inline constexpr int kGroup = 32;       // products per hardware accumulation group
inline constexpr int kWindowBits = 25;  // fractional bits kept below the anchor
inline constexpr int kLoZero = 60;      // "lowest set bit" of a zero operand; > any tau
inline constexpr size_t kMaxK = size_t(1) << 20;
inline constexpr double kGridScale = 262144.0;  // 2^18

struct E4m3Tables {
    int32_t v[256];  // +-sig << (e - 1)
    uint8_t lo[256]; // lowest set bit of v; kLoZero for zero
    uint8_t xp[256]; // 15 - e; 255 for zero
};

constexpr E4m3Tables make_e4m3_tables() {
    E4m3Tables t{};
    for (int c = 0; c < 256; ++c) {
        const int ef = (c >> 3) & 0xF;
        const int sig = ef ? ((c & 7) | 8) : (c & 7);
        const int e = ef ? ef : 1;
        const int32_t mag = int32_t(sig) << (e - 1);
        t.v[c] = (c & 0x80) ? -mag : mag;
        t.lo[c] = sig ? uint8_t(e - 1 + std::countr_zero(unsigned(sig))) : uint8_t(kLoZero);
        t.xp[c] = sig ? uint8_t(15 - e) : uint8_t(255);
    }
    return t;
}

// Codes 0x7F / 0xFF are NaN in e4m3. The protocol bans them before the matmul; like
// its replay, this model does not test for them and decodes them as +-480.
inline constexpr E4m3Tables kTab = make_e4m3_tables();

inline int64_t rz24(int64_t v) noexcept {
    uint64_t mag = v < 0 ? uint64_t(0) - uint64_t(v) : uint64_t(v);
    const int width = std::bit_width(mag);
    if (width > 24) mag &= ~uint64_t(0) << (width - 24);
    return v < 0 ? -int64_t(mag) : int64_t(mag);
}

// Collapse one group. `c` is the carry, `s` the exact sum of the group's products.
// `xs` is 0 when every product is zero. `lmin` is min(lo_a + lo_b) over the non-zero
// products. `offenders(tau)` returns a bit per product index u that is non-zero and
// has a set bit below 2^tau; it is only called when such a product exists.
template <class Offenders>
inline int64_t collapse_group(int64_t c, int64_t s, int xs, int lmin, const uint8_t* a, const uint8_t* b,
                              Offenders&& offenders) noexcept {
    if (xs == 0) return c; // only the carry: RZ24 of an FP32 value is the identity
    const uint64_t cmag = c < 0 ? uint64_t(0) - uint64_t(c) : uint64_t(c);
    const int ctop = cmag ? std::bit_width(cmag) - 1 : -1; // a zero carry does not anchor
    const int tau = std::max(ctop, xs) - kWindowBits;
    int64_t acc = c + s;
    if (tau > 0) {
        const uint64_t low = (uint64_t(1) << tau) - 1;
        const int64_t cres = int64_t(cmag & low);
        acc -= c < 0 ? -cres : cres;
        if (tau > lmin) {
            for (uint32_t mask = offenders(tau); mask; mask &= mask - 1) {
                const int u = std::countr_zero(mask);
                const int64_t w = int64_t(kTab.v[a[u]]) * kTab.v[b[u]];
                const int64_t res = int64_t(uint64_t(w < 0 ? -w : w) & low);
                acc -= w < 0 ? -res : res;
            }
        }
    }
    return rz24(acc);
}

struct GroupTerms {
    int64_t s;
    int xs;
    int lmin;
};

// Scalar evaluation of a group's sum and exponent bounds over `len` <= 32 products.
inline GroupTerms scan_group(const uint8_t* a, const uint8_t* b, int len) noexcept {
    int64_t s = 0;
    int xpmin = 510, lmin = 2 * kLoZero;
    for (int u = 0; u < len; ++u) {
        const int32_t va = kTab.v[a[u]], vb = kTab.v[b[u]];
        if (va == 0 || vb == 0) continue;
        s += int64_t(va) * vb;
        xpmin = std::min(xpmin, int(kTab.xp[a[u]]) + int(kTab.xp[b[u]]));
        lmin = std::min(lmin, int(kTab.lo[a[u]]) + int(kTab.lo[b[u]]));
    }
    return {s, xpmin == 510 ? 0 : 34 - xpmin, lmin};
}

inline uint32_t scan_offenders(const uint8_t* a, const uint8_t* b, int len, int tau) noexcept {
    uint32_t mask = 0;
    for (int u = 0; u < len; ++u)
        if (int(kTab.lo[a[u]]) + int(kTab.lo[b[u]]) < tau) mask |= uint32_t(1) << u;
    return mask; // a zero operand contributes kLoZero, which no tau reaches
}

// ---- packed operands for the SIMD kernel ---------------------------------------------
//
// The vector path does not look at the 32 products of a group one by one to decide
// whether a term loses bits. It works from bounds, per cell and group:
//
//   From four numbers per row group, a bound on the window from above and on the
//   lowest product bit from below:
//     xp_min    15 - e of the largest operand         xs <= 34 - (xp_min_a + xp_min_b)
//     low_mask  the "low" operands: lowest set bit within kLowSpan of the row's lowest
//     lo_min    lowest set bit of any operand
//     lo_high   lowest set bit of any operand that is not low
//   If no product pairs two low operands (the masks do not intersect), every product's
//   lowest bit is at least lb = min(lo_min_a + lo_high_b, lo_high_a + lo_min_b). Low
//   operands are in practice the quantiser's "strip" codes, so the bound is tight
//   unless two of them meet in one column.
//
//   For the accumulator, a "grid": a bit position below which C has no set bit. C is a
//   24-bit number, so top(C) - 23 is one; the lowest bit of everything added so far is
//   another, and it is tracked per cell from one group to the next.
//
// With xs' the bound on xs and anchor = max(top(C), xs'), no term can lose bits when
//   anchor - 25 <= min(lb, max(grid, top(C) - 23)),
// and the right-hand side is the next group's grid. Cells that fail the test take the
// exact path, which also resets their grid to the accumulator's true lowest set bit.
//
// These tests run on bytes, 32 cells per vector, biased so that everything is unsigned:
//   T = top + 2 (0 for C == 0)      X = xs' + 2 (0 without products)
//   L = lb + 27                     G = grid + 27 (255 while C has always been zero)
//   G_next = min(max(G, T + 2), L)  fast path iff max(T, X) <= G_next

inline constexpr int kLowSpan = 5;
inline constexpr int kGridBias = 27;
// One int32 holds a group's sum of 16-bit products when |a|2^2 * |b|2^2 < 2^62
// (Cauchy-Schwarz); the margin covers the rounding of the double product.
inline constexpr double kOneLimbLimit = 4.61e18;

// The byte tests see a block's 32 cells in "slot" order: the order in which narrowing
// the accumulators' exponents from 64-bit lanes to bytes leaves them (shuffle_ps of the
// high halves, then two in-lane packs).
constexpr int slot_cell(int slot) {
    return 16 * ((slot >> 3) & 1) + 4 * ((slot >> 1) & 3) + 2 * (slot >> 4) + (slot & 1);
}

struct SlotTables {
    uint8_t cell[32];   // slot -> cell
    uint32_t valid[33]; // [count]: the slots of cells 0 .. count - 1
};

constexpr SlotTables make_slot_tables() {
    SlotTables t{};
    for (int slot = 0; slot < 32; ++slot) {
        t.cell[slot] = uint8_t(slot_cell(slot));
        for (int count = slot_cell(slot) + 1; count <= 32; ++count) t.valid[count] |= uint32_t(1) << slot;
    }
    return t;
}

inline constexpr SlotTables kSlots = make_slot_tables();

// The grid byte of an accumulator value (on the 2^-18 grid).
inline uint8_t grid_byte(int64_t c) noexcept {
    return c ? uint8_t(std::countr_zero(uint64_t(c)) + kGridBias) : uint8_t(255);
}

// One group of one A row.
struct alignas(64) APanel {
    int32_t pair[16];  // V >> shift as int16, entries 2p and 2p + 1 in one int32
    uint8_t xp[32];    // 15 - e per product, 255 for zero (exact path)
    double c0;         // 2^shift
    double ss;         // sum of the squared 16-bit operands
    uint32_t low_mask; // bit per product
    uint8_t lo_min;    // the bounds; 255 where there is no such operand
    uint8_t lo_high;
    uint8_t xp_min;
    uint8_t pad;
    uint32_t shift;
    uint32_t wide;     // group does not fit 16 bits at any exact shift
};
static_assert(sizeof(APanel) == 128);

// One group of 32 B rows ("cells"), transposed so that cells run along the SIMD axis.
//   v16: within its 8-cell vector, cell c sits in int32 lane lane32(c), so that each run
//        of 4 consecutive cells ("quad") lands in the four 64-bit lanes of a vector
//        without any shuffle: quad 0 in the even lanes, quad 1 in the odd lanes.
struct alignas(64) BBlock {
    int16_t v16[16][4][16]; // [product pair][cell / 8][2 * lane32(cell % 8) + (u & 1)]
    double scale[32];       // 2^shift per cell
    uint32_t low_mask[32];  // [slot]: bit per product
    uint8_t lo_high27[32];  // [slot]: lo_high + 27, saturating; added to APanel::lo_min
    uint8_t lo_min27[32];   // [slot]: lo_min + 27, saturating; added to APanel::lo_high
    uint8_t xs36[32];       // [slot]: 36 - xp_min, 0 for an all-zero group
    uint8_t shift[32];      // [cell]
    double ss_max;          // largest sum of squared 16-bit operands of any cell
    uint32_t wide;          // bit per slot
    uint8_t pad[52];
};
static_assert(sizeof(BBlock) == 2624);

// Per cell, in cell order: what the exact path reads.
struct alignas(64) BCells {
    int16_t v16[32][32]; // [cell][u]
    uint8_t xp[32][32];  // [cell][u]: 15 - e, 255 for zero
};

constexpr int lane32(int cell8) { return cell8 < 4 ? 2 * cell8 : 2 * (cell8 - 4) + 1; }

// Accumulators of one A row against one B block.
struct alignas(64) StateBlock {
    double c[32];     // [cell]: the accumulator on the 2^-18 grid
    uint8_t grid[32]; // [slot]: grid + 27
};

// 16-bit form of one row group, v >> shift for the largest exact shift, and its bounds.
struct RowGroup {
    int16_t v16[32];
    int shift;
    bool wide;
    uint32_t low_mask;
    uint8_t lo_min, lo_high, xp_min; // 255 when there is no such operand
    double ss;
};

// Operands of a row with their lowest set bit below this are "low".
inline int row_low_limit(const uint8_t* codes, size_t len) noexcept {
    int minlo = kLoZero;
    for (size_t u = 0; u < len; ++u)
        if (kTab.v[codes[u]]) minlo = std::min(minlo, int(kTab.lo[codes[u]]));
    return minlo + kLowSpan;
}

inline void quantize_group(const uint8_t* codes, int low_limit, RowGroup& out) noexcept {
    int minlo = kLoZero, minhigh = kLoZero, xpmin = 255;
    int32_t maxabs = 0;
    uint32_t mask = 0;
    for (int u = 0; u < kGroup; ++u) {
        const int32_t v = kTab.v[codes[u]];
        if (v == 0) continue;
        const int lo = kTab.lo[codes[u]];
        minlo = std::min(minlo, lo);
        maxabs = std::max(maxabs, v < 0 ? -v : v);
        xpmin = std::min(xpmin, int(kTab.xp[codes[u]]));
        if (lo < low_limit)
            mask |= uint32_t(1) << u;
        else
            minhigh = std::min(minhigh, lo);
    }
    out.shift = minlo == kLoZero ? 0 : minlo;
    out.wide = (maxabs >> out.shift) > 32767;
    int64_t ss = 0;
    for (int u = 0; u < kGroup; ++u) {
        out.v16[u] = out.wide ? int16_t(0) : int16_t(kTab.v[codes[u]] >> out.shift);
        ss += int64_t(out.v16[u]) * out.v16[u];
    }
    out.low_mask = mask;
    out.lo_min = uint8_t(minlo == kLoZero ? 255 : minlo);
    out.lo_high = uint8_t(minhigh == kLoZero ? 255 : minhigh);
    out.xp_min = uint8_t(xpmin);
    out.ss = double(ss);
}

// The scaled 16-bit product sums of one row's cells in the current group.
struct alignas(64) SumBlock {
    double s[32]; // [cell]
};

// The positions of the set bits of a byte, as 16-bit lanes (the rest zero).
struct BitIndexTable {
    alignas(16) uint16_t at[256][8];
};

constexpr BitIndexTable make_bit_index() {
    BitIndexTable t{};
    for (int bits = 0; bits < 256; ++bits)
        for (int bit = 0, n = 0; bit < 8; ++bit)
            if (bits >> bit & 1) t.at[bits][n++] = uint16_t(bit);
    return t;
}

inline constexpr BitIndexTable kBitIndex = make_bit_index();

// Work for one unit: `rows` rows of A against one block of 32 B rows, all groups in order.
struct UnitArgs {
    const APanel* a;        // [groups][a_stride], the unit's rows side by side
    const BBlock* b;        // [groups], this column block
    const BCells* b_cells;  // [groups]
    const uint8_t* a_codes; // [rows][kpad], zero padded
    const uint8_t* b_codes; // [cells][kpad], this column block's rows
    size_t kpad;
    size_t a_stride;
    int rows;   // at most 2047
    int cells;  // 32, fewer in the last column block
    int groups;
    // Inner loop bound (16 product pairs). It arrives as data so the compiler keeps
    // the loops rolled: unrolled, MSVC spills the accumulators.
    int pairs;
    StateBlock* state; // [2][rows]; parity 0 holds the carry on entry, parity groups & 1 the result
    // Scratch.
    SumBlock* sums;  // [rows]
    uint32_t* slow;  // [rows]: the slots to redo exactly in the current group
    uint32_t* wide;  // [rows]: those among them whose 16-bit sum is unusable
    uint32_t* pass;  // [rows]: the slots that passed the byte test (they may still pair two low operands)
    uint16_t* items; // [2][32 * rows + 8]: two work lists of row << 5 | slot
    uint64_t n_fixups; // out: cell groups that left the vector path
    uint64_t n_wide;   // out: cell groups whose 16-bit sum was unusable
};

void run_unit_avx2(UnitArgs& args);
void run_unit_avxvnni(UnitArgs& args);

} // namespace fp8::detail
