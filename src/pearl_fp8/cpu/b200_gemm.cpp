// Packing, dispatch and threading for the B200 FP8 matmul. Baseline C++ only: the AVX
// kernels live in b200_kernel_avx2.cpp and are entered after a CPUID check (x86-64 only).
#include "b200_gemm.hpp"

#include "b200_core.hpp"

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#if FP8_X86_64
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fp8 {
namespace {

using namespace detail;

// One unit of work is kUnitRows rows of A against one block of 32 B rows, all groups in
// order: its B block and accumulators stay in L1 across the rows. Measured on a Core
// Ultra 9 275HX: wider units are a few percent faster on one core, but small ones
// balance far better across P and E cores.
constexpr int kUnitRows = 16;
// Rows of A are packed in batches: at least kMinBatchRows, more when that is needed to
// give every thread several units, within kMaxPanelBytes of packed panels.
constexpr size_t kMinBatchRows = 256;
constexpr size_t kMaxPanelBytes = size_t(64) << 20;

#if FP8_X86_64
void cpuid(unsigned leaf, unsigned subleaf, unsigned regs[4]) {
#if defined(_MSC_VER)
    int out[4];
    __cpuidex(out, int(leaf), int(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = unsigned(out[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}
#endif // FP8_X86_64

struct CpuFeatures {
    bool avx2 = false;
    bool avxvnni = false;
};

CpuFeatures detect_cpu() {
    CpuFeatures f;
#if FP8_X86_64
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) return f;
    cpuid(1, 0, r);
    const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1;
    const bool popcnt = (r[2] >> 23) & 1;
    if (!osxsave || !avx) return f;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
    if ((xcr0 & 6) != 6) return f; // the OS must save XMM and YMM state
    cpuid(7, 0, r);
    const bool avx2 = (r[1] >> 5) & 1, bmi1 = (r[1] >> 3) & 1, bmi2 = (r[1] >> 8) & 1;
    cpuid(7, 1, r);
    const bool avxvnni = (r[0] >> 4) & 1;
    cpuid(0x80000000u, 0, r);
    bool lzcnt = false;
    if (r[0] >= 0x80000001u) {
        cpuid(0x80000001u, 0, r);
        lzcnt = (r[2] >> 5) & 1;
    }
    f.avx2 = avx2 && bmi1 && bmi2 && lzcnt && fma && popcnt;
    f.avxvnni = f.avx2 && avxvnni;
#endif
    return f;
}

const CpuFeatures& cpu() {
    static const CpuFeatures features = detect_cpu();
    return features;
}

int resolve_threads(int requested) {
#ifdef _OPENMP
    return requested > 0 ? requested : omp_get_max_threads();
#else
    (void)requested;
    return 1;
#endif
}

// A carry-in the integer model can hold: on the 2^-18 product grid and small enough
// that the accumulator stays inside int64 for any k <= kMaxK.
bool carry_on_grid(float c, double& scaled) {
    scaled = double(c) * kGridScale + 0.0; // + 0.0 turns -0 into +0
    return std::fabs(scaled) <= 9007199254740992.0 && scaled == std::trunc(scaled);
}

// Straightforward exact integer evaluation, one cell at a time.
void matmul_scalar(const uint8_t* a, size_t m, const uint8_t* b_codes, size_t kpad, size_t n, size_t k,
                   const float* carry, float* c, std::vector<uint8_t>& fallback, int threads) {
    const int rows = int(m);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && m * n * k > (size_t(1) << 20))
#endif
    for (int i = 0; i < rows; ++i) {
        const uint8_t* a_row = a + size_t(i) * k;
        for (size_t j = 0; j < n; ++j) {
            const uint8_t* b_row = b_codes + j * kpad;
            int64_t acc = 0;
            if (carry) {
                double scaled;
                if (!carry_on_grid(carry[size_t(i) * n + j], scaled)) {
                    fallback[size_t(i) * n + j] = 1;
                    continue;
                }
                acc = int64_t(scaled);
            }
            for (size_t g = 0; g < k; g += kGroup) {
                const int len = int(std::min<size_t>(kGroup, k - g));
                const GroupTerms t = scan_group(a_row + g, b_row + g, len);
                acc = collapse_group(acc, t.s, t.xs, t.lmin, a_row + g, b_row + g,
                                     [&](int tau) { return scan_offenders(a_row + g, b_row + g, len, tau); });
            }
            c[size_t(i) * n + j] = float(double(acc) * (1.0 / kGridScale));
        }
    }
    (void)threads;
}

// Packs one row of A into every `stride`-th panel.
void pack_a_row(const uint8_t* codes, size_t groups, APanel* panels, size_t stride) {
    RowGroup rg;
    const int low_limit = row_low_limit(codes, groups * kGroup);
    for (size_t g = 0; g < groups; ++g) {
        const uint8_t* src = codes + g * kGroup;
        quantize_group(src, low_limit, rg);
        APanel& p = panels[g * stride];
        for (int pair = 0; pair < 16; ++pair)
            p.pair[pair] = int32_t(uint32_t(uint16_t(rg.v16[2 * pair])) | uint32_t(uint16_t(rg.v16[2 * pair + 1])) << 16);
        for (int u = 0; u < kGroup; ++u) p.xp[u] = kTab.xp[src[u]];
        p.c0 = double(uint64_t(1) << rg.shift);
        p.ss = rg.ss;
        p.low_mask = rg.low_mask;
        p.lo_min = rg.lo_min;
        p.lo_high = rg.lo_high;
        p.xp_min = rg.xp_min;
        p.pad = 0;
        p.shift = uint32_t(rg.shift);
        p.wide = rg.wide;
    }
}

} // namespace

struct PackedB::Impl {
    size_t n = 0, k = 0, groups = 0, kpad = 0, col_blocks = 0;
    std::vector<uint8_t> codes; // [n][kpad], zero padded
    std::vector<BBlock> blocks; // [col_blocks][groups]
    std::vector<BCells> cells;  // [col_blocks][groups]
};

PackedB::PackedB(const uint8_t* b, size_t n, size_t k, int threads) : impl_(std::make_unique<Impl>()) {
    Impl& p = *impl_;
    p.n = n;
    p.k = k;
    p.groups = (k + kGroup - 1) / kGroup;
    p.kpad = p.groups * kGroup;
    p.col_blocks = (n + 31) / 32;
    p.codes.assign(n * p.kpad, 0);
    p.blocks.resize(p.col_blocks * p.groups);
    p.cells.resize(p.col_blocks * p.groups);
    const int nthreads = resolve_threads(threads);
    const int col_blocks = int(p.col_blocks);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1 && n * k > (size_t(1) << 18))
#endif
    for (int jb = 0; jb < col_blocks; ++jb) {
        RowGroup rg;
        const uint8_t zeros[kGroup] = {};
        int low_limit[32] = {};
        for (int cell = 0; cell < 32; ++cell) {
            const size_t j = size_t(jb) * 32 + cell;
            if (j >= n) continue;
            if (k) std::memcpy(&p.codes[j * p.kpad], b + j * k, k);
            low_limit[cell] = row_low_limit(p.codes.data() + j * p.kpad, p.kpad);
        }
        for (size_t g = 0; g < p.groups; ++g) {
            BBlock& blk = p.blocks[size_t(jb) * p.groups + g];
            BCells& cells = p.cells[size_t(jb) * p.groups + g];
            blk.wide = 0;
            blk.ss_max = 0.0;
            for (int slot = 0; slot < 32; ++slot) {
                const int cell = kSlots.cell[slot];
                const size_t j = size_t(jb) * 32 + cell;
                const uint8_t* src = j < n ? &p.codes[j * p.kpad + g * kGroup] : zeros;
                quantize_group(src, low_limit[cell], rg);
                for (int u = 0; u < kGroup; ++u) {
                    blk.v16[u / 2][cell / 8][2 * lane32(cell % 8) + (u & 1)] = rg.v16[u];
                    cells.v16[cell][u] = rg.v16[u];
                    cells.xp[cell][u] = kTab.xp[src[u]];
                }
                blk.low_mask[slot] = rg.low_mask;
                blk.lo_high27[slot] = uint8_t(std::min(int(rg.lo_high) + kGridBias, 255));
                blk.lo_min27[slot] = uint8_t(std::min(int(rg.lo_min) + kGridBias, 255));
                blk.xs36[slot] = rg.xp_min == 255 ? uint8_t(0) : uint8_t(34 + 2 - rg.xp_min);
                blk.scale[cell] = double(uint64_t(1) << rg.shift);
                blk.shift[cell] = uint8_t(rg.shift);
                blk.ss_max = std::max(blk.ss_max, rg.ss);
                blk.wide |= uint32_t(rg.wide) << slot;
            }
        }
    }
    (void)nthreads;
}

PackedB::~PackedB() = default;
PackedB::PackedB(PackedB&&) noexcept = default;
PackedB& PackedB::operator=(PackedB&&) noexcept = default;
size_t PackedB::n() const { return impl_->n; }
size_t PackedB::k() const { return impl_->k; }
size_t PackedB::packed_bytes() const {
    return impl_->codes.size() + impl_->blocks.size() * sizeof(BBlock) + impl_->cells.size() * sizeof(BCells);
}

bool isa_available(Isa isa) {
    switch (isa) {
    case Isa::Avx2: return cpu().avx2;
    case Isa::AvxVnni: return cpu().avxvnni;
    default: return true;
    }
}

Isa best_isa() { return cpu().avxvnni ? Isa::AvxVnni : cpu().avx2 ? Isa::Avx2 : Isa::Scalar; }

const char* isa_name(Isa isa) {
    switch (isa) {
    case Isa::Scalar: return "scalar";
    case Isa::Avx2: return "avx2";
    case Isa::AvxVnni: return "avx-vnni";
    default: return "auto";
    }
}

bool b200_matmul(const uint8_t* a, size_t m, const PackedB& packed, const float* carry, float* c,
                 const GemmOptions& options) {
    const PackedB::Impl& pb = packed.impl();
    const size_t n = pb.n, k = pb.k, groups = pb.groups, kpad = pb.kpad;
    if (options.stats) *options.stats = GemmStats{};
    if (k > kMaxK) return false;
    const Isa isa = options.isa == Isa::Auto ? best_isa() : options.isa;
    if (!isa_available(isa)) return false;
    if (m == 0 || n == 0) return true;
    if (carry)
        for (size_t i = 0; i < m * n; ++i)
            if (!std::isfinite(carry[i])) return false;

    const int threads = resolve_threads(options.threads);
    // Cells whose carry-in is off the product grid are replayed with the reference.
    std::vector<uint8_t> fallback;
    if (carry) fallback.assign(m * n, 0);

    if (isa == Isa::Scalar) {
        matmul_scalar(a, m, pb.codes.data(), kpad, n, k, carry, c, fallback, threads);
    } else {
        void (*const kernel)(UnitArgs&) = isa == Isa::AvxVnni ? run_unit_avxvnni : run_unit_avx2;
        const size_t col_blocks = pb.col_blocks;
        size_t batch_rows = std::max(kMinBatchRows, (size_t(4) * threads + col_blocks - 1) / col_blocks * kUnitRows);
        batch_rows = std::min(batch_rows, kMaxPanelBytes / (std::max<size_t>(groups, 1) * sizeof(APanel)) / kUnitRows * kUnitRows);
        batch_rows = std::min(std::max<size_t>(batch_rows, kUnitRows), m);
        // Panels of one unit of rows are stored group-major: [row unit][group][row in unit].
        const size_t unit_panels = size_t(kUnitRows) * groups;
        std::vector<APanel> panels((batch_rows + kUnitRows - 1) / kUnitRows * unit_panels);
        std::vector<uint8_t> a_pad; // zero-padded copy of the batch, only when k % 32 != 0
        if (kpad != k) a_pad.assign(batch_rows * kpad, 0);
        uint64_t fixups = 0, wide = 0;

        for (size_t row0 = 0; row0 < m; row0 += batch_rows) {
            const int rows = int(std::min(batch_rows, m - row0));
            const uint8_t* a_codes = a + row0 * k;
            if (kpad != k) {
                for (int r = 0; r < rows; ++r) std::memcpy(&a_pad[size_t(r) * kpad], a + (row0 + r) * k, k);
                a_codes = a_pad.data();
            }
            const int row_units = (rows + kUnitRows - 1) / kUnitRows;
            const int units = row_units * int(col_blocks);
            const bool parallel = threads > 1 && size_t(rows) * n * k > (size_t(1) << 20);
            // Units are handed out a few at a time, in column order, so that a thread tends to
            // stay on one B block; singly when there are too few to keep every thread busy.
            const int chunk = std::clamp(units / (8 * threads), 1, 4);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : fixups, wide) if (parallel)
#endif
            {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int r = 0; r < rows; ++r)
                    pack_a_row(a_codes + size_t(r) * kpad, groups,
                               panels.data() + size_t(r / kUnitRows) * unit_panels + r % kUnitRows, kUnitRows);

                std::vector<StateBlock> state(size_t(2) * kUnitRows);
                std::vector<SumBlock> sums(kUnitRows);
                std::vector<uint32_t> slow(kUnitRows), wide_slots(kUnitRows), pass(kUnitRows);
                std::vector<uint16_t> items(2 * (size_t(32) * kUnitRows + 8));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, chunk)
#endif
                for (int unit = 0; unit < units; ++unit) {
                    // Column by column, so that consecutive units share their B block.
                    const int r0 = (unit % row_units) * kUnitRows;
                    const size_t jb = size_t(unit / row_units), j0 = jb * 32;
                    UnitArgs args{};
                    args.rows = std::min(kUnitRows, rows - r0);
                    args.cells = int(std::min<size_t>(32, n - j0));
                    args.groups = int(groups);
                    args.a = panels.data() + size_t(r0 / kUnitRows) * unit_panels;
                    args.a_stride = kUnitRows;
                    args.b = pb.blocks.data() + jb * groups;
                    args.b_cells = pb.cells.data() + jb * groups;
                    args.a_codes = a_codes + size_t(r0) * kpad;
                    args.b_codes = pb.codes.data() + j0 * kpad;
                    args.kpad = kpad;
                    args.pairs = kGroup / 2;
                    args.state = state.data();
                    args.sums = sums.data();
                    args.slow = slow.data();
                    args.wide = wide_slots.data();
                    args.pass = pass.data();
                    args.items = items.data();

                    // Parity 0 holds the carry-in; the kernel alternates planes per group.
                    for (int r = 0; r < args.rows; ++r) {
                        StateBlock& sb = state[r];
                        std::memset(sb.c, 0, sizeof sb.c);
                        std::memset(sb.grid, 255, sizeof sb.grid);
                        if (!carry) continue;
                        const size_t at = (row0 + r0 + r) * n + j0;
                        for (int slot = 0; slot < 32; ++slot) {
                            const int cell = kSlots.cell[slot];
                            if (cell >= args.cells) continue;
                            if (!carry_on_grid(carry[at + cell], sb.c[cell])) {
                                sb.c[cell] = 0.0;
                                fallback[at + cell] = 1;
                            }
                            sb.grid[slot] = grid_byte(int64_t(sb.c[cell]));
                        }
                    }
                    kernel(args);
                    fixups += args.n_fixups;
                    wide += args.n_wide;

                    const StateBlock* result = state.data() + (groups & 1) * size_t(args.rows);
                    for (int r = 0; r < args.rows; ++r) {
                        float* out = c + (row0 + r0 + r) * n + j0;
                        for (int cell = 0; cell < args.cells; ++cell)
                            out[cell] = float(result[r].c[cell] * (1.0 / kGridScale));
                    }
                }
            }
            (void)parallel;
            (void)chunk;
        }
        if (options.stats) {
            options.stats->cell_groups = uint64_t(m) * n * groups;
            options.stats->fixups = fixups;
            options.stats->wide = wide;
        }
    }

    if (carry) {
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j)
                if (fallback[i * n + j] &&
                    !b200_matmul_reference(a + i * k, pb.codes.data() + j * kpad, carry + i * n + j, c + i * n + j, 1,
                                           1, k))
                    return false;
    }
    return true;
}

bool b200_matmul(const uint8_t* a, const uint8_t* b, const float* carry, float* c, size_t m, size_t n, size_t k,
                 const GemmOptions& options) {
    if (k > kMaxK) return false;
    return b200_matmul(a, m, PackedB(b, n, k, options.threads), carry, c, options);
}

} // namespace fp8
