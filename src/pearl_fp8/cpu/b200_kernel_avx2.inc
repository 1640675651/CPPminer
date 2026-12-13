// Kernel body, included by b200_kernel_avx2.cpp once per instruction set with
//   FP8_KERNEL_NAME    function name
//   FP8_KERNEL_TARGET  target attribute string (ignored by MSVC)
//   FP8_DP(acc, x, y)  acc + pairwise int16 dot product of x and y, as wrapping int32 lanes
//
// Per group: a sweep over the unit's rows that has no data-dependent branch except the
// choice of dot product, then the exact path for the cells the sweep could not clear.

FP8_TARGET(FP8_KERNEL_TARGET)
void FP8_KERNEL_NAME(UnitArgs& args) {
    const __m256d mask24 = _mm256_castsi256_pd(_mm256_set1_epi64x(int64_t(0xFFFFFFFFE0000000ull)));
    const __m256i low32 = _mm256_set1_epi64x(0xFFFFFFFFll);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i bias32 = _mm256_set1_epi32(int(0x80000000u));
    const __m256i low_byte = _mm256_set1_epi16(0x00FF);
    // An int32 sum biased by 2^31 (two limbs: (hi << 8) + lo, each biased), read as the double 2^52 + value.
    const __m256i exp52 = _mm256_set1_epi64x(0x4330000000000000ll);
    const __m256d unbias1 = _mm256_set1_pd(0x1p52 + 0x1p31);
    const __m256d unbias2 = _mm256_set1_pd(0x1p52 + 0x1p39 + 0x1p31);
    // The exponent field of a double, in a 16-bit lane; less 1021 it is top + 2.
    const __m256i exp_field = _mm256_set1_epi16(0x07FF);
    const __m256i exp_bias = _mm256_set1_epi16(1023 - 2);
    const __m256i two = _mm256_set1_epi8(2);
    const int rows = args.rows, groups = args.groups;
    const int pairs = args.pairs;
    const uint32_t valid = kSlots.valid[args.cells]; // cells past n are zero padding
    uint64_t n_fixups = 0, n_wide = 0;

    for (int g = 0; g < groups; ++g) {
        const StateBlock* cur_plane = args.state + (g & 1) * size_t(rows);
        StateBlock* nxt_plane = args.state + ((g + 1) & 1) * size_t(rows);
        const APanel* a_group = args.a + size_t(g) * args.a_stride;
        const BBlock& bb = args.b[g];
        const BCells& cells = args.b_cells[g];

        for (int r = 0; r < rows; ++r) {
            const APanel& ap = a_group[r];
            const double* cur = cur_plane[r].c;
            double* nxt = nxt_plane[r].c;
            double* sums = args.sums[r].s;

            // ---- Which cells can take the vector path: byte tests, 32 cells at once, in
            // slot order (see b200_core.hpp for the quantities and their biases).
            // T: the accumulators' exponents. The high halves of 8 doubles per shuffle,
            // then narrowed 32 -> 16 -> 8 bits.
#define FP8_EXP(k)                                                                                                    \
    _mm256_srai_epi32(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(_mm256_load_pd(cur + 8 * (k))),          \
                                                            _mm256_castpd_ps(_mm256_load_pd(cur + 8 * (k) + 4)),      \
                                                            0xDD)),                                                   \
                      20)
            const __m256i e01 = _mm256_and_si256(_mm256_packs_epi32(FP8_EXP(0), FP8_EXP(1)), exp_field);
            const __m256i e23 = _mm256_and_si256(_mm256_packs_epi32(FP8_EXP(2), FP8_EXP(3)), exp_field);
#undef FP8_EXP
            const __m256i t = _mm256_packus_epi16(_mm256_subs_epu16(e01, exp_bias), _mm256_subs_epu16(e23, exp_bias));
            // L and X from the row groups' summaries.
            const __m256i l = _mm256_min_epu8(
                _mm256_adds_epu8(_mm256_set1_epi8(char(ap.lo_min)), _mm256_load_si256((const __m256i*)bb.lo_high27)),
                _mm256_adds_epu8(_mm256_set1_epi8(char(ap.lo_high)), _mm256_load_si256((const __m256i*)bb.lo_min27)));
            const __m256i x =
                _mm256_subs_epu8(_mm256_load_si256((const __m256i*)bb.xs36), _mm256_set1_epi8(char(ap.xp_min)));
            // The grid for the next group, and the test against the anchor.
            const __m256i g_now =
                _mm256_max_epu8(_mm256_load_si256((const __m256i*)cur_plane[r].grid), _mm256_adds_epu8(t, two));
            const __m256i g_next = _mm256_min_epu8(g_now, l);
            _mm256_store_si256((__m256i*)nxt_plane[r].grid, g_next);
            const __m256i anchor = _mm256_max_epu8(t, x);
            uint32_t fast = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(anchor, g_next), g_next)));
            // L is only a bound where no product pairs two low operands.
            const __m256i a_low = _mm256_set1_epi32(int(ap.low_mask));
            uint32_t clear = 0;
            for (int v = 0; v < 4; ++v) {
                const __m256i both = _mm256_and_si256(a_low, _mm256_load_si256((const __m256i*)(bb.low_mask + 8 * v)));
                clear |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(both, zero)))) << (8 * v);
            }
            args.pass[r] = fast;
            fast &= clear;
            // The cells to redo: those that failed, and those whose 16-bit sum is unusable.
            const uint32_t wide_slots = (ap.wide ? ~uint32_t(0) : bb.wide) & valid;
            args.wide[r] = wide_slots;
            args.slow[r] = (~fast | wide_slots) & valid;

            // ---- One step of the chain for 4 cells, in FP64: when no term loses bits to
            // the window, C + S is exact and RZ24 is a mask on the significand. `xd` is
            // 2^52 + the biased product sum; the fused multiply-subtract removes the bias
            // and applies the A row's scale in one exact step.
            const __m256d c0 = _mm256_broadcast_sd(&ap.c0);
#define FP8_CHAIN(q, xd, unbias_c0)                                                                                   \
    {                                                                                                                 \
        const __m256d dot = _mm256_fmsub_pd(_mm256_castsi256_pd(xd), c0, unbias_c0);                                  \
        const __m256d sum = _mm256_mul_pd(dot, _mm256_load_pd(bb.scale + 4 * (q)));                                   \
        _mm256_store_pd(sums + 4 * (q), sum);                                                                         \
        _mm256_store_pd(nxt + 4 * (q), _mm256_and_pd(_mm256_add_pd(sum, _mm256_load_pd(cur + 4 * (q))), mask24));     \
    }

            // ---- Exact sum of the 32 products, 8 cells per vector. Quad 0 of each vector
            // sits in the even int32 lanes, quad 1 in the odd ones.
            if (ap.ss * bb.ss_max < kOneLimbLimit) {
                // The sums fit int32. Two accumulator sets keep the dependency chains short.
                const __m256d unbias1_c0 = _mm256_mul_pd(unbias1, c0);
                __m256i w0 = bias32, w1 = bias32, w2 = bias32, w3 = bias32;
                __m256i x0 = zero, x1 = zero, x2 = zero, x3 = zero;
                for (int p = 0; p < pairs; p += 2) {
                    const __m256i* bp = (const __m256i*)bb.v16[p];
                    const __m256i a0 = _mm256_set1_epi32(ap.pair[p]);
                    const __m256i a1 = _mm256_set1_epi32(ap.pair[p + 1]);
                    w0 = FP8_DP(w0, a0, _mm256_load_si256(bp));
                    w1 = FP8_DP(w1, a0, _mm256_load_si256(bp + 1));
                    w2 = FP8_DP(w2, a0, _mm256_load_si256(bp + 2));
                    w3 = FP8_DP(w3, a0, _mm256_load_si256(bp + 3));
                    x0 = FP8_DP(x0, a1, _mm256_load_si256(bp + 4));
                    x1 = FP8_DP(x1, a1, _mm256_load_si256(bp + 5));
                    x2 = FP8_DP(x2, a1, _mm256_load_si256(bp + 6));
                    x3 = FP8_DP(x3, a1, _mm256_load_si256(bp + 7));
                }
                w0 = _mm256_add_epi32(w0, x0);
                w1 = _mm256_add_epi32(w1, x1);
                w2 = _mm256_add_epi32(w2, x2);
                w3 = _mm256_add_epi32(w3, x3);
#define FP8_EVEN(w) _mm256_blend_epi32(exp52, w, 0x55)
#define FP8_ODD(w) _mm256_or_si256(_mm256_srli_epi64(w, 32), exp52)
                FP8_CHAIN(0, FP8_EVEN(w0), unbias1_c0)
                FP8_CHAIN(1, FP8_ODD(w0), unbias1_c0)
                FP8_CHAIN(2, FP8_EVEN(w1), unbias1_c0)
                FP8_CHAIN(3, FP8_ODD(w1), unbias1_c0)
                FP8_CHAIN(4, FP8_EVEN(w2), unbias1_c0)
                FP8_CHAIN(5, FP8_ODD(w2), unbias1_c0)
                FP8_CHAIN(6, FP8_EVEN(w3), unbias1_c0)
                FP8_CHAIN(7, FP8_ODD(w3), unbias1_c0)
#undef FP8_EVEN
#undef FP8_ODD
            } else {
                // Large operands: A split into a signed high and an unsigned low byte, so
                // that each limb's sum fits int32.
                const __m256d unbias2_c0 = _mm256_mul_pd(unbias2, c0);
                __m256i h0 = bias32, h1 = bias32, h2 = bias32, h3 = bias32;
                __m256i w0 = bias32, w1 = bias32, w2 = bias32, w3 = bias32;
                for (int p = 0; p < pairs; ++p) {
                    const __m256i av = _mm256_set1_epi32(ap.pair[p]);
                    const __m256i ah = _mm256_srai_epi16(av, 8);
                    const __m256i al = _mm256_and_si256(av, low_byte);
                    const __m256i* bp = (const __m256i*)bb.v16[p];
                    __m256i b = _mm256_load_si256(bp);
                    h0 = FP8_DP(h0, ah, b);
                    w0 = FP8_DP(w0, al, b);
                    b = _mm256_load_si256(bp + 1);
                    h1 = FP8_DP(h1, ah, b);
                    w1 = FP8_DP(w1, al, b);
                    b = _mm256_load_si256(bp + 2);
                    h2 = FP8_DP(h2, ah, b);
                    w2 = FP8_DP(w2, al, b);
                    b = _mm256_load_si256(bp + 3);
                    h3 = FP8_DP(h3, ah, b);
                    w3 = FP8_DP(w3, al, b);
                }
#define FP8_EVEN(h, w)                                                                                                \
    _mm256_or_si256(_mm256_add_epi64(_mm256_slli_epi64(_mm256_and_si256(h, low32), 8), _mm256_and_si256(w, low32)), exp52)
#define FP8_ODD(h, w)                                                                                                 \
    _mm256_or_si256(_mm256_add_epi64(_mm256_slli_epi64(_mm256_srli_epi64(h, 32), 8), _mm256_srli_epi64(w, 32)), exp52)
                FP8_CHAIN(0, FP8_EVEN(h0, w0), unbias2_c0)
                FP8_CHAIN(1, FP8_ODD(h0, w0), unbias2_c0)
                FP8_CHAIN(2, FP8_EVEN(h1, w1), unbias2_c0)
                FP8_CHAIN(3, FP8_ODD(h1, w1), unbias2_c0)
                FP8_CHAIN(4, FP8_EVEN(h2, w2), unbias2_c0)
                FP8_CHAIN(5, FP8_ODD(h2, w2), unbias2_c0)
                FP8_CHAIN(6, FP8_EVEN(h3, w3), unbias2_c0)
                FP8_CHAIN(7, FP8_ODD(h3, w3), unbias2_c0)
#undef FP8_EVEN
#undef FP8_ODD
            }
#undef FP8_CHAIN
        }

        // ---- The work lists of the exact path: row << 5 | slot for every set bit, built
        // a mask byte at a time from a table so that no branch depends on the bits.
        //   pair_items  the byte test passed: only products of two low operands lose bits
        //   rest_items  anything may lose bits, or the 16-bit sum is unusable
        uint16_t* const rest_items = args.items;
        uint16_t* const pair_items = args.items + 32 * size_t(rows) + 8;
        size_t n_rest = 0, n_pair = 0;
        for (int r = 0; r < rows; ++r) {
            const uint32_t slow = args.slow[r];
            n_wide += unsigned(_mm_popcnt_u32(args.wide[r]));
            if (!slow) continue;
            const uint32_t pair = slow & args.pass[r] & ~args.wide[r];
            const uint32_t rest = slow & ~pair;
            for (int byte = 0; byte < 4; ++byte) {
                const __m128i tag = _mm_set1_epi16(short(r << 5 | 8 * byte));
                const unsigned pair_bits = (pair >> (8 * byte)) & 0xFF, rest_bits = (rest >> (8 * byte)) & 0xFF;
                _mm_storeu_si128((__m128i*)(pair_items + n_pair),
                                 _mm_add_epi16(_mm_load_si128((const __m128i*)kBitIndex.at[pair_bits]), tag));
                n_pair += unsigned(_mm_popcnt_u32(pair_bits));
                _mm_storeu_si128((__m128i*)(rest_items + n_rest),
                                 _mm_add_epi16(_mm_load_si128((const __m128i*)kBitIndex.at[rest_bits]), tag));
                n_rest += unsigned(_mm_popcnt_u32(rest_bits));
            }
        }
        // The loops below look 8 items ahead; give them something harmless to find.
        _mm_storeu_si128((__m128i*)(pair_items + n_pair), _mm_setzero_si128());
        _mm_storeu_si128((__m128i*)(rest_items + n_rest), _mm_setzero_si128());
        n_fixups += n_pair + n_rest;

        // ---- The exact paths. Each item reads two cache lines of the B cells (a wide
        // one, its codes); ask for them 8 items ahead, and for the first 8 up front.
#define FP8_PREFETCH_ITEM(item)                                                                                       \
    {                                                                                                                 \
        const unsigned ahead = kSlots.cell[(item) & 31];                                                              \
        _mm_prefetch((const char*)cells.v16[ahead], _MM_HINT_T0);                                                     \
        _mm_prefetch((const char*)cells.xp[ahead], _MM_HINT_T0);                                                      \
    }
        for (int i = 0; i < 8; ++i) {
            FP8_PREFETCH_ITEM(pair_items[i])
            FP8_PREFETCH_ITEM(rest_items[i])
        }
        for (size_t i = 0; i < n_pair; ++i) {
            FP8_PREFETCH_ITEM(pair_items[i + 8])
            const unsigned item = pair_items[i];
            const size_t r = item >> 5;
            const unsigned slot = item & 31, cell = kSlots.cell[slot];
            const APanel& ap = a_group[r];
            const unsigned xs_cell = exact_xs(_mm256_load_si256((const __m256i*)ap.xp), cells.xp[cell]);
            const int64_t fixed =
                fix_cell_pairs(cur_plane[r].c[cell], args.sums[r].s[cell], xs_cell, int(ap.shift) + bb.shift[cell],
                               ap.low_mask & bb.low_mask[slot], ap.pair, cells.v16[cell]);
            nxt_plane[r].c[cell] = double(fixed);
            nxt_plane[r].grid[slot] = grid_byte(fixed);
        }
        __m256i a_wide[8]; // one A row group at full precision
        size_t a_wide_row = ~size_t(0);
        for (size_t i = 0; i < n_rest; ++i) {
            const unsigned next = rest_items[i + 8];
            FP8_PREFETCH_ITEM(next)
            if ((args.wide[next >> 5] >> (next & 31)) & 1) {
                const char* codes = (const char*)args.b_codes + kSlots.cell[next & 31] * args.kpad + size_t(g) * 32;
                _mm_prefetch(codes, _MM_HINT_T0);
                _mm_prefetch(codes + 31, _MM_HINT_T0);
            }
            const unsigned item = rest_items[i];
            const size_t r = item >> 5;
            const unsigned slot = item & 31, cell = kSlots.cell[slot];
            const APanel& ap = a_group[r];
            const double c = cur_plane[r].c[cell];
            const unsigned xs_cell = exact_xs(_mm256_load_si256((const __m256i*)ap.xp), cells.xp[cell]);
            int64_t fixed;
            if (((args.wide[r] >> slot) & 1) ||
                !fix_cell(c, args.sums[r].s[cell], xs_cell, int(ap.shift) + bb.shift[cell],
                          _mm256_load_si256((const __m256i*)ap.pair), _mm256_load_si256((const __m256i*)(ap.pair + 8)),
                          cells.v16[cell], fixed)) {
                if (a_wide_row != r) {
                    const uint8_t* a_codes = args.a_codes + r * args.kpad + size_t(g) * 32;
                    for (int q = 0; q < 8; ++q) a_wide[q] = decode4(a_codes + 4 * q);
                    a_wide_row = r;
                }
                fixed = fix_cell_wide(c, xs_cell, a_wide, args.b_codes + cell * args.kpad + size_t(g) * 32);
            }
            nxt_plane[r].c[cell] = double(fixed);
            nxt_plane[r].grid[slot] = grid_byte(fixed);
        }
#undef FP8_PREFETCH_ITEM
    }
    args.n_fixups = n_fixups;
    args.n_wide = n_wide;
}
