#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cp_onchip_layout.h"
#include "cp_config.h"
#include "../src/cuda/cutlass/mma_lane_tile.h"

#include <cassert>

static void check_contiguous_8x20()
{
    constexpr int m = CP_ONCHIP_8X20_CTA_M, n = CP_ONCHIP_8X20_CTA_N;
    constexpr int h = CP_ONCHIP_8X20_HASH_H, w = CP_ONCHIP_8X20_HASH_W;
    bool seen[m][n] = {};
    for (int warp = 0; warp < 8; ++warp)
        for (int lane = 0; lane < 32; ++lane) {
            const int row0 = (warp % 4) * 64 + h * (lane / 4);
            const int col0 = (warp / 4) * 80 + w * (lane % 4);
            for (int mi = 0; mi < 4; ++mi)
                for (int ni = 0; ni < 10; ++ni)
                    for (int e = 0; e < 4; ++e) {
                        const int row = cp_onchip_8x20_source_row(
                            (warp % 4) * 64 + 16 * mi + 8 * (e / 2) + lane / 4);
                        const int col = cp_onchip_8x20_source_col(
                            (warp / 4) * 80 + 8 * ni + 2 * (lane % 4) + (e & 1));
                        assert(row >= row0 && row < row0 + h && col >= col0 && col < col0 + w);
                        assert(!seen[row][col]);
                        seen[row][col] = true;
                    }
        }
}

/* Exercise every factor pair next to the extreme noisy signal bytes 1 and 127. */
int main()
{
    check_contiguous_8x20();
    for (int row = 0; row < 256; ++row) {
        const int half = (row / 8) & 1;
        const int physical = (row & ~15) + 2 * (row % 8) + half;
        assert(cp_onchip_source_row(physical) == row);
    }
    /* Enumerate all 32,768 cells of a native CTA. Every lane's two physical
     * accumulator groups must exactly cover the two *original* V3 proof tiles. */
    bool seen_tiles[2][256] = {};
    for (int wm = 0; wm < 4; ++wm)
        for (int wn = 0; wn < 2; ++wn)
            for (int lane = 0; lane < 32; ++lane)
                for (int tile = 0; tile < 2; ++tile) {
                    const int vt = cp_onchip_virtual_thread(wm, wn, lane, tile);
                    assert(!seen_tiles[wm / 2][vt]);
                    seen_tiles[wm / 2][vt] = true;
                    int r0, c0;
                    MmaLaneTile128x128::thread_cell_global((wm / 2) * 128, 0, vt, r0, c0);
                    bool cells[8][8] = {};
                    for (int i = 0; i < 4; ++i)
                        for (int j = 4 * tile; j < 4 * tile + 4; ++j)
                            for (int e = 0; e < 4; ++e) {
                                int r = wm * 64 + cp_onchip_native_row(16 * i + 8 * (e / 2) + lane / 4) - r0;
                                int c = wn * 64 + cp_onchip_native_col(8 * j + 2 * (lane % 4) + e % 2) - c0;
                                assert((r >= 0 && r < 4) || (r >= 16 && r < 20));
                                assert((c >= 0 && c < 4) || (c >= 32 && c < 36));
                                r = r >= 16 ? r - 12 : r;
                                c = c >= 32 ? c - 28 : c;
                                assert(!cells[r][c]);
                                cells[r][c] = true;
                            }
                }
    for (int p = 0; p < 64; ++p) {
        for (int q = 0; q < 64; ++q) {
            for (unsigned byte = 0; byte < 4; ++byte) {
                const unsigned shift = 8 * byte;
                const uint32_t mask = ~(0xffu << shift);
                const uint32_t pos = (0x003f003fu & mask) | (uint32_t(p) << shift);
                const uint32_t neg = (0x3f003f00u & mask) | (uint32_t(q) << shift);
                const uint32_t expected = (0x017f017fu & mask) |
                                          (uint32_t(uint8_t(64 + p - q)) << shift);
                assert(cp_onchip_noisy64x4(pos, neg) == expected);
            }
        }
    }
}
