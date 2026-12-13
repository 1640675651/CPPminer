/* Rank table layout and packed arithmetic, shared with the host check. */
#ifndef CP_ONCHIP_LAYOUT_H
#define CP_ONCHIP_LAYOUT_H

#include <stdint.h>

#if defined(__CUDACC__)
#define CP_ONCHIP_INLINE __host__ __device__ __forceinline__
#else
#define CP_ONCHIP_INLINE inline
#endif

/* Classic transposed b16 ldmatrix loads adjacent bytes as one element.
 * Arrange each set of 16 rows as 0,8,1,9,...,7,15. */
static CP_ONCHIP_INLINE int cp_onchip_source_row(int byte_column)
{
    return (byte_column & ~15) + ((byte_column & 15) >> 1) + 8 * (byte_column & 1);
}

/* Within a 64x64 warp tile these bijections assign the V3 interleaved
 * 8x8 proof tile to one lane, in two disjoint groups of four n8 fragments. */
static CP_ONCHIP_INLINE int cp_onchip_native_row(int x)
{
    return 32 * ((x & 7) >> 2) + 4 * (x & 3) + ((x >> 3) & 3) + 16 * (x >> 5);
}

static CP_ONCHIP_INLINE int cp_onchip_native_col(int x)
{
    return 4 * (2 * ((x >> 1) & 3) + (x >> 5)) + 2 * ((x >> 3) & 1) +
           (x & 1) + 32 * ((x >> 4) & 1);
}

static CP_ONCHIP_INLINE int cp_onchip_virtual_thread(int wm, int wn, int lane, int tile)
{
    const int group = lane >> 2;
    const int warp = ((2 * wm + (group >> 2)) & 3) + 4 * wn;
    return 32 * warp + 8 * (lane & 3) + 2 * (group & 3) + tile;
}

/* A native 64x80 warp owns 32 disjoint contiguous 8x20 tiles. Map a physical
 * MMA row/column in the shared table to its logical row/column in the proof. */
static CP_ONCHIP_INLINE int cp_onchip_8x20_source_row(int x)
{
    return (x & ~63) + 8 * (x & 7) + ((x & 63) >> 3);
}

static CP_ONCHIP_INLINE int cp_onchip_8x20_source_col(int x)
{
    const int offset = x % 80;
    return x - offset + 20 * ((offset & 7) >> 1) + 2 * (offset >> 3) + (offset & 1);
}

/* Each factor byte is in [0,63], so 64 + positive - negative lies in
 * [1,127]. A single 32-bit operation produces four independent signed INT8
 * MMA inputs without carry or borrow crossing a byte boundary. */
static CP_ONCHIP_INLINE uint32_t cp_onchip_noisy64x4(uint32_t positive, uint32_t negative)
{
    return positive + 0x40404040u - negative;
}

#undef CP_ONCHIP_INLINE
#endif
