#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include "cp_turing_scan.h"
#include "cp_onchip_scan.cuh"
#include "cp_onchip_8x20.cuh"

// This file has its own SASS-only sm_120a image. Check the actual function on
// the requested device before preparing tables in the native kernel's layout.
template <class Kernel>
static int native_supported(int dev, Kernel kernel, int smem)
{
    int major, minor, shared_limit;
    if(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
       cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
       major != 12 || minor != 0 ||
       cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
       shared_limit < smem)
        return 0;

    int previous;
    if(cudaGetDevice(&previous) != cudaSuccess ||
       (dev != previous && cudaSetDevice(dev) != cudaSuccess)) return 0;
    cudaFuncAttributes attr{};
    cudaError_t e = cudaFuncGetAttributes(&attr, kernel);
    bool supported = e == cudaSuccess && attr.binaryVersion == 120;
    if(supported){
        e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        supported = e == cudaSuccess;
    }
    if(e != cudaSuccess) cudaGetLastError(); // allow the portable path to run
    if(dev != previous && cudaSetDevice(previous) != cudaSuccess) return 0;
    return supported;
}

int cp_onchip_native_supported(int dev)
{
    return native_supported(dev, cp_scan::onchip_scan_kernel<true>, cp_scan::kTableSmem);
}

extern "C" int cp_onchip_8x20_supported(int dev)
{
    return native_supported(dev, cp_scan_8x20::scan_kernel, cp_scan_8x20::kSmem);
}

cudaError_t cp_onchip_native_launch(const cp_scan::ScanParams& p, const uint2* offsets)
{
    cp_scan::onchip_scan_kernel<true><<<dim3(p.col_blocks, p.row_blocks), cp_scan::kThreads,
                                        cp_scan::kTableSmem>>>(p, offsets);
    return cudaGetLastError();
}

extern "C" int cp_onchip_8x20_batch(int dev, const int8_t* table_a, const int8_t* table_b,
                                    const uint32_t* offsets, int m, int n, int row_block0, int col_block0,
                                    int row_blocks, int col_blocks, const CpCutlassJackpotLaunch* jackpot,
                                    uint32_t* d_dump_words, int* d_counter)
{
    using namespace cp_scan_8x20;
    if (!table_a || !table_b || !offsets || !d_counter || m < kHashH || n < kHashW) return -1;
    const int row_tickets = m / kHashH, col_tickets = n / kHashW;
    const int total_rows = (row_tickets + kBlockH - 1) / kBlockH;
    const int total_cols = (col_tickets + kBlockW - 1) / kBlockW;
    if (row_block0 < 0 || col_block0 < 0 || row_blocks < 1 || col_blocks < 1 ||
        row_blocks > total_rows - row_block0 || col_blocks > total_cols - col_block0 ||
        (int64_t)row_blocks * col_blocks > INT_MAX) return -1;

    Params p{};
    p.TA = table_a;
    p.TB = table_b;
    p.off = reinterpret_cast<const uint2*>(offsets);
    p.counter = reinterpret_cast<unsigned*>(d_counter);
    p.rb0 = row_block0;
    p.cb0 = col_block0;
    p.cbs = col_blocks;
    p.tiles = row_blocks * col_blocks;
    p.m = m;
    p.n = n;
    const int remaining = col_tickets - col_block0 * kBlockW;
    p.dump_cols = remaining < col_blocks * kBlockW ? remaining : col_blocks * kBlockW;
    p.dump = d_dump_words;
    if (jackpot) {
        if (!jackpot->d_a_key8 || !jackpot->d_found || !jackpot->d_out_t_rows || !jackpot->d_out_t_cols) return -1;
        p.key = jackpot->d_a_key8;
        for (int i = 0; i < 8; ++i) p.bound[i] = jackpot->bound[i];
        p.found = jackpot->d_found;
        p.out_rows = jackpot->d_out_t_rows;
        p.out_cols = jackpot->d_out_t_cols;
    }
    int sms = 0;
    cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (e == cudaSuccess) e = cudaMemsetAsync(d_counter, 0, sizeof(*d_counter));
    if (e == cudaSuccess) {
        const int resident = p.tiles < sms ? p.tiles : sms;
        scan_kernel<<<resident, kThreads, kSmem>>>(p);
        e = cudaGetLastError();
    }
    if (e != cudaSuccess) std::fprintf(stderr, "[onchip-8x20] GPU%d launch failed: %s\n", dev, cudaGetErrorString(e));
    return e == cudaSuccess ? 0 : -1;
}
