/* Before any include: a header that pulls in <cassert> first would keep assert off in Release. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cp_cuda_arch.h"

#include <cassert>
#include <initializer_list>

/* What the release build.ps1 -CudaArch "61-real;70-real;75-real;80-real;86-real;89-real;
 * 120-real;120-virtual" records in each library. */
static const char* const kSass12 = "61,70,75,80,86,89,120";
static const char* const kSass13 = "75,80,86,89,120";
static const char* const kPtx = "120";
static const int kCuda129 = 12090, kCuda133 = 13030;
static const int kDriver131 = 13010, kDriver140 = 14000;

static bool runs12(int cc, int driver = kDriver131)
{
    return cp_cuda_build_runs_on(kSass12, kPtx, kCuda129, driver, cc);
}

static bool runs13(int cc, int driver = kDriver131)
{
    return cp_cuda_build_runs_on(kSass13, kPtx, kCuda133, driver, cc);
}

int main()
{
    assert(cp_cuda_driver_supports_runtime(12080, 12));
    assert(!cp_cuda_driver_supports_runtime(12080, 13));
    assert(cp_cuda_driver_supports_runtime(kDriver131, 12));
    assert(cp_cuda_driver_supports_runtime(kDriver131, 13));
    assert(cp_cuda_driver_supports_runtime(0, 12));
    /* A 12.6 build can reach RTX 50 by JIT from Ada when the driver accepts its PTX. */
    assert(cp_cuda_build_runs_on("61,75,86,89", "89", 12060, kDriver131, 120));
    assert(!cp_cuda_build_runs_on("61,75,86,89", "89", 12060, 12050, 120));
    /* Pascal and Volta: only the CUDA 12 library; the loader falls back to it. */
    assert(runs12(61) && !runs13(61));
    assert(runs12(70) && !runs13(70));
    /* sm_60 (P100) has no code in either: 61 machine code needs a 6.1+ GPU, 120 PTX a 12.0+ one. */
    assert(!runs12(60) && !runs13(60));
    /* Turing through Blackwell GeForce: both. */
    for(int cc : {75, 80, 86, 89, 120})
        assert(runs12(cc) && runs13(cc));
    /* Machine code runs on later minors of its major: 86 on Orin (8.7), 120 on 12.1. */
    assert(runs13(87) && runs13(121));
    /* No 9.x or 10.x code: PTX 120 is too new for them. */
    assert(!runs13(90) && !runs13(100));
    /* A newer major runs on the PTX, once the driver is at least the toolkit's version. */
    assert(runs13(130, kDriver140));
    assert(!runs13(130, kDriver131)); /* 13.1 driver, PTX from 13.3 */
    assert(runs12(130, kDriver131));  /* 12.9 PTX */

    /* Arch-specific and family targets. */
    assert(cp_cuda_arch_list_has("90a", 90, true) && !cp_cuda_arch_list_has("90a", 91, true));
    assert(cp_cuda_arch_list_has("100f", 103, true) && !cp_cuda_arch_list_has("100f", 110, true));
    assert(cp_cuda_arch_list_has("90a", 90, false) && !cp_cuda_arch_list_has("90a", 100, false));
    /* PTX runs on any later major, machine code does not. */
    assert(cp_cuda_arch_list_has("75", 120, false) && !cp_cuda_arch_list_has("75", 120, true));
    assert(!cp_cuda_arch_list_has("", 120, true) && !cp_cuda_arch_list_has(",", 120, true));

    /* CUDA 13 never has a Pascal or Volta image, even when the arch list was not recorded. */
    assert(!cp_cuda_build_runs_on("", "", kCuda133, 0, 61));
    assert(!cp_cuda_build_runs_on("", "", kCuda133, 0, 70));
    assert(cp_cuda_build_runs_on("", "", kCuda133, 0, 75));

    /* Mixed rig with Blackwell at ordinal 0, Pascal at 1 and Ada at 2.
     * Test the same coverage loop as the loader; the first failing ordinal identifies the GPU. */
    // The integer FP8 kernel is omitted from images below SM75 even when the
    // library includes such PTX for other algorithms.
    assert(!cp_cuda_build_runs_on("80", "70", kCuda129, kDriver131, 75, 75));
    assert(cp_cuda_build_runs_on("80", "75", kCuda129, kDriver131, 86, 75));
    const int rig[] = {120, 61, 89};
    const int all[] = {2, 0, 1};
    const int blackwell[] = {0};
    auto cuda12 = [&](int dev){ return runs12(rig[dev]); };
    auto cuda13 = [&](int dev){ return runs13(rig[dev]); };
    assert(cp_cuda_first_uncovered_gpu(3, blackwell, 1, cuda13) == -1); /* default mining */
    assert(cp_cuda_first_uncovered_gpu(3, all, 2, cuda13) == -1); /* --devices 2,0 */
    assert(cp_cuda_first_uncovered_gpu(3, all, 3, cuda13) == 1);
    assert(cp_cuda_first_uncovered_gpu(3, all, 3, cuda12) == -1);
    assert(cp_cuda_first_uncovered_gpu(3, nullptr, 0, cuda13) == 1); /* --list-devices */
    assert(cp_cuda_first_uncovered_gpu(3, nullptr, 0, cuda12) == -1);
    return 0;
}
