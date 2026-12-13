#ifndef CP_CUDA_ARCH_H
#define CP_CUDA_ARCH_H

/* Which GPUs a CUDA build runs on, from the architectures it was compiled for (the lists a CUDA
 * backend library records, cp_cuda_backend.h). Architectures and compute capabilities are written
 * 10 * major + minor: 61, 86, 120. Header only, so tests/cp_cuda_arch_test.cpp can check it. */

/* list: "NN[a|f],..." Machine code runs on its own major from its minor up, PTX on any GPU from its
 * arch up. An arch-specific target ("90a") runs only on that arch, a family one ("100f") on its
 * major from its minor up. */
inline bool cp_cuda_arch_list_has(const char* list, int cc, bool machine_code, int minimum_image = 0)
{
    for(const char* p = list; *p;){
        int arch = 0;
        bool digits = false;
        for(; *p >= '0' && *p <= '9'; p++, digits = true) arch = arch * 10 + (*p - '0');
        const char suffix = (*p >= 'a' && *p <= 'z') ? *p : 0;
        while(*p && *p != ',') p++;
        if(*p == ',') p++;
        if(!digits || arch < minimum_image) continue;
        const bool same_major = arch / 10 == cc / 10;
        bool ok;
        if(suffix == 'a')
            ok = arch == cc;
        else if(suffix == 'f' || machine_code)
            ok = same_major && arch % 10 <= cc % 10;
        else
            ok = arch <= cc;
        if(ok) return true;
    }
    return false;
}

/* Unknown driver version: let the CUDA runtime try its own initialization. */
inline bool cp_cuda_driver_supports_runtime(int driver_version, int runtime_major)
{
    return driver_version == 0 || driver_version >= runtime_major * 1000;
}

/* Whether a build with machine code for sass_archs and PTX for ptx_archs, made with CUDA
 * cudart_version (12090 = 12.9), runs on a GPU of compute capability cc under a driver of
 * driver_version. The driver compiles PTX only from a toolkit no newer than itself. Two empty
 * lists mean the build did not record them. CUDA 13 still cannot run pre-Turing code. */
inline bool cp_cuda_build_runs_on(const char* sass_archs, const char* ptx_archs, int cudart_version,
                                  int driver_version, int cc, int minimum_image = 0)
{
    if(cudart_version >= 13000 && cc < 75) return false;
    if(!sass_archs[0] && !ptx_archs[0]) return true;
    if(cp_cuda_arch_list_has(sass_archs, cc, true, minimum_image)) return true;
    return driver_version >= cudart_version && cp_cuda_arch_list_has(ptx_archs, cc, false, minimum_image);
}

/* Mining uses the selected ordinals. With no selection (device listing), check every visible
 * device. The caller validates the ordinals before asking about their kernel coverage. */
template <class Covers>
inline int cp_cuda_first_uncovered_gpu(int visible_count, const int* devices, int ndev, Covers covers)
{
    const int count = ndev ? ndev : visible_count;
    for(int i = 0; i < count; i++){
        const int dev = ndev ? devices[i] : i;
        if(!covers(dev)) return dev;
    }
    return -1;
}

#endif /* CP_CUDA_ARCH_H */
