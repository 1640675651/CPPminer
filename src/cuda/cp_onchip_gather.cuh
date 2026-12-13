#pragma once

#include <cuda_runtime.h>
#include "cp_onchip_layout.h"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// Each lane supplies one positive and one negative factor-row address. The
// resulting four words feed one m16n8k32 A fragment or two adjacent B fragments.
template<bool Native>
__device__ __forceinline__ void cp_onchip_gather(uint32_t p, uint32_t q, uint32_t (&out)[4])
{
    uint32_t pos[4], neg[4];
    if constexpr(Native){
#if defined(CPPMINER_ONCHIP_NATIVE_IMAGE)
        // SM120a byte transpose puts natural-order rows straight into MMA order.
        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pos[0]), "=r"(pos[1]), "=r"(pos[2]), "=r"(pos[3]) : "r"(p));
        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                     : "=r"(neg[0]), "=r"(neg[1]), "=r"(neg[2]), "=r"(neg[3]) : "r"(q));
#pragma unroll
        for(int i = 0; i < 4; ++i) out[i] = cp_onchip_noisy64x4(pos[i], neg[i]);
#else
        static_assert(!Native, "native byte transpose requires the SM120a CUDA object");
#endif
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pos[0]), "=r"(pos[1]), "=r"(pos[2]), "=r"(pos[3]) : "r"(p));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(neg[0]), "=r"(neg[1]), "=r"(neg[2]), "=r"(neg[3]) : "r"(q));
#pragma unroll
        for(int i = 0; i < 4; ++i) pos[i] = cp_onchip_noisy64x4(pos[i], neg[i]);
        out[0] = __byte_perm(pos[0], pos[1], 0x6420);
        out[1] = __byte_perm(pos[0], pos[1], 0x7531);
        out[2] = __byte_perm(pos[2], pos[3], 0x6420);
        out[3] = __byte_perm(pos[2], pos[3], 0x7531);
    }
}
#endif
