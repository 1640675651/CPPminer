#pragma once
#include "cp_fp8_cuda.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

using Digest = std::array<uint8_t, 32>;

static Digest digest(const char* hex)
{
    Digest result{};
    for(size_t i = 0; i < result.size(); ++i){
        unsigned byte;
        if(std::sscanf(hex + 2 * i, "%2x", &byte) != 1) std::abort();
        result[i] = uint8_t(byte);
    }
    return result;
}

static bool check_poshalf(int device, const CpFp8CudaOps& ops)
{
    // Upstream V4 accepted these tickets at (16,48) for 35x73 operands.
    // K=1056 exercises the narrow prep; K=1152 splits a wide panel at 64.
    struct Case { uint32_t k; const char* a; const char* b; const char* key; const char* hash; };
    const Case cases[] = {
        {1056, "8d20db2f8be6b6bc0d9903b84254f63b0ae8ba6274c0e8a708a10f4333c9116b",
               "7376625eb44ab3c366845889f44bef85e019b684b962dcfbe8864e97af45d34d",
               "cfce4caa3a5cf58f98d4b1a0409bb13b877de6b0dbbc78b16e189931a915c03d",
               "44b5a040328af7166b15297243c8be32c610b4d332c070c7849b71db033bf405"},
        {1152, "753366ec887dee2a31dc972df9b6ff907cee881f8ea22fcfa2f86a1871c1ac05",
               "45786332bc2ec5195aeba6fa8db4769af05b09c861a984c0af3fb569f4f1c276",
               "2ccbdb433187247327dea9c37f0a9ba81a49af239156f7ca61b8c93bfb444bb8",
               "46425ebc7e6a7b1c3296bdcad0c5f764803911b2421e29be8282437396d1a510"}
    };
    char error[256]{};
    CpFp8CudaPrepared* raw = nullptr;
    if(ops.create(device, &raw, error, sizeof(error))) return false;
    std::unique_ptr<CpFp8CudaPrepared, decltype(&cp_fp8_cuda_destroy)> state(raw, ops.destroy);
    for(const auto& c : cases){
        CpFp8HalfPrepInput p{};
        p.base.beta = 0.004547119140625f;
        p.base.scaled_rms = 105.46875f;
        p.base.strip_threshold = 80;
        p.base.strip_exp = 4;
        std::memcpy(p.base.a_line_key, digest(c.a).data(), 32);
        std::memcpy(p.base.b_line_key, digest(c.b).data(), 32);
        std::memcpy(p.base.jackpot_key, digest(c.key).data(), 32);
        std::memset(p.base.bound_le, 255, 32);
        if(ops.prepare(raw, &p.base, 35, 73, c.k, error, sizeof(error))) return false;
        // Change only the mode, then only alpha. B's line key stays fixed.
        for(float alpha : {150.0f, 75.0f, 150.0f}){
            p.signal_scale = alpha;
            if(ops.prepare_poshalf(raw, &p, 35, 73, c.k, error, sizeof(error))) return false;
            CpFp8CudaHit hit{};
            uint32_t found = 0;
            if(ops.scan(raw, 16, 16, p.base.jackpot_key, p.base.bound_le,
                                         7, 1, &hit, 1, &found, error, sizeof(error)) ||
               found != 1 || hit.row != 16 || hit.col != 48) return false;
            const bool matches = std::memcmp(hit.hash, digest(c.hash).data(), 32) == 0;
            if(matches != (alpha == 150.0f)) return false;
        }
    }
    return true;
}
