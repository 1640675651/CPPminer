#include "cp_fp8_cuda.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "cp_fp8_digest_fixture.h"

// Generated with the proposed V4 B200 replay (683a6d98), lane_assignment,
// xor_fold_extract and blake3::keyed_hash. Rows are compact E4M3 bytes.
static std::vector<uint8_t> codes(uint32_t seed, size_t count)
{
    std::vector<uint8_t> result(count);
    for(uint8_t& code : result){
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        code = uint8_t(seed >> 24);
        if((code & 0x7f) == 0x7f) code ^= 1; // Exclude the two NaNs.
    }
    return result;
}

static bool check(int device, uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                  const std::vector<const char*>& gold)
{
    const auto a = codes(0x44556677, size_t(m) * k);
    const auto bt = codes(0x76543210, size_t(n) * k);
    Digest key{}, target{};
    for(size_t i = 0; i < key.size(); ++i) key[i] = uint8_t(3 * i + 1);
    target.fill(0xff);
    std::vector<CpFp8CudaHit> hits(gold.size());
    uint32_t found = 0;
    auto scan = [&](size_t first, size_t count, uint32_t capacity){
        char error[256];
        int rc = cp_fp8_cuda_scan(device, a.data(), bt.data(), m, n, k, h, w, key.data(),
                                  target.data(), first, count, capacity ? hits.data() : nullptr,
                                  capacity, &found, error, sizeof(error));
        if(rc) std::fprintf(stderr, "scan on CUDA device %d: %s\n", device, error);
        return rc == CP_FP8_CUDA_OK;
    };
    if(!scan(0, gold.size(), uint32_t(gold.size())) || found != gold.size()) return false;
    std::vector<bool> seen(found);
    for(const auto& hit : hits){
        if(hit.row % h || hit.col % w || hit.row >= (m / h) * h || hit.col >= (n / w) * w)
            return false;
        size_t tile = size_t(hit.row / h) * (n / w) + hit.col / w;
        if(tile >= gold.size() || seen[tile]) return false;
        seen[tile] = true;
        const Digest expected = digest(gold[tile]);
        if(!std::equal(expected.begin(), expected.end(), hit.hash)){
            std::fprintf(stderr, "hash mismatch at row %u, col %u\n", hit.row, hit.col);
            return false;
        }
    }
    if(!scan(1, gold.size() - 1, 1) || found != gold.size() - 1) return false;
    if(!scan(0, gold.size(), 0) || found != gold.size()) return false;
    if(!scan(gold.size(), 0, 0) || found != 0) return false;
    // Equality and a one-unit change at the *least* significant end distinguish
    // the full little-endian 256-bit comparison from a high-word threshold.
    target = digest(gold.back());
    if(!scan(gold.size() - 1, 1, 1) || found != 1) return false;
    for(auto& b : target) if(b-- != 0) break;
    return scan(gold.size() - 1, 1, 1) && found == 0;
}

// Pinned upstream cpu_b::noise_lines/prepare_rows and b200_tile_message,
// with zero signal, unit BF16 block scales and a zero jackpot key. These use
// complete and partial MMA panels (19 A rows, 263 B rows).
static bool check_preparation(int device)
{
    constexpr uint32_t m = 19, n = 263, k = 1024, h = 16, w = 128;
    char error[256]{};
    CpFp8CudaPrepared* raw = nullptr;
    if(cp_fp8_cuda_create(device, &raw, error, sizeof(error)) != CP_FP8_CUDA_OK) return false;
    std::unique_ptr<CpFp8CudaPrepared, decltype(&cp_fp8_cuda_destroy)> state(raw, cp_fp8_cuda_destroy);
    CpFp8PrepInput p{};
    p.beta = 0.005035400390625f; // BF16 0x3ba5
    p.scaled_rms = 117.0f;
    p.strip_threshold = 0x51;
    p.strip_exp = 4;
    std::memset(p.bound_le, 0xff, sizeof(p.bound_le));
    struct Case { uint8_t a_key, b_key; const char* gold[2]; const char* gold16[3]; };
    const Case cases[] = {
        {0x22, 0x11, {"4c54c9ae25303f2905a49581ba0d16aa6c96828e90a83ec5780ca9a6249d519f",
                      "3355b6db4f7492e7a6e40a40c6b7ba47ecf06919c2c394c3d687226fa90df1ba"},
                     {"6f30643ff9541e56246cbefb41492e80c0b52a3341e2f20992188e5df8ef67f9",
                      "7c8b34ab4bfefc42b382d6f71c7ef75eda12944d1094bff2582191ff540d6cc4",
                      "689a002b39810e35c759bb1dd2686ca60438ac1796238fad04e9ac5fc26c3069"}},
        {0x23, 0x11, {"2ab4b5c18e9133ce52e761e67d293c93c6a7143a11490e231e9c7863da1c199d",
                      "35eaa679cd17015dcbc66798524315c9755cbf6be8986b8bfa7e5edab627262b"},
                     {"1152a596e65de052fb5dc9d9b913cc403f20892791c8a5217bc10465c796313a",
                      "555a952cd16ad746dda070afe2908c5aeca34f40514fa66f91cc063cedd6dbde",
                      "a3ae03a1e12dc578966bb95aa71ee6dd4475c9a3ada39402898d3848209c1f67"}},
        {0x23, 0x12, {"d35b67452b48662c3b7bdad0f6ca16001008e9395c70568e2c5fc2ba1ae2fde6",
                      "b62b811aa2aa257a34fbcb7460d70901ae3c652eb8b7bd52e713d6f169e5e1cf"},
                     {"3b2933b921cbf1f86eb539612a876b73ea8b2258d4554d68fcaf2e3c16f1d508",
                      "064eef8077337f0679f8458a3c01f4b68b980765c6e33e2b951b3542591cd58e",
                      "670c27b571f97bde262010f795cfd0eebc142e51d5946354d3384eeaa275565e"}},
    };
    uint32_t found = 0;
    for(const Case& c : cases){
        std::memset(p.a_line_key, c.a_key, sizeof(p.a_line_key));
        std::memset(p.b_line_key, c.b_key, sizeof(p.b_line_key));
        if(cp_fp8_cuda_prepare(raw, &p, m, n, k, error, sizeof(error))) return false;
        for(uint32_t tile = 0; tile < 2; ++tile){
            CpFp8CudaHit hit{};
            if(cp_fp8_cuda_scan_prepared(raw, h, w, p.jackpot_key, p.bound_le, tile, 1,
                                         &hit, 1, &found, error, sizeof(error)) || found != 1 ||
               hit.row != 0 || hit.col != tile * w ||
               std::memcmp(hit.hash, digest(c.gold[tile]).data(), 32)) return false;
        }
        // Same prepared operands, alternate lottery shape. Include the last
        // complete tile before seven unscanned columns and a padded B group.
        const uint32_t tile_indices[] = {0, 8, 15};
        for(size_t i = 0; i < 3; ++i){
            const uint32_t tile = tile_indices[i];
            CpFp8CudaHit hit{};
            if(cp_fp8_cuda_scan_prepared(raw, 16, 16, p.jackpot_key, p.bound_le, tile, 1,
                                         &hit, 1, &found, error, sizeof(error)) || found != 1 ||
               hit.row != 0 || hit.col != tile * 16 ||
               std::memcmp(hit.hash, digest(c.gold16[i]).data(), 32)) return false;
        }
    }
    // A failed preparation cannot leave stale A available for a new token.
    if(cp_fp8_cuda_prepare(raw, &p, m, n, k - 1, error, sizeof(error)) == CP_FP8_CUDA_OK) return false;
    return cp_fp8_cuda_scan_prepared(raw, h, w, p.jackpot_key, p.bound_le, 0, 2,
                                     nullptr, 0, &found, error, sizeof(error)) != CP_FP8_CUDA_OK && found == 0;
}

int main()
{
    const char* ordinal = std::getenv("CP_FP8_TEST_DEVICE");
    if(!ordinal){
        std::puts("Set CP_FP8_TEST_DEVICE to the ordinal of an SM120 GPU to run this test.");
        return 77;
    }
    char* end;
    const long device = std::strtol(ordinal, &end, 10);
    if(end == ordinal || *end || device < 0 || device > INT32_MAX) return 1;
    if(!check(int(device), 21, 73, 1024, 8, 34, {
            "449f7685aa77463e8603f416f5002cf7860f0c06d40dd95c7ff16f9467876e4c",
            "32602209ae5a37c30416ab17a36a14343e709781d704d36cc67083fd31bbda96",
            "e6a6bbb0871c2f0f76af1e64b4fe5851b249c398dc98ddf33140fe8b4fa8b11d",
            "add9ef3b620aa6c6475405b988504831574862c559dfc1654ac7caf92d63104a"})) return 1;
    if(!check(int(device), 5, 257, 1056, 4, 128, {
            "cf28f1cd9129ab944ec170777e53b326c9d096915a74ac02b35afebdf6c12972",
            "db4501f4c7ea958acfb6ee2c8ba88edfe903526eacc2d238eadbd4a2551560ce"})) return 1;
    if(!check(int(device), 32, 32, 1024, 16, 16, {
            "0356d60a0d4b1129d3476dfe204d5d24f5e72abb78b478d379b2382c8ca6ccc4",
            "58d031ed884604f4c7b53efb101719ed13e3420f582d3d664bdc5eab0e4c527f",
            "7cd9d7f73708d8b134a810c9e1725776175b0e2a6349af7e429045c251cecdef",
            "64deb74f8ed2f4bab5a7b9804e48ced66a913b479083b0e44b2d0260a5429c25"})) return 1;
    const CpFp8CudaOps native{cp_fp8_cuda_create, cp_fp8_cuda_prepare, cp_fp8_cuda_scan_prepared,
                              cp_fp8_cuda_destroy, cp_fp8_cuda_prepare_poshalf};
    if(!check_preparation(int(device)) || !check_poshalf(int(device), native)) return 1;
    std::puts("B200 V4 host and resident digest fixtures, preparation, target and range checks passed.");
    return 0;
}
