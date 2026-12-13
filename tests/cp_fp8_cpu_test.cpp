// Pearl V4 CPU worker (src/pearl_fp8/cp_fp8_cpu.cpp) against pinned upstream digests:
// 1. zero-signal preparation + scan (the GPU tests' m=19, n=263 cases, 16x128 tiles),
// 2. poshalf preparation + scan (tests/cp_fp8_digest_fixture.h, 16x16 tiles),
// 3. a 16x16 scan of prepared operands vs the literal B200 replay (pearl_fp8_ref),
// 4. B reuse across nonces with the same B key.
// --bench M N K times prepare (first and repeat nonce) and scan separately.
#include "cp_fp8_cpu.h"
#include "pearl_fp8_ref.hpp"
#include "cp_fp8_digest_fixture.h"

extern "C" {
#include "blake3.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char *what)
{
    std::printf("%s: %s\n", what, ok ? "ok" : "FAILED");
    if(!ok) ++g_fail;
}

using State = std::unique_ptr<CpFp8CpuPrepared, decltype(&cp_fp8_cpu_destroy)>;

State make_state()
{
    char err[256]{};
    CpFp8CpuPrepared *raw = nullptr;
    if(cp_fp8_cpu_create(0, &raw, err, sizeof(err))) std::printf("  create: %s\n", err);
    return State(raw, cp_fp8_cpu_destroy);
}

bool zero_signal()
{
    State st = make_state();
    char err[512]{};
    CpFp8PrepInput p{};
    p.beta = 0.005035400390625f;  // BF16 0x3ba5
    p.scaled_rms = 117.0f;
    p.strip_threshold = 0x51;
    p.strip_exp = 4;
    std::memset(p.bound_le, 0xff, sizeof(p.bound_le));
    struct Case { uint8_t a_key, b_key; const char *gold[2]; };
    const Case cases[] = {
        {0x22, 0x11, {"4c54c9ae25303f2905a49581ba0d16aa6c96828e90a83ec5780ca9a6249d519f",
                      "3355b6db4f7492e7a6e40a40c6b7ba47ecf06919c2c394c3d687226fa90df1ba"}},
        {0x23, 0x11, {"2ab4b5c18e9133ce52e761e67d293c93c6a7143a11490e231e9c7863da1c199d",
                      "35eaa679cd17015dcbc66798524315c9755cbf6be8986b8bfa7e5edab627262b"}},
        {0x23, 0x12, {"d35b67452b48662c3b7bdad0f6ca16001008e9395c70568e2c5fc2ba1ae2fde6",
                      "b62b811aa2aa257a34fbcb7460d70901ae3c652eb8b7bd52e713d6f169e5e1cf"}},
    };
    bool ok = true;
    for(const Case &c : cases){
        std::memset(p.a_line_key, c.a_key, 32);
        std::memset(p.b_line_key, c.b_key, 32);
        if(cp_fp8_cpu_prepare(st.get(), &p, 19, 263, 1024, err, sizeof(err))){ std::printf("  prepare: %s\n", err); return false; }
        for(uint32_t tile = 0; tile < 2; ++tile){
            CpFp8CudaHit hit{};
            uint32_t found = 0;
            const bool good = !cp_fp8_cpu_scan_prepared(st.get(), 16, 128, p.jackpot_key, p.bound_le, tile, 1, &hit, 1,
                                                        &found, err, sizeof(err)) && found == 1 && hit.row == 0 &&
                              hit.col == tile * 128 && !std::memcmp(hit.hash, digest(c.gold[tile]).data(), 32);
            std::printf("zero-signal %02x/%02x tile %u: %s\n", c.a_key, c.b_key, tile, good ? "digest exact" : "MISMATCH");
            ok &= good;
        }
    }
    return ok;
}

CpFp8CudaOps cpu_as_cuda_ops()
{
    CpFp8CudaOps ops{};
    ops.create = [](int device, CpFp8CudaPrepared **out, char *error, size_t size) {
        CpFp8CpuPrepared *p = nullptr;
        const int rc = cp_fp8_cpu_create(device, &p, error, size);
        *out = reinterpret_cast<CpFp8CudaPrepared *>(p);
        return rc;
    };
    ops.prepare = [](CpFp8CudaPrepared *s, const CpFp8PrepInput *in, uint32_t m, uint32_t n, uint32_t k,
                     char *error, size_t size) {
        return cp_fp8_cpu_prepare(reinterpret_cast<CpFp8CpuPrepared *>(s), in, m, n, k, error, size);
    };
    ops.prepare_poshalf = [](CpFp8CudaPrepared *s, const CpFp8HalfPrepInput *in, uint32_t m, uint32_t n,
                             uint32_t k, char *error, size_t size) {
        return cp_fp8_cpu_prepare_poshalf(reinterpret_cast<CpFp8CpuPrepared *>(s), in, m, n, k, error, size);
    };
    ops.scan = [](CpFp8CudaPrepared *s, uint32_t h, uint32_t w, const uint8_t key[32], const uint8_t target[32],
                  uint64_t first, uint64_t count, CpFp8CudaHit *hits, uint32_t cap, uint32_t *found,
                  char *error, size_t size) {
        return cp_fp8_cpu_scan_prepared(reinterpret_cast<CpFp8CpuPrepared *>(s), h, w, key, target, first, count,
                                        hits, cap, found, error, size);
    };
    ops.destroy = [](CpFp8CudaPrepared *s) { cp_fp8_cpu_destroy(reinterpret_cast<CpFp8CpuPrepared *>(s)); };
    return ops;
}

bool le_leq(const uint8_t *x, const uint8_t *bound)
{
    for(int i = 31; i >= 0; --i) if(x[i] != bound[i]) return x[i] < bound[i];
    return true;
}

// Prepared poshalf operands, scanned in 16x16 tiles, vs the literal replay.
bool replay_scan(uint32_t k)
{
    const uint32_t m = 64, n = 512, h = 16, w = 16;
    State st = make_state();
    char err[512]{};
    CpFp8HalfPrepInput p{};
    p.base.beta = 0.004547119140625f;
    p.base.scaled_rms = 105.46875f;
    p.base.strip_threshold = 80;
    p.base.strip_exp = 4;
    p.signal_scale = 150.0f;
    std::memset(p.base.a_line_key, 0x41, 32);
    std::memset(p.base.b_line_key, 0x42, 32);
    std::memset(p.base.jackpot_key, 0x43, 32);
    std::memset(p.base.bound_le, 0xff, 32);
    p.base.bound_le[31] = 0x7f;
    if(cp_fp8_cpu_prepare_poshalf(st.get(), &p, m, n, k, err, sizeof(err))){ std::printf("  prepare: %s\n", err); return false; }
    std::vector<uint8_t> a(size_t(m) * k), bt(size_t(n) * k);
    if(cp_fp8_cpu_prepared_operands(st.get(), a.data(), bt.data(), err, sizeof(err))) return false;
    std::vector<uint32_t> cells(size_t(m) * n);
    pearl_fp8::b200_matmul(a.data(), bt.data(), nullptr, cells.data(), int(m), int(n), int(k));
    const uint32_t tile_cols = n / w, tiles = (m / h) * tile_cols;
    std::map<std::pair<uint32_t, uint32_t>, std::array<uint8_t, 32>> want;
    for(uint32_t t = 0; t < tiles; ++t){
        const uint32_t row = t / tile_cols * h, col = t % tile_cols * w;
        uint32_t tile[256];
        for(uint32_t r = 0; r < h; ++r)
            for(uint32_t j = 0; j < w; ++j) tile[r * w + j] = cells[size_t(row + r) * n + col + j];
        uint8_t msg[64];
        std::array<uint8_t, 32> d{};
        pearl_fp8::tile_fold(tile, int(h * w), msg);
        blake3_hasher hs;
        blake3_hasher_init_keyed(&hs, p.base.jackpot_key);
        blake3_hasher_update(&hs, msg, 64);
        blake3_hasher_finalize(&hs, d.data(), 32);
        if(le_leq(d.data(), p.base.bound_le)) want[{row, col}] = d;
    }
    std::vector<CpFp8CudaHit> hits(tiles);
    uint32_t found = 0;
    if(cp_fp8_cpu_scan_prepared(st.get(), h, w, p.base.jackpot_key, p.base.bound_le, 0, tiles, hits.data(), tiles,
                                &found, err, sizeof(err))){ std::printf("  scan: %s\n", err); return false; }
    int bad = found != want.size();
    for(uint32_t i = 0; i < std::min(found, tiles); ++i){
        auto it = want.find({hits[i].row, hits[i].col});
        if(it == want.end() || std::memcmp(it->second.data(), hits[i].hash, 32)) ++bad;
    }
    // A sub-range starting mid-row reports only its own tiles.
    uint32_t sub = 0;
    const bool r2 = !cp_fp8_cpu_scan_prepared(st.get(), h, w, p.base.jackpot_key, p.base.bound_le, 37, 50, hits.data(),
                                              tiles, &sub, err, sizeof(err));
    uint32_t want_sub = 0;
    for(const auto &kv : want){
        const uint32_t t = kv.first.first / h * tile_cols + kv.first.second / w;
        want_sub += t >= 37 && t < 87;
    }
    bool sub_ok = r2 && sub == want_sub;
    for(uint32_t i = 0; sub_ok && i < sub; ++i){
        const uint32_t t = hits[i].row / h * tile_cols + hits[i].col / w;
        sub_ok = t >= 37 && t < 87 && want.count({hits[i].row, hits[i].col});
    }
    std::printf("poshalf scan %ux%ux%u tiles %ux%u vs replay: %u/%u win, %s; sub-range %s\n", m, n, k, h, w, found, tiles,
                bad ? "MISMATCH" : "hits and digests exact", sub_ok ? "exact" : "MISMATCH");
    return !bad && sub_ok;
}

bool b_reuse()
{
    const uint32_t m = 32, n = 256, k = 1024;
    State st = make_state();
    char err[512]{};
    CpFp8HalfPrepInput p{};
    p.base.beta = 0.004547119140625f;
    p.base.scaled_rms = 105.46875f;
    p.base.strip_threshold = 80;
    p.base.strip_exp = 4;
    p.signal_scale = 75.0f;
    std::memset(p.base.a_line_key, 0x51, 32);
    std::memset(p.base.b_line_key, 0x52, 32);
    std::vector<uint8_t> a1(size_t(m) * k), b1(size_t(n) * k), a2(a1.size()), b2(b1.size()), a3(a1.size()), b3(b1.size());
    bool ok = !cp_fp8_cpu_prepare_poshalf(st.get(), &p, m, n, k, err, sizeof(err)) &&
              !cp_fp8_cpu_prepared_operands(st.get(), a1.data(), b1.data(), err, sizeof(err));
    std::memset(p.base.a_line_key, 0x53, 32);
    ok = ok && !cp_fp8_cpu_prepare_poshalf(st.get(), &p, m, n, k, err, sizeof(err)) &&
         !cp_fp8_cpu_prepared_operands(st.get(), a2.data(), b2.data(), err, sizeof(err));
    // A fresh state with the second keys must give the same bytes as the cached one.
    State fresh = make_state();
    ok = ok && !cp_fp8_cpu_prepare_poshalf(fresh.get(), &p, m, n, k, err, sizeof(err)) &&
         !cp_fp8_cpu_prepared_operands(fresh.get(), a3.data(), b3.data(), err, sizeof(err));
    const bool good = ok && b1 == b2 && a1 != a2 && a2 == a3 && b2 == b3;
    std::printf("B reuse across nonces: %s\n", good ? "B identical, A changes, matches a fresh state" : "MISMATCH");
    return good;
}

void bench(uint32_t m, uint32_t n, uint32_t k)
{
    State st = make_state();
    char err[512]{};
    CpFp8HalfPrepInput p{};
    p.base.beta = 0.004547119140625f;
    p.base.scaled_rms = 105.46875f;
    p.base.strip_threshold = 80;
    p.base.strip_exp = 4;
    p.signal_scale = 150.0f;
    std::memset(p.base.b_line_key, 0x62, 32);
    uint8_t zero[32]{};  // nothing wins
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const uint64_t tiles = uint64_t(m / 16) * (n / 16);
    std::vector<CpFp8CudaHit> hits(16);
    for(int rep = 0; rep < 4; ++rep){
        std::memset(p.base.a_line_key, 0x61 + rep, 32);
        const auto t0 = Clock::now();
        if(cp_fp8_cpu_prepare_poshalf(st.get(), &p, m, n, k, err, sizeof(err))){ std::printf("prepare: %s\n", err); return; }
        const auto t1 = Clock::now();
        uint32_t found = 0;
        if(cp_fp8_cpu_scan_prepared(st.get(), 16, 16, p.base.jackpot_key, zero, 0, tiles, hits.data(), 16, &found,
                                    err, sizeof(err))){ std::printf("scan: %s\n", err); return; }
        const auto t2 = Clock::now();
        std::printf("bench %ux%ux%u nonce %d (%s): prepare %.1f ms, scan %.1f ms = %.3f TMAC/s\n", m, n, k, rep,
                    rep ? "B cached" : "B built", ms(t0, t1), ms(t1, t2), double(m) * n * k / (ms(t1, t2) * 1e9));
    }
}

}  // namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    uint32_t bm = 0, bn = 0, bk = 1024;
    for(int i = 1; i < argc; ++i){
        const std::string arg = argv[i];
        if(arg == "--bench" && i + 2 < argc){
            bm = uint32_t(std::atoi(argv[++i]));
            bn = uint32_t(std::atoi(argv[++i]));
            if(i + 1 < argc && argv[i + 1][0] != '-') bk = uint32_t(std::atoi(argv[++i]));
        } else { std::fprintf(stderr, "unknown argument %s\n", arg.c_str()); return 2; }
    }
    std::printf("CPU FP8 GEMM ISA: %s\n", cp_fp8_cpu_isa());
    if(!bm){
        check(zero_signal(), "zero-signal V4 preparation vs pinned digests");
        const bool pinned = check_poshalf(0, cpu_as_cuda_ops());
        std::printf("poshalf upstream digests (35x73, K=1056/1152, alpha 150/75): %s\n", pinned ? "exact" : "MISMATCH");
        check(pinned, "poshalf V4 preparation vs pinned digests");
        check(replay_scan(1024), "poshalf 16x16 scan vs replay, K=1024");
        check(replay_scan(2048), "poshalf 16x16 scan vs replay, K=2048");
        check(b_reuse(), "B cache");
    } else {
        bench(bm, bn, bk);
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
