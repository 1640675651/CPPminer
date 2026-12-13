// Exactness and timing checks for the Pearl V4 B200 FP8 path.
//   cp_fp8_ocl_test [--device N] [--cpu-only] [--bench M N] [--variant V] [--seed S]
// 1. CPU reference (src/pearl_fp8) vs upstream fixtures and fold vector.
// 2. OpenCL cells vs fixtures and vs the CPU reference on random/adversarial data.
// 3. OpenCL scan: hits and digests vs a CPU scan at two targets.
// Exit 0 on success, 1 on a mismatch, 77 if no OpenCL device.
#include "cp_fp8_ocl.h"
#include "pearl_fp8_ref.hpp"
#include "cp_fp8_digest_fixture.h"

extern "C" {
#include "blake3.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "pearl_fp8_fixtures.inc"

namespace {

int g_fail = 0;

void check(bool ok, const char *what)
{
    if(!ok){ ++g_fail; std::printf("FAIL: %s\n", what); }
}

uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

bool cpu_fixtures()
{
    int bad = 0;
    int idx = 0;
    for(const auto &fx : kFp8Fixtures){
        std::vector<uint32_t> out(size_t(fx.m) * fx.n);
        const bool ok = pearl_fp8::b200_matmul(fx.a, fx.b, fx.c, out.data(), fx.m, fx.n, fx.k);
        if(!ok || !std::equal(out.begin(), out.end(), fx.expected)){
            std::printf("  cpu fixture %d mismatch\n", idx);
            ++bad;
        }
        ++idx;
    }
    // b200_fp8_window_keeps_small_products
    uint8_t a[32]{}, b[32]{};
    a[0] = b[0] = 0x38; a[1] = b[1] = 0x01;
    uint32_t v = 0;
    pearl_fp8::b200_matmul(a, b, nullptr, &v, 1, 1, 32);
    if(v != 0x3F800020u){ std::printf("  small-products vector got %08X\n", v); ++bad; }
    // xor_fold_extract_matches_python_reference_vector (8x8 tile)
    const float base[] = {1.0f, -2.5f, 0.0f, 3.14159f, 1e-3f, -0.0f, 448.0f, 2.0f, 0.5f, -1.0f};
    uint32_t tile[64];
    for(int i = 0; i < 64; ++i) tile[i] = f2u(base[i % 10]);
    uint8_t msg[64];
    pearl_fp8::tile_fold(tile, 64, msg);
    const char *want = "c02dd5dc7d74465fa2507ad4e868dae4de2ebea3c02dd5dc7d74465fa2507ad4e868dae4de2ebea3"
                       "c02dd5dc7d74465fa2507ad4e868dae4de2ebea3c02dd5dc";
    char got[129];
    for(int i = 0; i < 64; ++i) std::snprintf(got + 2 * i, 3, "%02x", msg[i]);
    if(std::strcmp(got, want)){ std::printf("  fold vector mismatch\n"); ++bad; }
    // Encoder spot checks against upstream dtype.rs semantics.
    if(pearl_fp8::f32_to_fp8(448.0f) != 0x7e || pearl_fp8::f32_to_fp8(1e9f) != 0x7e ||
       pearl_fp8::f32_to_fp8(-0.0f) != 0x80 || pearl_fp8::f32_to_fp8(1.0f) != 0x38 ||
       pearl_fp8::f32_to_fp8(std::ldexp(1.0f, -10)) != 0x00 ||
       pearl_fp8::f32_to_fp8(std::ldexp(3.0f, -10)) != 0x02 ||
       pearl_fp8::f32_to_fp8(INFINITY) != -1){ std::printf("  encoder spot check failed\n"); ++bad; }
    for(int x = 0; x < 256; ++x){
        if((x & 127) == 127) continue;
        if(pearl_fp8::f32_to_fp8(pearl_fp8::fp8_to_f32(uint8_t(x))) != x){ std::printf("  encoder roundtrip %02X\n", x); ++bad; break; }
    }
    std::printf("cpu reference: %d fixtures + window/fold/encoder checks, %s\n",
                idx, bad ? "MISMATCH" : "all exact");
    return bad == 0;
}

// Random finite E4M3 byte generators.
uint8_t finite(uint8_t x) { return (x & 127) == 127 ? uint8_t(x & 0xfe) : x; }

enum class Dist { uniform, gaussian, adversarial };

void fill(std::vector<uint8_t> &v, Dist d, std::mt19937_64 &rng, float row_scale = 1.0f)
{
    std::normal_distribution<float> g(0.0f, 1.0f);
    for(auto &x : v){
        switch(d){
        case Dist::uniform: x = finite(uint8_t(rng())); break;
        case Dist::gaussian: x = uint8_t(pearl_fp8::f32_to_fp8(g(rng) * row_scale)); break;
        case Dist::adversarial: {
            const uint64_t r = rng();
            const int kind = int(r % 8);
            if(kind == 0) x = 0;
            else if(kind == 1) x = uint8_t(r >> 8) & 0x87;        // subnormals
            else if(kind == 2) x = (uint8_t(r >> 8) & 0x80) | 0x7e; // +-448
            else if(kind == 3) x = (uint8_t(r >> 8) & 0x80) | 0x38; // +-1
            else x = finite(uint8_t(r >> 8));
            break;
        }
        }
    }
}

bool gpu_fixtures(int device)
{
    int bad = 0, idx = 0;
    char err[512];
    for(const auto &fx : kFp8Fixtures){
        std::vector<uint32_t> out(size_t(fx.m) * fx.n);
        if(cp_fp8_ocl_cells(device, fx.a, fx.b, fx.c, fx.m, fx.n, fx.k, out.data(), err, sizeof(err))){
            std::printf("  gpu cells error: %s\n", err);
            return false;
        }
        if(!std::equal(out.begin(), out.end(), fx.expected)){ std::printf("  gpu fixture %d mismatch\n", idx); ++bad; }
        ++idx;
    }
    std::printf("gpu fixtures: %d vectors, %s\n", idx, bad ? "MISMATCH" : "all exact");
    return bad == 0;
}

bool gpu_random(int device, std::mt19937_64 &rng)
{
    struct Case { Dist d; int m, n, k; bool carry; const char *name; };
    const Case cases[] = {
        {Dist::uniform, 8, 64, 1024, false, "uniform"},
        {Dist::gaussian, 8, 64, 1024, false, "gaussian"},
        {Dist::adversarial, 8, 64, 1024, false, "adversarial"},
        {Dist::uniform, 4, 32, 96, true, "uniform+carry"},
        {Dist::adversarial, 4, 32, 40, true, "adversarial+carry partial"},
        {Dist::gaussian, 4, 32, 4096, false, "gaussian k4096"},
    };
    char err[512];
    int bad_total = 0;
    for(const auto &c : cases){
        std::vector<uint8_t> a(size_t(c.m) * c.k), b(size_t(c.n) * c.k);
        fill(a, c.d, rng, 30.0f);
        fill(b, c.d, rng, 30.0f);
        std::vector<uint32_t> carry;
        if(c.carry){
            carry.resize(size_t(c.m) * c.n);
            std::normal_distribution<float> g(0.0f, 1000.0f);
            for(auto &x : carry) x = f2u(g(rng));
        }
        std::vector<uint32_t> ref(size_t(c.m) * c.n), got(ref.size());
        if(!pearl_fp8::b200_matmul(a.data(), b.data(), c.carry ? carry.data() : nullptr, ref.data(), c.m, c.n, c.k)){
            std::printf("  cpu reference overflow on %s\n", c.name);
            continue;
        }
        if(cp_fp8_ocl_cells(device, a.data(), b.data(), c.carry ? carry.data() : nullptr,
                            c.m, c.n, c.k, got.data(), err, sizeof(err))){
            std::printf("  gpu cells error: %s\n", err);
            return false;
        }
        int bad = 0;
        for(size_t i = 0; i < ref.size(); ++i) bad += ref[i] != got[i];
        std::printf("gpu random %-26s %3dx%-3d k=%-4d: %s (%d/%zu differ)\n", c.name, c.m, c.n, c.k,
                    bad ? "MISMATCH" : "exact", bad, ref.size());
        bad_total += bad;
    }
    return bad_total == 0;
}

bool load_real(const char *prefix, std::vector<uint8_t> &a, std::vector<uint8_t> &b)
{
    auto load = [](const std::string &path, std::vector<uint8_t> &v){
        FILE *f = std::fopen(path.c_str(), "rb");
        if(!f) return false;
        std::fseek(f, 0, SEEK_END);
        v.resize(size_t(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        const bool ok = std::fread(v.data(), 1, v.size(), f) == v.size();
        std::fclose(f);
        return ok;
    };
    return load(std::string(prefix) + "_a.bin", a) && load(std::string(prefix) + "_b.bin", b);
}

// XMX scan cells vs CPU reference on whole matrices.
bool xmx_cells(int device, std::mt19937_64 &rng, const char *real)
{
    struct Case { Dist d; uint32_t m, n; const char *name; };
    const Case cases[] = {
        {Dist::gaussian, 16, 256, "gaussian"},
        {Dist::uniform, 16, 256, "uniform"},
        {Dist::adversarial, 16, 256, "adversarial"},
    };
    const uint32_t k = 1024;
    char err[512];
    bool ok = true;
    auto run = [&](const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, uint32_t m, uint32_t n, const char *name){
        std::vector<uint32_t> ref(size_t(m) * n), got(ref.size());
        if(!pearl_fp8::b200_matmul(a.data(), b.data(), nullptr, ref.data(), int(m), int(n), int(k))){
            std::printf("  cpu reference overflow on %s\n", name);
            return;
        }
        if(cp_fp8_ocl_scan_cells(device, a.data(), b.data(), m, n, k, 4, 128, got.data(), err, sizeof(err))){
            std::printf("  xmx scan error: %s\n", err);
            ok = false;
            return;
        }
        if(std::getenv("CP_FP8_COUNT_MARK")){
            size_t marks = 0;
            for(uint32_t v : got) marks += v == 0x12345u;
            std::printf("  %s: %zu/%zu cells carry the debug marker\n", name, marks, got.size());
        }
        size_t bad = 0, first = SIZE_MAX;
        for(size_t i = 0; i < ref.size(); ++i) if(ref[i] != got[i]){ ++bad; if(first == SIZE_MAX) first = i; }
        std::printf("xmx cells %-12s %4ux%-5u k=%u: %s (%zu/%zu differ)\n", name, m, n, k,
                    bad ? "MISMATCH" : "exact", bad, ref.size());
        if(bad) std::printf("  first diff cell %zu: ref %08X got %08X\n", first, ref[first], got[first]);
        ok = ok && !bad;
    };
    for(const auto &c : cases){
        std::vector<uint8_t> a(size_t(c.m) * k), b(size_t(c.n) * k);
        fill(a, c.d, rng, 30.0f);
        fill(b, c.d, rng, 30.0f);
        run(a, b, c.m, c.n, c.name);
    }
    {
        // Carry-dominated groups: large first group, tiny later ones (exercises the
        // kernel's per-group replay fallback and coarse-grid truncation).
        const uint32_t m = 16, n = 256;
        std::vector<uint8_t> a(size_t(m) * k), b(size_t(n) * k);
        fill(a, Dist::gaussian, rng, 0.02f);
        fill(b, Dist::gaussian, rng, 0.02f);
        for(uint32_t i = 0; i < m; ++i)
            for(int u = 0; u < 32; ++u) a[size_t(i) * k + u] = uint8_t(0x7e | (rng() & 0x80));
        for(uint32_t j = 0; j < n; ++j)
            for(int u = 0; u < 32; ++u) b[size_t(j) * k + u] = 0x7e;
        run(a, b, m, n, "carry-dominant");
    }
    std::vector<uint8_t> a, b;
    if(real && load_real(real, a, b)){
        const uint32_t m = std::min<uint32_t>(uint32_t(a.size() / k), 64), n = std::min<uint32_t>(uint32_t(b.size() / k), 512);
        a.resize(size_t(m) * k);
        b.resize(size_t(n) * k);
        run(a, b, m, n, "real V4");
    }
    return ok;
}

void keyed_digest(const uint8_t key[32], const uint8_t msg[64], uint8_t out[32])
{
    blake3_hasher h;
    blake3_hasher_init_keyed(&h, key);
    blake3_hasher_update(&h, msg, 64);
    blake3_hasher_finalize(&h, out, 32);
}

bool le_leq(const uint8_t *x, const uint8_t *bound)
{
    for(int i = 31; i >= 0; --i) if(x[i] != bound[i]) return x[i] < bound[i];
    return true;
}

// CPU digests of every h x w tile of a(m x k) . b(n x k)^T.
std::vector<std::array<uint8_t, 32>> cpu_digests(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
                                                 uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                                 const uint8_t key[32]);

bool gpu_scan(int device, std::mt19937_64 &rng, uint32_t m, uint32_t n, uint32_t h = 4, uint32_t w = 128)
{
    const uint32_t k = 1024;
    std::vector<uint8_t> a(size_t(m) * k), b(size_t(n) * k);
    fill(a, Dist::gaussian, rng, 30.0f);
    fill(b, Dist::gaussian, rng, 30.0f);
    uint8_t key[32];
    for(auto &x : key) x = uint8_t(rng());
    const uint32_t tile_cols = n / w, tiles = (m / h) * tile_cols;
    const auto digest = cpu_digests(a, b, m, n, k, h, w, key);
    // Target 1: all tiles win (bound = max). Target 2: about half (top byte 0x80).
    bool ok = true;
    for(int pass = 0; pass < 2; ++pass){
        uint8_t target[32];
        std::memset(target, 0xff, 32);
        if(pass == 1) target[31] = 0x7f;
        std::map<std::pair<uint32_t, uint32_t>, std::array<uint8_t, 32>> want;
        for(uint32_t t = 0; t < tiles; ++t)
            if(le_leq(digest[t].data(), target)) want[{t / tile_cols * h, t % tile_cols * w}] = digest[t];
        std::vector<CpFp8CudaHit> hits(tiles);
        uint32_t found = 0;
        char err[512];
        if(cp_fp8_ocl_scan(device, a.data(), b.data(), m, n, k, h, w, key, target, 0, tiles,
                           hits.data(), tiles, &found, err, sizeof(err))){
            std::printf("  gpu scan error: %s\n", err);
            return false;
        }
        int bad = found != want.size();
        for(uint32_t i = 0; i < std::min(found, tiles); ++i){
            auto it = want.find({hits[i].row, hits[i].col});
            if(it == want.end() || std::memcmp(it->second.data(), hits[i].hash, 32)) ++bad;
        }
        std::printf("gpu scan %ux%u tiles %ux%u, target %d: %u/%u tiles win, %s\n", m, n, h, w, pass, found, tiles,
                    bad ? "MISMATCH" : "hits and digests exact");
        ok = ok && !bad;
    }
    return ok;
}

std::vector<std::array<uint8_t, 32>> cpu_digests(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
                                                 uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                                 const uint8_t key[32])
{
    std::vector<uint32_t> cells(size_t(m) * n);
    pearl_fp8::b200_matmul(a.data(), b.data(), nullptr, cells.data(), m, n, k);
    const uint32_t tile_cols = n / w, tiles = (m / h) * tile_cols;
    std::vector<std::array<uint8_t, 32>> digest(tiles);
    for(uint32_t t = 0; t < tiles; ++t){
        const uint32_t row = t / tile_cols * h, col = t % tile_cols * w;
        std::vector<uint32_t> tile(h * w);
        for(uint32_t r = 0; r < h; ++r)
            for(uint32_t j = 0; j < w; ++j) tile[r * w + j] = cells[size_t(row + r) * n + col + j];
        uint8_t msg[64];
        pearl_fp8::tile_fold(tile.data(), int(h * w), msg);
        keyed_digest(key, msg, digest[t].data());
    }
    return digest;
}

std::array<uint8_t, 32> hex32(const char *h)
{
    std::array<uint8_t, 32> d{};
    for(int i = 0; i < 32; ++i) d[i] = uint8_t(std::stoul(std::string(h + 2 * i, 2), nullptr, 16));
    return d;
}

// Zero-signal V4 preparation on the device against the pinned upstream
// digests (tests/cp_fp8_cuda_scan_test.cpp: m=19, n=263, h=16, scalar scan),
// then a resident XMX scan against a one-shot scan of the same operands.
bool gpu_prepare(int device)
{
    char err[512]{};
    CpFp8OclPrepared *raw = nullptr;
    if(cp_fp8_ocl_create(device, &raw, err, sizeof(err))){ std::printf("  create: %s\n", err); return false; }
    std::unique_ptr<CpFp8OclPrepared, decltype(&cp_fp8_ocl_destroy)> state(raw, cp_fp8_ocl_destroy);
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
    uint32_t found = 0;
    for(const Case &c : cases){
        std::memset(p.a_line_key, c.a_key, 32);
        std::memset(p.b_line_key, c.b_key, 32);
        if(cp_fp8_ocl_prepare(raw, &p, 19, 263, 1024, err, sizeof(err))){ std::printf("  prepare: %s\n", err); return false; }
        for(uint32_t tile = 0; tile < 2; ++tile){
            CpFp8CudaHit hit{};
            const bool good = !cp_fp8_ocl_scan_prepared(raw, 16, 128, p.jackpot_key, p.bound_le, tile, 1, &hit, 1,
                                                         &found, err, sizeof(err)) && found == 1 && hit.row == 0 &&
                              hit.col == tile * 128 && !std::memcmp(hit.hash, hex32(c.gold[tile]).data(), 32);
            std::printf("prepared %02x/%02x tile %u: %s\n", c.a_key, c.b_key, tile, good ? "digest exact" : "MISMATCH");
            ok &= good;
        }
    }
    // Resident XMX scan of a larger job vs a one-shot scan of its operands.
    const uint32_t m = 64, n = 1024, k = 1024, h = 4, w = 128;
    std::memset(p.a_line_key, 0x31, 32);
    std::memset(p.b_line_key, 0x32, 32);
    if(cp_fp8_ocl_prepare(raw, &p, m, n, k, err, sizeof(err))){ std::printf("  prepare: %s\n", err); return false; }
    std::vector<uint8_t> a(size_t(m) * k), bt(size_t(n) * k);
    if(cp_fp8_ocl_prepared_operands(raw, a.data(), bt.data(), err, sizeof(err))){ std::printf("  %s\n", err); return false; }
    const uint64_t tiles = uint64_t(m / h) * (n / w);
    std::vector<CpFp8CudaHit> res(tiles), one(tiles);
    uint32_t fr = 0, fo = 0;
    const bool r1 = !cp_fp8_ocl_scan_prepared(raw, h, w, p.jackpot_key, p.bound_le, 0, tiles, res.data(),
                                               uint32_t(tiles), &fr, err, sizeof(err));
    // Second nonce with the same B key reuses resident B and its planes.
    std::memset(p.a_line_key, 0x33, 32);
    const bool r2 = !cp_fp8_ocl_prepare(raw, &p, m, n, k, err, sizeof(err));
    std::vector<uint8_t> a2(size_t(m) * k), bt2(size_t(n) * k);
    const bool r3 = r2 && !cp_fp8_ocl_prepared_operands(raw, a2.data(), bt2.data(), err, sizeof(err));
    std::vector<CpFp8CudaHit> res2(tiles), one2(tiles);
    uint32_t fr2 = 0, fo2 = 0;
    const bool r4 = r3 && !cp_fp8_ocl_scan_prepared(raw, h, w, p.jackpot_key, p.bound_le, 0, tiles, res2.data(),
                                                     uint32_t(tiles), &fr2, err, sizeof(err));
    // One-shot scans (these invalidate the resident state).
    const bool o1 = !cp_fp8_ocl_scan(device, a.data(), bt.data(), m, n, k, h, w, p.jackpot_key, p.bound_le, 0, tiles,
                                     one.data(), uint32_t(tiles), &fo, err, sizeof(err));
    const bool o2 = !cp_fp8_ocl_scan(device, a2.data(), bt2.data(), m, n, k, h, w, p.jackpot_key, p.bound_le, 0, tiles,
                                     one2.data(), uint32_t(tiles), &fo2, err, sizeof(err));
    auto same = [&](std::vector<CpFp8CudaHit> x, std::vector<CpFp8CudaHit> y, uint32_t nx, uint32_t ny) {
        if(nx != ny || nx != tiles) return false;
        auto key = [](const CpFp8CudaHit &q) { return (uint64_t(q.row) << 32) | q.col; };
        std::sort(x.begin(), x.end(), [&](auto &l, auto &r) { return key(l) < key(r); });
        std::sort(y.begin(), y.end(), [&](auto &l, auto &r) { return key(l) < key(r); });
        for(size_t i = 0; i < x.size(); ++i)
            if(key(x[i]) != key(y[i]) || std::memcmp(x[i].hash, y[i].hash, 32)) return false;
        return true;
    };
    const bool g1 = r1 && o1 && same(res, one, fr, fo);
    const bool g2 = r4 && o2 && same(res2, one2, fr2, fo2) && bt == bt2 && a != a2;
    std::printf("prepared resident scan %ux%u nonce 1: %s\n", m, n, g1 ? "digests match one-shot" : "MISMATCH");
    std::printf("prepared resident scan %ux%u nonce 2 (B reused): %s\n", m, n, g2 ? "digests match one-shot" : "MISMATCH");
    if(!(g1 && g2) && err[0]) std::printf("  %s\n", err);
    // A one-shot scan replaced the resident operands: the prepared scan must refuse.
    const bool refused = cp_fp8_ocl_scan_prepared(raw, h, w, p.jackpot_key, p.bound_le, 0, 1, res.data(), 1,
                                                  &fr, err, sizeof(err)) != CP_FP8_CUDA_OK;
    std::printf("prepared scan after one-shot scan: %s\n", refused ? "refused" : "NOT REFUSED");
    return ok && g1 && g2 && refused;
}

// The digest fixture (tests/cp_fp8_digest_fixture.h) calls CUDA-shaped ops; the
// OpenCL functions have the same contract on their own opaque state.
CpFp8CudaOps ocl_as_cuda_ops()
{
    CpFp8CudaOps ops{};
    ops.create = [](int device, CpFp8CudaPrepared **out, char *error, size_t size) {
        CpFp8OclPrepared *p = nullptr;
        const int rc = cp_fp8_ocl_create(device, &p, error, size);
        *out = reinterpret_cast<CpFp8CudaPrepared *>(p);
        return rc;
    };
    ops.prepare = [](CpFp8CudaPrepared *s, const CpFp8PrepInput *in, uint32_t m, uint32_t n, uint32_t k,
                     char *error, size_t size) {
        return cp_fp8_ocl_prepare(reinterpret_cast<CpFp8OclPrepared *>(s), in, m, n, k, error, size);
    };
    ops.prepare_poshalf = [](CpFp8CudaPrepared *s, const CpFp8HalfPrepInput *in, uint32_t m, uint32_t n,
                             uint32_t k, char *error, size_t size) {
        return cp_fp8_ocl_prepare_poshalf(reinterpret_cast<CpFp8OclPrepared *>(s), in, m, n, k, error, size);
    };
    ops.scan = [](CpFp8CudaPrepared *s, uint32_t h, uint32_t w, const uint8_t key[32], const uint8_t target[32],
                  uint64_t first, uint64_t count, CpFp8CudaHit *hits, uint32_t cap, uint32_t *found,
                  char *error, size_t size) {
        return cp_fp8_ocl_scan_prepared(reinterpret_cast<CpFp8OclPrepared *>(s), h, w, key, target, first, count,
                                        hits, cap, found, error, size);
    };
    ops.destroy = [](CpFp8CudaPrepared *s) { cp_fp8_ocl_destroy(reinterpret_cast<CpFp8OclPrepared *>(s)); };
    return ops;
}

bool gpu_poshalf(int device)
{
    const bool pinned = check_poshalf(device, ocl_as_cuda_ops());
    std::printf("poshalf upstream digests (35x73, K=1056/1152, alpha 150/75): %s\n", pinned ? "exact" : "MISMATCH");
    char err[512]{};
    CpFp8OclPrepared *raw = nullptr;
    if(cp_fp8_ocl_create(device, &raw, err, sizeof(err))){ std::printf("  create: %s\n", err); return false; }
    std::unique_ptr<CpFp8OclPrepared, decltype(&cp_fp8_ocl_destroy)> state(raw, cp_fp8_ocl_destroy);
    bool ok = pinned;
    // m = 64 runs the 16-row XMX tiles; K=1024 and 2048 move the half boundary.
    // m = 256 is scanned in three uneven calls; with CP_FQ_BAND=64 it runs the
    // fixed-scale GEMM in four row bands that the calls cross.
    const std::pair<uint32_t, uint32_t> shapes[] = {{64, 1024}, {64, 2048}, {256, 1024}};
    for(const auto& [m, k] : shapes){
        const uint32_t n = 512, h = 16, w = 16;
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
        if(cp_fp8_ocl_prepare_poshalf(raw, &p, m, n, k, err, sizeof(err))){ std::printf("  prepare: %s\n", err); return false; }
        std::vector<uint8_t> a(size_t(m) * k), bt(size_t(n) * k);
        if(cp_fp8_ocl_prepared_operands(raw, a.data(), bt.data(), err, sizeof(err))){ std::printf("  %s\n", err); return false; }
        const auto digest = cpu_digests(a, bt, m, n, k, h, w, p.base.jackpot_key);
        const uint32_t tile_cols = n / w, tiles = (m / h) * tile_cols;
        std::map<std::pair<uint32_t, uint32_t>, std::array<uint8_t, 32>> want;
        for(uint32_t t = 0; t < tiles; ++t)
            if(le_leq(digest[t].data(), p.base.bound_le)) want[{t / tile_cols * h, t % tile_cols * w}] = digest[t];
        std::vector<CpFp8CudaHit> hits(tiles);
        uint32_t found = 0;
        const uint32_t cuts[] = {0, m == 256 ? 300u : tiles, m == 256 ? 333u : tiles, tiles};
        for(int c = 0; c < 3; ++c){
            const uint32_t first = cuts[c], count = cuts[c + 1] - cuts[c];
            uint32_t got = 0;
            if(count && cp_fp8_ocl_scan_prepared(raw, h, w, p.base.jackpot_key, p.base.bound_le, first, count,
                                                 hits.data() + found, tiles - found, &got, err, sizeof(err)))
            { std::printf("  scan: %s\n", err); return false; }
            found += got;
        }
        int bad = found != want.size();
        for(uint32_t i = 0; i < std::min(found, tiles); ++i){
            auto it = want.find({hits[i].row, hits[i].col});
            if(it == want.end() || std::memcmp(it->second.data(), hits[i].hash, 32)) ++bad;
        }
        // The signal really is in the operands: A's first and B's second half differ from zero-signal.
        CpFp8PrepInput z = p.base;
        std::vector<uint8_t> za(a.size()), zb(bt.size());
        const bool zr = !cp_fp8_ocl_prepare(raw, &z, m, n, k, err, sizeof(err)) &&
                        !cp_fp8_ocl_prepared_operands(raw, za.data(), zb.data(), err, sizeof(err));
        size_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
        for(uint32_t r = 0; r < m; ++r)
            for(uint32_t c = 0; c < k; ++c) (c < k / 2 ? a_lo : a_hi) += a[size_t(r) * k + c] != za[size_t(r) * k + c];
        for(uint32_t r = 0; r < n; ++r)
            for(uint32_t c = 0; c < k; ++c) (c < k / 2 ? b_lo : b_hi) += bt[size_t(r) * k + c] != zb[size_t(r) * k + c];
        const bool halves = zr && a_lo > 0 && a_hi == 0 && b_lo == 0 && b_hi > 0;
        std::printf("poshalf resident XMX scan %ux%ux%u tiles %ux%u: %u/%u win, %s; signal halves %s\n", m, n, k, h, w,
                    found, tiles, bad ? "MISMATCH" : "hits and digests exact", halves ? "ok" : "WRONG");
        ok = ok && !bad && halves;
    }
    return ok;
}

void bench(int device, uint32_t m, uint32_t n, std::mt19937_64 &rng)
{
    const uint32_t k = 1024, h = 4, w = 128;
    std::vector<uint8_t> a(size_t(m) * k), b(size_t(n) * k);
    fill(a, Dist::gaussian, rng, 30.0f);
    fill(b, Dist::gaussian, rng, 30.0f);
    std::vector<uint8_t> ra, rb;
    if(const char *real = std::getenv("CP_FP8_REAL"); real && load_real(real, ra, rb)){
        // Tile the real operand rows over the benchmark matrices.
        for(size_t i = 0; i < a.size(); ++i) a[i] = ra[i % ra.size()];
        for(size_t i = 0; i < b.size(); ++i) b[i] = rb[i % rb.size()];
        std::printf("bench uses real V4 operands\n");
    }
    uint8_t key[32]{}, target[32]{};  // zero target: nothing wins
    const uint64_t tiles = uint64_t(m / h) * (n / w);
    uint32_t found = 0;
    char err[512];
    CpFp8CudaHit hit;
    cp_fp8_ocl_scan(device, a.data(), b.data(), m, n, k, h, w, key, target, 0, tiles, &hit, 1, &found, err, sizeof(err));
    const int reps = 3;
    double best = 1e30;
    for(int r = 0; r < reps; ++r){
        const auto t0 = std::chrono::steady_clock::now();
        if(cp_fp8_ocl_scan(device, a.data(), b.data(), m, n, k, h, w, key, target, 0, tiles, &hit, 1,
                           &found, err, sizeof(err))){ std::printf("bench error: %s\n", err); return; }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, s);
    }
    const double macs = double(m) * n * k;
    if(std::getenv("CP_FP8_PRINT_FOUND")) std::printf("found %u\n", found);
    std::printf("bench %ux%ux%u: best %.3f ms, %.3f TMAC/s (%.0f tiles/s)\n", m, n, k, best * 1e3,
                macs / best / 1e12, double(tiles) / best);
}

// --fixture A.bin B.bin REF.npy K: every cell of a saved fixture (rows of A
// and B as E4M3 bytes, K per row; REF = canonical m x n uint32 cells as .npy)
// through the miner's scan path, plus timing of repeated scans.
bool fixture_cells(int device, const char *pa, const char *pb, const char *pref, uint32_t k)
{
    auto slurp = [](const char *path, std::vector<uint8_t> &out){
        FILE *f = std::fopen(path, "rb");
        if(!f) return false;
        std::fseek(f, 0, SEEK_END);
        out.resize(size_t(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        const bool ok = std::fread(out.data(), 1, out.size(), f) == out.size();
        std::fclose(f);
        return ok;
    };
    std::vector<uint8_t> a, b, ref;
    if(!slurp(pa, a) || !slurp(pb, b) || !slurp(pref, ref) || ref.size() < 10){
        std::printf("fixture: cannot read inputs\n");
        return false;
    }
    const uint32_t m = uint32_t(a.size() / k), n = uint32_t(b.size() / k);
    const size_t header = 10 + size_t(ref[8] | (ref[9] << 8));
    if(ref.size() - header != size_t(m) * n * 4){
        std::printf("fixture: reference holds %zu bytes, want %u x %u cells\n", ref.size() - header, m, n);
        return false;
    }
    std::vector<uint32_t> cells(size_t(m) * n);
    char err[512];
    const auto t0 = std::chrono::steady_clock::now();
    if(cp_fp8_ocl_scan_cells(device, a.data(), b.data(), m, n, k, 16, 16, cells.data(), err, sizeof(err))){
        std::printf("fixture: scan failed: %s\n", err);
        return false;
    }
    const double first = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if(const char *rep = std::getenv("CP_FX_REPEAT"))
        for(int i = std::atoi(rep); i > 0; --i)
            if(cp_fp8_ocl_scan_cells(device, a.data(), b.data(), m, n, k, 16, 16, cells.data(), err, sizeof(err))) break;
    size_t bad = 0, firstbad = SIZE_MAX;
    for(size_t i = 0; i < cells.size(); ++i){
        uint32_t r;
        std::memcpy(&r, ref.data() + header + 4 * i, 4);
        if(cells[i] != r){ if(!bad) firstbad = i; ++bad; }
    }
    std::printf("fixture %ux%ux%u: %zu / %zu cells differ (first call %.1f ms incl. upload)\n", m, n, k, bad, cells.size(), first * 1e3);
    if(bad){
        uint32_t r;
        std::memcpy(&r, ref.data() + header + 4 * firstbad, 4);
        std::printf("  first at row %zu col %zu: got %08x want %08x\n", firstbad / n, firstbad % n, cells[firstbad], r);
    }
    return bad == 0;
}

}  // namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep results when a driver ends the process early
    int device = 0, variant = -1;
    const char *real = std::getenv("CP_FP8_REAL");
    bool cpu_only = false;
    uint32_t bm = 0, bn = 0;
    uint64_t seed = 0xB200;
    const char *fx_a = nullptr, *fx_b = nullptr, *fx_ref = nullptr;
    uint32_t fx_k = 0;
    for(int i = 1; i < argc; ++i){
        const std::string arg = argv[i];
        if(arg == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if(arg == "--cpu-only") cpu_only = true;
        else if(arg == "--variant" && i + 1 < argc) variant = std::atoi(argv[++i]);
        else if(arg == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 0);
        else if(arg == "--fixture" && i + 4 < argc){
            fx_a = argv[++i]; fx_b = argv[++i]; fx_ref = argv[++i]; fx_k = uint32_t(std::atoi(argv[++i]));
        }
        else if(arg == "--bench" && i + 2 < argc){ bm = uint32_t(std::atoi(argv[++i])); bn = uint32_t(std::atoi(argv[++i])); }
        else { std::fprintf(stderr, "unknown argument %s\n", arg.c_str()); return 2; }
    }
    check(cpu_fixtures(), "cpu reference vs upstream");
    if(cpu_only) return g_fail ? 1 : 0;
    cp_fp8_ocl_set_variant(variant);
    std::mt19937_64 rng(seed);
    char err[512];
    uint32_t probe = 0;
    const uint8_t one = 0x38;
    if(cp_fp8_ocl_cells(device, &one, &one, nullptr, 1, 1, 1, &probe, err, sizeof(err))){
        std::printf("no usable OpenCL device %d: %s\n", device, err);
        return 77;
    }
    if(fx_a){
        check(fixture_cells(device, fx_a, fx_b, fx_ref, fx_k), "research fixture cells");
        std::printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
        return g_fail ? 1 : 0;
    }
    check(gpu_fixtures(device), "gpu vs upstream fixtures");
    check(gpu_random(device, rng), "gpu vs cpu reference");
    if(variant != 0) check(xmx_cells(device, rng, real), "xmx cells vs cpu reference");
    check(gpu_scan(device, rng, 16, 256), "gpu scan small");
    check(gpu_scan(device, rng, 64, 1024), "gpu scan 64x1024");
    check(gpu_scan(device, rng, 64, 512, 16, 16), "gpu scan 64x512, 16x16 tiles");
    check(gpu_prepare(device), "gpu zero-signal V4 preparation");
    check(gpu_poshalf(device), "gpu poshalf V4 preparation");
    if(bm && bn) bench(device, bm, bn, rng);
    std::printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
