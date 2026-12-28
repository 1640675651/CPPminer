// Device detection and default settings of the OpenCL backend, from device strings alone.
#include "ocl_device_profile.hpp"

#include "cp_config.h"

#include <cstdio>
#include <string>

namespace {

int g_failed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

using G = OclGpuClass;
using B = Case32OclDotBackend;
using C = Case32OclCpmType;

struct Device {
    const char *vendor, *platform, *name;
    G gpu;
    int gfx;
};

const char kAmd[] = "Advanced Micro Devices, Inc.";
const char kApp[] = "AMD Accelerated Parallel Processing";

const Device kDevices[] = {
        {kAmd, kApp, "gfx1031", G::AmdGfx10, 10},
        {kAmd, kApp, "gfx1012", G::AmdGfx10, 10},
        {kAmd, kApp, "gfx1103", G::AmdGfx11, 11},
        {kAmd, kApp, "gfx1201", G::AmdGfx12, 12},
        {kAmd, kApp, "gfx906:sramecc+:xnack-", G::AmdGfx9, 9},
        {kAmd, kApp, "gfx90a", G::AmdGfx9, 9},
        {kAmd, kApp, "gfx803", G::AmdGcn, 8},
        {kAmd, kApp, "Ellesmere", G::AmdGcn, 0},
        {kAmd, kApp, "Some Future GPU", G::Amd, 0},
        {"AMD", "rusticl", "AMD Radeon RX 7900 XTX (radeonsi, navi31, LLVM 17)", G::Amd, 0},
        {"X.Org", "Clover", "AMD Radeon RX 580 Series (POLARIS10, DRM 3.40)", G::AmdGcn, 0},
        {"Intel(R) Corporation", "Intel(R) OpenCL Graphics", "Intel(R) Arc(TM) B580 Graphics", G::Intel, 0},
        /* Intel's CPU runtime on an AMD APU: the vendor string wins over "Radeon". */
        {"Intel(R) Corporation", "Intel(R) OpenCL", "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics", G::Intel, 0},
        {"NVIDIA Corporation", "NVIDIA CUDA", "NVIDIA GeForce GTX 1070", G::Nvidia, 0},
        {"QUALCOMM", "QUALCOMM Snapdragon(TM)", "QUALCOMM Adreno(TM)", G::Adreno, 0},
        {"ARM", "ARM Platform", "Mali-G57 r0p1", G::Mali, 0},
        {"Acme", "Acme OpenCL", "Acme X1", G::Generic, 0},
};

OclPearlSettings resolve(G gpu, const OclPearlRequest &req, bool khr = true) {
    OclDeviceProfile p;
    p.gpu = gpu;
    p.has_khr_dot = khr;
    return ocl_resolve_pearl(p, req);
}

} // namespace

int main() {
    for (const Device &d : kDevices) {
        const OclDeviceProfile p = ocl_make_profile(d.vendor, d.platform, d.name, true);
        if (p.gpu != d.gpu || p.amd_gfx != d.gfx) {
            std::fprintf(stderr, "%s: class %s, gfx %d\n", d.name, ocl_pearl_defaults(p.gpu).name,
                         p.amd_gfx);
            ++g_failed;
        }
        CHECK(ocl_pearl_defaults(d.gpu).gpu == d.gpu); /* every class has a row */

        const OclPearlSettings s = ocl_resolve_pearl(p, {});
        const bool amd = p.vendor == OclVendor::Amd;
        CHECK(s.tile_mr.value == (amd ? 8 : 4) && s.tile_nr.value == (amd ? 16 : 8));
        CHECK(s.macro_m.value == 128 && s.macro_n.value == 128);
        CHECK(s.macro_batch.value == CP_MACRO_BATCH_DEFAULT);
        CHECK(!s.double_buffer.value && !s.use_lds.value);
        CHECK(s.cpm.value == (d.gpu == G::AmdGcn ? C::Mad24 : C::Float));
        CHECK(s.mad24_pack.value == (d.gpu == G::Adreno) && s.mad24_image.value == s.mad24_pack.value);
        CHECK(s.dot.value.back() == B::Scalar);
        CHECK((s.dot.value.front() == B::Wmma) == (p.wmma_arch() != 0));
        CHECK(std::string(s.tile_mr.source) == "profile" && std::string(s.dot.source) == "profile");
    }

    CHECK(resolve(G::AmdGfx11, {}).wmma_pipeline.value);
    CHECK(!resolve(G::AmdGfx12, {}).wmma_pipeline.value);

    /* cl_khr_integer_dot_product is tried only where the device advertises it. */
    CHECK((resolve(G::Generic, {}, true).dot.value == std::vector<B>{B::KhrDpi, B::Scalar}));
    CHECK((resolve(G::Generic, {}, false).dot.value == std::vector<B>{B::Scalar}));
    CHECK((resolve(G::AmdGfx10, {}, true).dot.value ==
           std::vector<B>{B::Sudot4, B::Sdot4, B::KhrDpi, B::Scalar}));

    /* Flags win over the profile, and say so. */
    OclPearlRequest r;
    r.tile_mr = 4;
    r.tile_nr = 8;
    r.macro_m = r.macro_n = 64;
    r.double_buffer = 1;
    r.macro_batch = 16384;
    r.cpm = C::Int;
    r.dot_policy = Case32OclDotPolicy::Off;
    OclPearlSettings s = resolve(G::AmdGfx10, r);
    CHECK(s.tile_mr.value == 4 && s.tile_nr.value == 8 && std::string(s.tile_mr.source) == "--ocl-tile");
    CHECK(s.macro_m.value == 64 && std::string(s.macro_m.source) == "--ocl-macro");
    CHECK(s.double_buffer.value && std::string(s.double_buffer.source) == "--ocl-double-buff");
    CHECK(s.macro_batch.value == 16384 && std::string(s.macro_batch.source) == "--batch-size");
    CHECK(s.cpm.value == C::Int && std::string(s.cpm.source) == "--ocl-cpm-type");
    CHECK((s.dot.value == std::vector<B>{B::Scalar}));

    /* DPAS needs 8x16 and, like WMMA, never falls back to another kernel. */
    r = {};
    r.dot_policy = Case32OclDotPolicy::PinDpas;
    s = resolve(G::Intel, r);
    CHECK(s.tile_mr.value == 8 && s.tile_nr.value == 16);
    CHECK((s.dot.value == std::vector<B>{B::Dpas}));

    /* The automatic mad24 is for --ocl-issue auto only; CP_OCL_GCN overrides the detection. */
    r = {};
    r.issue_mode = 1;
    s = resolve(G::AmdGcn, r);
    CHECK(s.cpm.value == C::Float && (s.dot.value == std::vector<B>{B::Scalar}));
    r = {};
    r.env_gcn = 1;
    CHECK(resolve(G::Generic, r).cpm.value == C::Mad24);
    r.env_gcn = 0;
    CHECK(resolve(G::AmdGcn, r).cpm.value == C::Float);

    /* Packing replaces the automatic loop only where the profile prefers it. */
    r = {};
    r.env_mad24_pack = 1;
    CHECK(resolve(G::Adreno, r).mad24_pack_sets_cpm);
    CHECK(resolve(G::AmdGfx10, r).mad24_pack.value && !resolve(G::AmdGfx10, r).mad24_pack_sets_cpm);

    std::puts(g_failed ? "FAILED" : "PASSED");
    return g_failed ? 1 : 0;
}
