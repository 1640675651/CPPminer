#include "ocl_device_profile.hpp"

#include "cp_config.h"

#include <cctype>
#include <cstdlib>

namespace {

std::string lower(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool has(const std::string &s, const char *needle) { return s.find(needle) != std::string::npos; }

/* "gfx1103" -> 11, "gfx803" -> 8, "gfx90a" -> 9 (ROCm may append ":xnack-" etc.), else 0. */
int parse_gfx(const std::string &name) {
    const size_t pos = name.find("gfx");
    if (pos == std::string::npos) {
        return 0;
    }
    size_t end = name.find_first_not_of("0123456789abcdef", pos + 3);
    if (end == std::string::npos) {
        end = name.size();
    }
    const std::string digits = name.substr(pos + 3, end - (pos + 3));
    if (digits.size() == 3) {
        return digits[0] >= '6' && digits[0] <= '9' ? digits[0] - '0' : 0;
    }
    if (digits.size() == 4 && digits[0] == '1' && digits[1] >= '0' && digits[1] <= '9') {
        return 10 + (digits[1] - '0');
    }
    return 0;
}

/* gfx6-gfx8 chip names, reported instead of "gfxNNN" by the Windows driver and Mesa. */
bool is_gcn_chip_name(const std::string &name) {
    static const char *const kChips[] = {
            "polaris", "ellesmere", "baffin", "lexa", "fiji", "tonga", "iceland",
            "topaz", "carrizo", "stoney", "hawaii", "bonaire", "tahiti", "pitcairn",
            "capeverde", "cape verde", "oland", "hainan", "kalindi", "mullins", "spectre",
            "spooky", "kaveri", "kabini", "vegam"};
    for (const char *chip : kChips) {
        if (has(name, chip)) {
            return true;
        }
    }
    return false;
}

using B = Case32OclDotBackend;
using C = Case32OclCpmType;
using G = OclGpuClass;

constexpr int kBatch = CP_MACRO_BATCH_DEFAULT;

/* Matrix cores: gfx11 measured ~1.7x sudot4 on a 780M; gfx12 runs a layout self-test at start-up.
   They refuse tiles other than 8x16 and LDS staging, which then fall through to sudot4. */
const std::vector<B> kDotWmma = {B::Wmma, B::Sudot4, B::Sdot4, B::KhrDpi};
const std::vector<B> kDotAmd = {B::Sudot4, B::Sdot4, B::KhrDpi};
/* Intel XMX (DPAS) and the AMD inline assembly stay opt-in (--ocl-dot dpas / asm). */
const std::vector<B> kDotKhr = {B::KhrDpi};

/* The defaults of every GPU class. Generic comes first and serves unknown devices.
   Mad24 on GCN: the float panel spills there (gfx803). Packed mad24 on Adreno: 51 GMAC/s against 9
   with float on an Adreno 619; on an RX 6700 XT it gained at most 5% over one-value mad24.
   WMMA double buffer: +5-8% on gfx1103, but 70.9 against 88.5 TMAC/s without it on an R9700. */
const OclPearlDefaults kDefaults[] = {
        /* class     name                    tile   macro     dot       cpm       pack   image  dbuf   wmma-pipe batch */
        {G::Generic,  "generic",              4, 8,  128, 128, kDotKhr,  C::Float, false, false, false, true,  kBatch},
        {G::Intel,    "Intel",                4, 8,  128, 128, kDotKhr,  C::Float, false, false, false, true,  kBatch},
        {G::Nvidia,   "NVIDIA",               4, 8,  128, 128, kDotKhr,  C::Float, false, false, false, true,  kBatch},
        {G::Mali,     "ARM Mali",             4, 8,  128, 128, kDotKhr,  C::Float, false, false, false, true,  kBatch},
        {G::Adreno,   "Qualcomm Adreno",      4, 8,  128, 128, kDotKhr,  C::Float, true,  true,  false, true,  kBatch},
        {G::Amd,      "AMD",                  8, 16, 128, 128, kDotAmd,  C::Float, false, false, false, true,  kBatch},
        {G::AmdGcn,   "AMD GCN (gfx6-8)",     8, 16, 128, 128, kDotAmd,  C::Mad24, false, false, false, true,  kBatch},
        {G::AmdGfx9,  "AMD gfx9 (Vega)",      8, 16, 128, 128, kDotAmd,  C::Float, false, false, false, true,  kBatch},
        {G::AmdGfx10, "AMD gfx10 (RDNA1/2)",  8, 16, 128, 128, kDotAmd,  C::Float, false, false, false, true,  kBatch},
        {G::AmdGfx11, "AMD gfx11 (RDNA3)",    8, 16, 128, 128, kDotWmma, C::Float, false, false, false, true,  kBatch},
        {G::AmdGfx12, "AMD gfx12 (RDNA4)",    8, 16, 128, 128, kDotWmma, C::Float, false, false, false, false, kBatch},
};

/* Backends for --ocl-issue / --ocl-dot; the profile's order when neither is given. */
OclSetting<std::vector<B>> resolve_dot(const OclDeviceProfile &profile, const OclPearlDefaults &row,
                                       const OclPearlRequest &req) {
    /* No scalar fallback for these two: a silent ~50x slower kernel would hide the failure. */
    if (req.dot_policy == Case32OclDotPolicy::PinWmma) {
        return {{B::Wmma}, "--ocl-dot"};
    }
    if (req.dot_policy == Case32OclDotPolicy::PinDpas) {
        return {{B::Dpas}, "--ocl-dot"};
    }
    if (req.issue_mode == 1) { /* broadcast: force the scalar nest */
        return {{B::Scalar}, "--ocl-issue"};
    }
    std::vector<B> wanted;
    switch (req.dot_policy) {
    case Case32OclDotPolicy::Off:
        break;
    case Case32OclDotPolicy::ForceKhr:
        wanted = {B::KhrDpiForce};
        break;
    case Case32OclDotPolicy::PinSudot4:
        wanted = {B::Sudot4};
        break;
    case Case32OclDotPolicy::PinSdot4:
        wanted = {B::Sdot4};
        break;
    case Case32OclDotPolicy::PinAsm:
        wanted = {B::AsmDot4c};
        break;
    case Case32OclDotPolicy::PinKhr:
        wanted = {B::KhrDpi};
        break;
    default:
        wanted = row.dot;
        break;
    }
    OclSetting<std::vector<B>> out;
    out.source = req.dot_policy == Case32OclDotPolicy::Auto ? "profile" : "--ocl-dot";
    for (B b : wanted) {
        if (b != B::KhrDpi || profile.has_khr_dot) {
            out.value.push_back(b);
        }
    }
    out.value.push_back(B::Scalar);
    return out;
}

OclSetting<bool> pick(bool def, const char *def_source, int asked, const char *asked_source) {
    if (asked >= 0) {
        return {asked != 0, asked_source};
    }
    return {def, def_source};
}

} // namespace

OclVendor ocl_vendor(const std::string &vendor_name, const std::string &platform_name,
                     const std::string &device_name) {
    const std::string v = lower(vendor_name);
    if (has(v, "advanced micro") || has(v, "amd")) {
        return OclVendor::Amd;
    }
    if (has(v, "intel")) {
        return OclVendor::Intel;
    }
    if (has(v, "nvidia")) {
        return OclVendor::Nvidia;
    }
    if (has(v, "qualcomm")) {
        return OclVendor::Qualcomm;
    }
    if (v.compare(0, 3, "arm") == 0) {
        return OclVendor::Arm;
    }
    const std::string d = lower(device_name);
    if (has(lower(platform_name), "amd") || has(d, "radeon") || has(d, "gfx")) {
        return OclVendor::Amd;
    }
    return OclVendor::Other;
}

OclDeviceProfile ocl_make_profile(const std::string &vendor_name, const std::string &platform_name,
                                  const std::string &device_name, bool has_khr_dot) {
    OclDeviceProfile p;
    p.vendor = ocl_vendor(vendor_name, platform_name, device_name);
    p.has_khr_dot = has_khr_dot;
    const std::string name = lower(device_name);
    if (p.vendor == OclVendor::Amd) {
        p.amd_gfx = parse_gfx(name);
        switch (p.amd_gfx) {
        case 6:
        case 7:
        case 8:
            p.gpu = G::AmdGcn;
            break;
        case 9:
            p.gpu = G::AmdGfx9;
            break;
        case 10:
            p.gpu = G::AmdGfx10;
            break;
        case 11:
            p.gpu = G::AmdGfx11;
            break;
        case 12:
            p.gpu = G::AmdGfx12;
            break;
        default:
            p.gpu = !has(name, "gfx") && is_gcn_chip_name(name) ? G::AmdGcn : G::Amd;
            break;
        }
    } else if (has(name, "adreno")) {
        p.gpu = G::Adreno;
    } else if (has(name, "mali")) {
        p.gpu = G::Mali;
    } else if (p.vendor == OclVendor::Intel) {
        p.gpu = G::Intel;
    } else if (p.vendor == OclVendor::Nvidia) {
        p.gpu = G::Nvidia;
    }
    return p;
}

const OclPearlDefaults &ocl_pearl_defaults(OclGpuClass gpu) {
    for (const OclPearlDefaults &row : kDefaults) {
        if (row.gpu == gpu) {
            return row;
        }
    }
    return kDefaults[0];
}

void ocl_read_env(OclPearlRequest *req) {
    auto flag = [](const char *name) {
        const char *v = std::getenv(name);
        return (v && v[0]) ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    };
    req->env_gcn = flag("CP_OCL_GCN");
    req->env_mad24_pack = flag("CP_OCL_MAD24_PACK");
    req->env_mad24_image = flag("CP_OCL_MAD24_IMAGE");
    req->env_wmma_pipeline = flag("CP_OCL_WMMA_PIPELINE");
}

OclPearlSettings ocl_resolve_pearl(const OclDeviceProfile &profile, const OclPearlRequest &req) {
    const OclPearlDefaults &row = ocl_pearl_defaults(profile.gpu);
    OclPearlSettings s;

    if (req.tile_mr > 0 && req.tile_nr > 0) {
        s.tile_mr = {req.tile_mr, "--ocl-tile"};
        s.tile_nr = {req.tile_nr, "--ocl-tile"};
    } else if (req.dot_policy == Case32OclDotPolicy::PinDpas) {
        s.tile_mr = {8, "--ocl-dot dpas"}; /* the only tile Intel XMX (DPAS) runs on */
        s.tile_nr = {16, "--ocl-dot dpas"};
    } else {
        s.tile_mr.value = row.tile_mr;
        s.tile_nr.value = row.tile_nr;
    }
    if (req.macro_m > 0 && req.macro_n > 0) {
        s.macro_m = {req.macro_m, "--ocl-macro"};
        s.macro_n = {req.macro_n, "--ocl-macro"};
    } else {
        s.macro_m.value = row.macro_m;
        s.macro_n.value = row.macro_n;
    }

    s.dot = resolve_dot(profile, row, req);

    /* An automatic mad24 is for --ocl-issue auto; broadcast and packed keep the float panel. */
    if (req.cpm != C::Auto) {
        s.cpm = {req.cpm, "--ocl-cpm-type"};
    } else if (req.issue_mode != 0) {
        s.cpm = {C::Float, "--ocl-issue"};
    } else if (req.env_gcn >= 0) {
        s.cpm = {req.env_gcn ? C::Mad24 : C::Float, "CP_OCL_GCN"};
    } else {
        s.cpm.value = row.cpm;
    }

    s.mad24_pack = pick(row.mad24_pack, "profile", req.env_mad24_pack, "CP_OCL_MAD24_PACK");
    s.mad24_image = pick(row.mad24_image, "profile", req.env_mad24_image, "CP_OCL_MAD24_IMAGE");
    s.mad24_pack_sets_cpm = row.mad24_pack && req.cpm == C::Auto;
    s.use_lds = pick(false, "default", req.use_lds, "--ocl-lds");
    s.double_buffer = pick(row.double_buffer, "profile", req.double_buffer, "--ocl-double-buff");
    s.wmma_pipeline = pick(row.wmma_pipeline, "profile", req.env_wmma_pipeline,
                           "CP_OCL_WMMA_PIPELINE");
    if (req.macro_batch > 0) {
        s.macro_batch = {req.macro_batch, "--batch-size"};
    } else {
        s.macro_batch.value = row.macro_batch;
    }
    return s;
}
