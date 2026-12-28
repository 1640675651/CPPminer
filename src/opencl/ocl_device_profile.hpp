#pragma once

/* What an OpenCL device is and which Pearl settings it gets.
 *
 *   device strings -> ocl_make_profile() -> OclGpuClass -> one row of the defaults table
 *   row + OclPearlRequest (flags, CP_OCL_* variables) -> ocl_resolve_pearl() -> settings
 *
 * To support a new GPU family, add a class and its row in ocl_device_profile.cpp. Nothing here
 * calls OpenCL, so tests/cp_ocl_profile_test.cpp covers devices that are not at hand. */

#include <string>
#include <vector>

/* Concrete GEMM 4-wide MAC implementation compiled into the OpenCL kernel. */
enum class Case32OclDotBackend {
    Sudot4,      // __builtin_amdgcn_sudot4 (gfx11 / RDNA3)
    Sdot4,       // __builtin_amdgcn_sdot4 (gfx9 / RDNA1-2)
    AsmDot4c,    // inline asm v_dot4c_i32_i8 (experimental / opt-in)
    KhrDpi,      // cl_khr_integer_dot_product when advertised
    KhrDpiForce, // force -cl-ext=+cl_khr_integer_dot_product
    Scalar,      // NO_DPI: broadcast cpm or packed scalar (via issue_mode)
    Wmma,        // AMD matrix cores: wave32 WMMA iu8 16x16x16 (gfx11 / gfx12)
    Dpas,        // Intel XMX: sub-group DPAS i8 8xSGx32 (Xe-HPG SG 8 / Xe2 SG 16), opt-in
};

/* How to choose backends. Pin* tries that backend then Scalar. */
enum class Case32OclDotPolicy {
    Auto,     // the device profile's order → Scalar
    ForceKhr, // KhrDpiForce → Scalar
    Off,      // Scalar only
    PinSudot4,
    PinSdot4,
    PinAsm,
    PinKhr,
    PinWmma, // Wmma only (no fallback): refuses devices other than gfx11xx / gfx12xx
    PinDpas, // Dpas only (no fallback): refuses devices without the Intel DPAS extension
};

/* Scalar (no int8 dot) MAC nest, --ocl-cpm-type. Values match the CLI/C API ints. */
enum class Case32OclCpmType {
    Auto = 0,  // the device profile's loop
    Float = 1, // float4 mad into a cpm panel, flushed to int32 every KR
    Int = 2,   // int4 mul+add straight into acc
    Mad24 = 3, // scalar mad24 straight into acc; optionally packed, two MACs per mad24
};

enum class OclVendor { Other, Amd, Intel, Nvidia, Qualcomm, Arm };

/* The vendor string decides. Only if it names no known vendor (e.g. "X.Org" on old Mesa) do the
   platform and device names count. */
OclVendor ocl_vendor(const std::string &vendor_name, const std::string &platform_name,
                     const std::string &device_name);

enum class OclGpuClass {
    Generic,
    Intel,
    Nvidia,
    Mali,
    Adreno,
    Amd,      // AMD, generation not recognized
    AmdGcn,   // gfx6-gfx8: no int8 dot instructions
    AmdGfx9,  // Vega
    AmdGfx10, // RDNA1/2
    AmdGfx11, // RDNA3
    AmdGfx12, // RDNA4
};

struct OclDeviceProfile {
    OclVendor vendor = OclVendor::Other;
    OclGpuClass gpu = OclGpuClass::Generic;
    int amd_gfx = 0;          // AMD: 6..12 from "gfxNNN(N)" in the device name, 0 = not reported
    bool has_khr_dot = false; // cl_khr_integer_dot_product

    /* Matrix-core generation: 11, 12 or 0. */
    int wmma_arch() const { return amd_gfx == 11 || amd_gfx == 12 ? amd_gfx : 0; }
};

OclDeviceProfile ocl_make_profile(const std::string &vendor_name, const std::string &platform_name,
                                  const std::string &device_name, bool has_khr_dot);

/* One row of the defaults table. */
struct OclPearlDefaults {
    OclGpuClass gpu;
    const char *name;
    int tile_mr, tile_nr;
    int macro_m, macro_n;
    std::vector<Case32OclDotBackend> dot; // tried in this order (KhrDpi only if advertised), then Scalar
    Case32OclCpmType cpm;                 // loop of the Scalar backend
    bool mad24_pack;                      // prefer the packed mad24 loop to `cpm` where it can run
    bool mad24_image;                     // ... reading the matrices through images
    bool double_buffer;
    bool wmma_pipeline;                   // Wmma backend's own register double buffer
    int macro_batch;                      // macro blocks per launch
};

const OclPearlDefaults &ocl_pearl_defaults(OclGpuClass gpu);

/* What the user asked for. 0 / -1 / Auto = not set. */
struct OclPearlRequest {
    int tile_mr = 0, tile_nr = 0;
    int macro_m = 0, macro_n = 0;
    int issue_mode = 0; // 0 = auto, 1 = broadcast, 2 = packed
    Case32OclDotPolicy dot_policy = Case32OclDotPolicy::Auto;
    Case32OclCpmType cpm = Case32OclCpmType::Auto;
    int use_lds = -1;
    int double_buffer = -1;
    int macro_batch = 0;
    /* CP_OCL_GCN, CP_OCL_MAD24_PACK, CP_OCL_MAD24_IMAGE, CP_OCL_WMMA_PIPELINE */
    int env_gcn = -1;
    int env_mad24_pack = -1;
    int env_mad24_image = -1;
    int env_wmma_pipeline = -1;
};

void ocl_read_env(OclPearlRequest *req);

/* A setting and where it came from: "profile", "default", a flag or a variable name. */
template <typename T> struct OclSetting {
    T value{};
    const char *source = "profile";
};

struct OclPearlSettings {
    OclSetting<int> tile_mr, tile_nr; // same source
    OclSetting<int> macro_m, macro_n; // same source
    OclSetting<std::vector<Case32OclDotBackend>> dot;
    OclSetting<Case32OclCpmType> cpm; // never Auto
    OclSetting<bool> mad24_pack;      // wanted; the kernel build checks whether it can run
    OclSetting<bool> mad24_image;
    /* If packing runs, it replaces an automatic `cpm` (Adreno). */
    bool mad24_pack_sets_cpm = false;
    OclSetting<bool> use_lds;
    OclSetting<bool> double_buffer;
    OclSetting<bool> wmma_pipeline;
    OclSetting<int> macro_batch;
};

OclPearlSettings ocl_resolve_pearl(const OclDeviceProfile &profile, const OclPearlRequest &req);
