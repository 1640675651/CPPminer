// Pearl V4 dense scan on OpenCL (Intel Arc): host side. See include/cp_fp8_ocl.h.
#include "cp_fp8_ocl.h"

#include "opencl_context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <new>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>
#include <climits>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace {

inline uint32_t __popcnt_compat(uint32_t x)
{
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
}
inline int __popcnt_index(uint32_t x)  // index of the lowest set bit
{
    int i = 0;
    while(!(x & 1u)){ x >>= 1; ++i; }
    return i;
}

constexpr uint32_t kMaxTileCells = 2048;
constexpr size_t kLocal = 128;
constexpr uint64_t kGroupsPerLaunch = 1u << 18;
constexpr uint32_t kXmxWideRows = 32;  // rows per work-group of fp8_scan_xmx_wide
// Rows per work-group of fp8_scan_xmx: whole tiles of 8-row DPAS blocks.
constexpr uint32_t xmx_rows(uint32_t h) { return h > 8 ? h : 8; }

int g_variant = -1;  // -1 auto (fixq, else XMX when available), 0 scalar replay, 1 XMX, 2 fixq

int fail(char* error, size_t size, int code, const char* fmt, ...)
{
    if(error && size){
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return code;
}

struct Buffer {
    cl_mem mem = nullptr;
    size_t size = 0;
    ~Buffer(){ if(mem) clReleaseMemObject(mem); }
    bool ensure(const OpenClContext& ctx, size_t bytes, cl_mem_flags flags){
        if(mem && size >= bytes) return true;
        if(mem){ clReleaseMemObject(mem); mem = nullptr; size = 0; }
        mem = ctx.alloc_buffer(bytes ? bytes : 4, flags);
        size = mem ? bytes : 0;
        return mem != nullptr;
    }
};

struct DeviceState {
    OpenClContext ctx;
    uint32_t h = 0, w = 0;
    int sg = 0;  // DPAS subgroup size, 0 without XMX
    // fq_sg: subgroup size of the fixed-scale GEMM (fixq): sg with XMX, 16 for its
    // dp4a form on Intel GPUs without XMX (fq_dp4a), 0 when neither runs.
    int fq_sg = 0;
    bool fq_dp4a = false;
    // Portable dot4 form of fixq (AMD; any GPU with CP_FP8_PORTABLE=1): fq_port set,
    // fq_dot = the dot spelling that built (FQ_DOT in cp_fp8_fixq.cl, -1 before the build).
    bool fq_port = false, fq_amd = false, fq_khr = false;
    int fq_dot = -1;
    cl_kernel scan = nullptr, cells = nullptr, xprep = nullptr, xscan = nullptr;
    cl_kernel xscan_wide = nullptr;  // kXmxWideRows rows per work-group
    cl_kernel v4lines = nullptr, v4operand = nullptr;  // zero-signal V4 preparation
    Buffer a, bt, key, target, hits, found, carry, out, a_planes, b_planes, a_meta, b_meta, a_imeta, dbg;
    // Resident operands of the prepared path (written on the device) and
    // their noise factors; the DPAS planes are shared with the one-shot scan.
    Buffer ra, rbt, e_a, e_b, f_a, f_b, line_key;
    uint64_t gen = 0;  // bumped when a one-shot call reuses the planes
    bool res_a_planes = false, res_b_planes = false;
    // fixq path (cp_fp8_fixq.cl, Xe2 SIMD16): own program per K/1024, packed
    // operands in signature order, and the dense cell matrix of the current pair.
    cl_kernel hash_cells = nullptr, hash_cells_wi = nullptr, hash_cells_pc = nullptr;
    cl_program fq_prog = nullptr;
    cl_kernel fq_gemm = nullptr, fq_sig = nullptr, fq_cert = nullptr, fq_pack = nullptr;
    uint32_t fq_cw = 0;
    cl_ulong max_alloc = 0;
    bool split_dpas = false;  // cl_intel_subgroup_split_matrix_multiply_accumulate
    Buffer fq_ap, fq_bp, fq_am, fq_bm, fq_asp, fq_bsp, fq_acw, fq_bcw, fq_aperm, fq_bperm, fq_asig, fq_bsig;
    Buffer fq_pairs, fq_cuts, fq_cells;
    // fq_pcol: the GEMM stores columns in B's packed order (fq_binv maps a
    // canonical column to its stored column; host copy for cell dumps).
    bool fq_pcol = false;
    Buffer fq_binv;
    std::vector<uint32_t> fq_binv_host;
    bool fq_res_a = false, fq_res_b = false, fq_res_cells = false, fq_tables = false;
    uint32_t fq_m = 0, fq_n = 0;
    // Row bands (fq_band_rows): rows of cells per GEMM pass, A's packed band,
    // A's order with each row relative to its band, and the band in fq_cells.
    uint32_t fq_band = 0, fq_abands = 0, fq_cells_row0 = 0;
    Buffer fq_aperm_band;
    std::string fq_logged;  // last path logged by fq_log_path
    ~DeviceState(){
        for(cl_kernel kr : {scan, cells, xprep, xscan, xscan_wide, v4lines, v4operand, hash_cells, hash_cells_wi,
                            hash_cells_pc, fq_gemm, fq_sig, fq_cert, fq_pack}) if(kr) clReleaseKernel(kr);
        if(fq_prog) clReleaseProgram(fq_prog);
    }
};

std::mutex g_mutex;
std::map<int, std::unique_ptr<DeviceState>> g_devices;

// <exe dir>/kernels, or CP_FP8_KERNEL_DIR.
std::string kernel_dir()
{
    if(const char* d = std::getenv("CP_FP8_KERNEL_DIR"); d && d[0]) return d;
    std::string exe;
#ifdef _WIN32
    char path[MAX_PATH];
    const DWORD len = GetModuleFileNameA(nullptr, path, MAX_PATH);
    if(len && len < MAX_PATH) exe.assign(path, len);
#else
    char path[PATH_MAX];
    const ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if(len > 0) exe.assign(path, size_t(len));
#endif
    const size_t slash = exe.find_last_of("\\/");
    return (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/kernels";
}

// Smallest subgroup size if the device has Intel DPAS (int8 matrix MAD), else 0.
int dpas_subgroup(cl_device_id dev)
{
    size_t len = 0;
    if(clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, nullptr, &len) != CL_SUCCESS || !len) return 0;
    std::string ext(len, ' ');
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, len, &ext[0], nullptr);
    if(ext.find("cl_intel_subgroup_matrix_multiply_accumulate") == std::string::npos) return 0;
    size_t sizes[8]{};
    size_t bytes = 0;
    const cl_device_info kSubGroupSizesIntel = 0x4108;
    if(clGetDeviceInfo(dev, kSubGroupSizesIntel, sizeof(sizes), sizes, &bytes) != CL_SUCCESS || !bytes) return 0;
    size_t best = 0;
    for(size_t i = 0; i < bytes / sizeof(size_t) && i < 8; ++i)
        if(sizes[i] == 8 || sizes[i] == 16) best = best ? std::min(best, sizes[i]) : sizes[i];
    return int(best);
}

// Returns the device state with programs built for tile h x w.
DeviceState* device_state(int device, uint32_t h, uint32_t w, char* error, size_t error_size)
{
    auto& slot = g_devices[device];
    if(!slot){
        auto st = std::make_unique<DeviceState>();
        if(!st->ctx.init(device)){
            fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL device %d is not available", device);
            return nullptr;
        }
        st->sg = std::getenv("CP_FP8_NO_XMX") ? 0 : dpas_subgroup(st->ctx.device);
        clGetDeviceInfo(st->ctx.device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(st->max_alloc), &st->max_alloc, nullptr);
        {
            size_t len = 0;
            clGetDeviceInfo(st->ctx.device, CL_DEVICE_EXTENSIONS, 0, nullptr, &len);
            std::string ext(len, ' ');
            if(len) clGetDeviceInfo(st->ctx.device, CL_DEVICE_EXTENSIONS, len, &ext[0], nullptr);
            st->split_dpas = ext.find("cl_intel_subgroup_split_matrix_multiply_accumulate") != std::string::npos;
            // dp4a form of the fixed-scale GEMM: Intel subgroups at SIMD16 and
            // cl_khr_integer_dot_product (OpenCL C 3.0), no XMX. CP_FP8_NO_DP4A disables it.
            size_t sizes[8]{}, bytes = 0;
            bool sg16 = false;
            if(clGetDeviceInfo(st->ctx.device, 0x4108 /* SUB_GROUP_SIZES_INTEL */, sizeof(sizes), sizes, &bytes) == CL_SUCCESS)
                for(size_t i = 0; i < bytes / sizeof(size_t) && i < 8; ++i) sg16 = sg16 || sizes[i] == 16;
            st->fq_dp4a = !st->sg && sg16 && !std::getenv("CP_FP8_NO_DP4A") &&
                          ext.find("cl_intel_subgroups") != std::string::npos &&
                          ext.find("cl_khr_integer_dot_product") != std::string::npos;
            // Portable dot4 fixq: AMD GPUs (sdot4 / sudot4 builtins), or forced on any
            // device with CP_FP8_PORTABLE=1 (testing); CP_FP8_NO_PORTABLE disables it.
            const std::string& vendor = st->ctx.vendor_name;
            st->fq_amd = vendor.find("AMD") != std::string::npos || vendor.find("Advanced Micro Devices") != std::string::npos;
            st->fq_khr = ext.find("cl_khr_integer_dot_product") != std::string::npos;
            const char* port = std::getenv("CP_FP8_PORTABLE");
            if(port && port[0] == '1'){
                st->sg = 0;
                st->fq_dp4a = false;
            }
            st->fq_port = !st->sg && !st->fq_dp4a && !std::getenv("CP_FP8_NO_PORTABLE") &&
                          (st->fq_amd || (port && port[0] == '1'));
            st->fq_sg = st->sg ? st->sg : (st->fq_dp4a || st->fq_port) ? 16 : 0;
        }
        std::fprintf(stderr, "[fp8-ocl] device %d: %s, %s\n", device, st->ctx.device_name.c_str(),
                     st->sg ? (st->sg == 16 ? "XMX SIMD16" : "XMX SIMD8") : st->fq_dp4a ? "no XMX, dp4a"
                     : st->fq_port ? "no XMX, portable dot4" : "no XMX");
        slot = std::move(st);
    }
    DeviceState* st = slot.get();
    if(st->scan && st->h == h && st->w == w) return st;
    for(cl_kernel* kr : {&st->scan, &st->cells, &st->xprep, &st->xscan, &st->xscan_wide, &st->v4lines, &st->v4operand,
                         &st->hash_cells, &st->hash_cells_wi, &st->hash_cells_pc})
        if(*kr){ clReleaseKernel(*kr); *kr = nullptr; }
    if(st->ctx.program){ clReleaseProgram(st->ctx.program); st->ctx.program = nullptr; }
    const std::string dir = kernel_dir();
    const auto read = [&](const char* name){ return read_text_file((dir + "/" + name).c_str()); };
    std::string src = read("cp_ocl_blake3.cl") + read("cp_fp8_b200.cl") + read("cp_fp8_v4prep.cl");
    const bool xmx = st->sg && w % uint32_t(st->sg) == 0 && (h == 4 || h == 8 || h == 16);
    if(xmx){
        // The XMX scan twice: xmx_rows(h) rows per work-group (one 16-row tile
        // takes two 8-row blocks), and kXmxWideRows rows sharing B.
        const std::string x = read("cp_fp8_b200_xmx.cl");
        if(xmx_rows(h) != 8) src += "\n#define NRB " + std::to_string(xmx_rows(h) / 8) + "\n";
        src += x;
        if(x.find("XSCAN_NAME") != std::string::npos) src += "\n#undef NRB\n#undef XSCAN_NAME\n#define NRB " + std::to_string(kXmxWideRows / 8) +
               "\n#define XSCAN_NAME fp8_scan_xmx_wide\n" + x;
    }
    if(src.find("fp8_scan_replay") == std::string::npos || src.find("fp8_v4_operand") == std::string::npos ||
       (xmx && src.find("fp8_scan_xmx") == std::string::npos)){
        fail(error, error_size, CP_FP8_CUDA_ERROR, "cannot read FP8 kernels from %s", dir.c_str());
        return nullptr;
    }
    std::string opts = "-cl-std=CL1.2 -DTILE_H=" + std::to_string(h) + " -DTILE_W=" + std::to_string(w);
    if(xmx) opts += " -DSG=" + std::to_string(st->sg);
    if(const char* d = std::getenv("CP_FP8_DEFS"); d && d[0]) opts += std::string(" ") + d;  // experiments
    if(!st->ctx.build_program_from_source(src.c_str(), opts.c_str())){
        fail(error, error_size, CP_FP8_CUDA_ERROR, "FP8 kernel build failed on %s", st->ctx.device_name.c_str());
        return nullptr;
    }
    st->scan = st->ctx.create_kernel("fp8_scan_replay");
    st->cells = st->ctx.create_kernel("fp8_cells_replay");
    st->v4lines = st->ctx.create_kernel("fp8_v4_noise_lines");
    st->v4operand = st->ctx.create_kernel("fp8_v4_operand");
    if(src.find("fp8_hash_cells") != std::string::npos) st->hash_cells = st->ctx.create_kernel("fp8_hash_cells");
    if(src.find("fp8_hash_cells_wi") != std::string::npos) st->hash_cells_wi = st->ctx.create_kernel("fp8_hash_cells_wi");
    if(src.find("fp8_hash_cells_pc") != std::string::npos) st->hash_cells_pc = st->ctx.create_kernel("fp8_hash_cells_pc");
    if(xmx){
        st->xprep = st->ctx.create_kernel("fp8_xmx_prep");
        st->xscan = st->ctx.create_kernel("fp8_scan_xmx");
        if(src.find("XSCAN_NAME") != std::string::npos) st->xscan_wide = st->ctx.create_kernel("fp8_scan_xmx_wide");
        else st->xscan_wide = (clRetainKernel(st->xscan), st->xscan);  // older kernel file: narrow only
    }
    if(!st->scan || !st->cells || !st->v4lines || !st->v4operand || (xmx && (!st->xprep || !st->xscan || !st->xscan_wide))){
        fail(error, error_size, CP_FP8_CUDA_ERROR, "FP8 kernels missing after build");
        return nullptr;
    }
    if(xmx && std::getenv("CP_FP8_TIMING")){
        for(cl_kernel kr : {st->xscan, st->xscan_wide}){
            cl_ulong priv = 0, spill = 0;
            clGetKernelWorkGroupInfo(kr, st->ctx.device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr);
            clGetKernelWorkGroupInfo(kr, st->ctx.device, 0x4109 /* SPILL_MEM_SIZE_INTEL */, sizeof(spill), &spill, nullptr);
            std::fprintf(stderr, "[fp8-ocl] xmx kernel%s private %llu B, spill %llu B\n", kr == st->xscan ? "" : " (wide)",
                         (unsigned long long)priv, (unsigned long long)spill);
        }
    }
    st->h = h;
    st->w = w;
    return st;
}

#define OCL_CHECK(call) do { \
    const cl_int rc_ = (call); \
    if(rc_ != CL_SUCCESS) \
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "%s: %s", #call, \
                    OpenClContext::error_string(rc_).c_str()); \
} while(0)

template <typename T>
cl_int set_arg(cl_kernel kr, cl_uint i, const T& v) { return clSetKernelArg(kr, i, sizeof(T), &v); }

// One operand's DPAS planes and per-(row, group) metadata.
int xmx_prep(DeviceState* st, cl_mem src, uint32_t rows, uint32_t k, uint32_t is_b,
             Buffer& planes, Buffer& meta, Buffer* imeta, char* error, size_t error_size)
{
    const OpenClContext& ctx = st->ctx;
    const uint32_t blk = is_b ? uint32_t(st->sg) : 8u, groups = k / 32;
    const size_t blocks = (rows + blk - 1) / blk;
    if(!planes.ensure(ctx, blocks * groups * 3 * 32 * blk, CL_MEM_READ_WRITE) ||
       !meta.ensure(ctx, size_t(rows) * groups * 64, CL_MEM_READ_WRITE) ||
       (imeta && !imeta->ensure(ctx, blocks * groups * 256, CL_MEM_READ_WRITE)))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 plane allocation failed");
    cl_kernel kr = st->xprep;
    OCL_CHECK(set_arg(kr, 0, src));
    OCL_CHECK(set_arg(kr, 1, cl_uint(rows)));
    OCL_CHECK(set_arg(kr, 2, cl_uint(k)));
    OCL_CHECK(set_arg(kr, 3, cl_uint(is_b)));
    OCL_CHECK(set_arg(kr, 4, planes.mem));
    OCL_CHECK(set_arg(kr, 5, meta.mem));
    OCL_CHECK(clSetKernelArg(kr, 6, sizeof(cl_mem), imeta ? &imeta->mem : nullptr));
    const size_t global[2] = {(groups + 31) / 32 * 32, rows}, local[2] = {32, 1};
    OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, local, 0, nullptr, nullptr));
    return CP_FP8_CUDA_OK;
}

// ---- fixq path (cp_fp8_fixq.cl) --------------------------------------------

// Pair tables of the unified repair: for E4M3
// codes (i, j), pairs = (V_i V_j - 64 (V_i>>3)(V_j>>3), |V_i V_j| & 0x3fffff with
// the sign in bit 31), cuts[t] = delta - sign * (|product| mod 2^t), t < 23.
int fq_tables(DeviceState* st, char* error, size_t error_size)
{
    if(st->fq_tables) return CP_FP8_CUDA_OK;
    int64_t val[256];
    for(int u = 0; u < 256; ++u){
        const int field = (u >> 3) & 15;
        const int64_t mag = int64_t((u & 7) + (field ? 8 : 0)) << std::max(field - 1, 0);
        val[u] = (u & 128) ? -mag : mag;
    }
    std::vector<int32_t> pairs(size_t(65536) * 2), cuts(size_t(23) * 65536);
    for(int i = 0; i < 256; ++i)
        for(int j = 0; j < 256; ++j){
            const size_t id = size_t(i) * 256 + j;
            const int64_t prod = val[i] * val[j];
            const int64_t delta = prod - 64 * ((val[i] >> 3) * (val[j] >> 3));
            const int64_t mag = prod < 0 ? -prod : prod;
            const int64_t sign = (prod > 0) - (prod < 0);
            pairs[2 * id] = int32_t(uint32_t(uint64_t(delta)));
            pairs[2 * id + 1] = int32_t(uint32_t(uint64_t((mag & 0x3fffff) | (prod < 0 ? (int64_t(1) << 31) : 0))));
            for(int t = 0; t < 23; ++t)
                cuts[size_t(t) * 65536 + id] = int32_t(uint32_t(uint64_t(delta - sign * (mag & ((int64_t(1) << t) - 1)))));
        }
    const OpenClContext& ctx = st->ctx;
    if(!st->fq_pairs.ensure(ctx, pairs.size() * 4, CL_MEM_READ_ONLY) || !st->fq_cuts.ensure(ctx, cuts.size() * 4, CL_MEM_READ_ONLY) ||
       !ctx.write_buffer(st->fq_pairs.mem, pairs.data(), pairs.size() * 4) ||
       !ctx.write_buffer(st->fq_cuts.mem, cuts.data(), cuts.size() * 4))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 pair table upload failed");
    st->fq_tables = true;
    return CP_FP8_CUDA_OK;
}

// Rows per certificate tile: the SIMD16 kernel's 16 x 16 subgroup tiles or
// the SIMD8 kernel's 8 x 8.
uint32_t fq_tile(const DeviceState* st) { return st->fq_sg == 16 ? 16u : 8u; }

// Rows of FP32 cells per GEMM pass. All m rows when the m x n cells fit one
// allocation; otherwise row bands of up to 4 GiB (a multiple of 64 rows), each
// computed and hashed in turn (scan_impl). 0: not even 64 rows fit.
// CP_FQ_BAND=<rows> forces smaller bands (multiple of 64) for testing.
uint32_t fq_band_rows(const DeviceState* st, uint32_t m, uint32_t n)
{
    const uint64_t row_bytes = uint64_t(n) * 4;
    uint64_t band = m;
    if(uint64_t(m) * row_bytes > st->max_alloc){
        const uint64_t limit = std::min<uint64_t>(st->max_alloc, uint64_t(4) << 30);
        band = limit / row_bytes / 64 * 64;
    }
    if(const char* e = std::getenv("CP_FQ_BAND")){
        const uint64_t forced = std::strtoull(e, nullptr, 0);
        if(forced && forced % 64 == 0 && forced < band) band = forced;
    }
    return band >= m ? m : band >= 64 ? uint32_t(band) : 0u;
}

bool fq_eligible(const DeviceState* st, uint32_t m, uint32_t n, uint32_t k)
{
    if(!st->hash_cells || n % 16) return false;
    const uint32_t band = fq_band_rows(st, m, n);
    // Bands hash with the per-tile kernels, which take the band's first row.
    if(!band || (band < m && !st->hash_cells_wi && !st->hash_cells_pc)) return false;
    if(st->fq_sg == 16) return m % 16 == 0 && k % 1024 == 0;
    // SIMD8 (Arc A-series): split DPAS pairs adjacent 8-column tiles; one certificate word (K = 1024).
    return st->sg == 8 && st->split_dpas && m % 8 == 0 && k == 1024;
}

// Builds cp_fp8_fixq.cl (SIMD16) or cp_fp8_fixq_sg8.cl (SIMD8) with
// cp_fp8_fqpack.cl for K (FQ_CW = K / 1024 certificate words per tile).
int fq_program(DeviceState* st, uint32_t k, char* error, size_t error_size)
{
    const uint32_t cw = k / 1024;
    if(st->fq_prog && st->fq_cw == cw) return CP_FP8_CUDA_OK;
    for(cl_kernel* kr : {&st->fq_gemm, &st->fq_sig, &st->fq_cert, &st->fq_pack})
        if(*kr){ clReleaseKernel(*kr); *kr = nullptr; }
    if(st->fq_prog){ clReleaseProgram(st->fq_prog); st->fq_prog = nullptr; }
    st->fq_cw = 0;
    const std::string dir = kernel_dir();
    const char* gemm_file = st->fq_sg == 16 ? "cp_fp8_fixq.cl" : "cp_fp8_fixq_sg8.cl";
    const std::string src = read_text_file((dir + "/" + gemm_file).c_str()) + "\n" +
                            read_text_file((dir + "/cp_fp8_fqpack.cl").c_str());
    if(src.find("fq_pack") == std::string::npos || src.find("__kernel void fixq") == std::string::npos)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "cannot read %s / cp_fp8_fqpack.cl from %s", gemm_file, dir.c_str());
    const char* text = src.c_str();
    cl_int err = CL_SUCCESS;
    // Packed-column stores (default; CP_FQ_PCOL=0 stores canonical columns):
    // on the B580 at 2048 x 131072 the scattered canonical stores cost the GEMM
    // ~2.7 ms per attempt, the gathered hash reads ~0.3 ms.
    const char* pc = std::getenv("CP_FQ_PCOL");
    const bool pcol = st->hash_cells_pc && !(pc && pc[0] == '0');
    const std::string common = " -DFQ_CW=" + std::to_string(cw) + (pcol ? " -DFQ_PCOL" : "");
    // Build attempts: one for the Intel forms; the portable form tries its dot
    // spellings best first (AMD: sudot4 on RDNA3/4, sdot4 on GFX9/RDNA2; KHR when
    // advertised; scalar last). A spelling the compiler rejects falls through.
    // CP_FP8_PORT_DOT=<0..3> pins one.
    std::vector<std::pair<int, std::string>> tries;
    if(st->fq_port){
        std::vector<int> dots;
        if(const char* e = std::getenv("CP_FP8_PORT_DOT")) dots.push_back(std::atoi(e));
        else {
            if(st->fq_amd){ dots.push_back(1); dots.push_back(2); }
            if(st->fq_khr) dots.push_back(3);
            dots.push_back(0);
        }
        for(int d : dots)
            tries.emplace_back(d, std::string(d == 3 ? "-cl-std=CL3.0" : "-cl-std=CL2.0") +
                                      " -DFQ_PORTABLE -DFQ_DP4A -DFQ_SIGNED_LIMBS -DFQ_DOT=" + std::to_string(d) + common);
    } else {
        tries.emplace_back(-1, std::string(st->fq_dp4a ? "-cl-std=CL3.0 -DFQ_DP4A" : "-cl-std=CL2.0") + common);
    }
    std::string log;
    for(const auto& t : tries){
        st->fq_prog = clCreateProgramWithSource(st->ctx.context, 1, &text, nullptr, &err);
        if(err != CL_SUCCESS)
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "fixq program: %s", OpenClContext::error_string(err).c_str());
        err = clBuildProgram(st->fq_prog, 1, &st->ctx.device, t.second.c_str(), nullptr, nullptr);
        if(err == CL_SUCCESS){
            st->fq_dot = t.first;
            break;
        }
        size_t len = 0;
        clGetProgramBuildInfo(st->fq_prog, st->ctx.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
        log.assign(len, ' ');
        if(len) clGetProgramBuildInfo(st->fq_prog, st->ctx.device, CL_PROGRAM_BUILD_LOG, len, &log[0], nullptr);
        if(std::getenv("CP_FP8_TIMING") || &t == &tries.back())
            std::fprintf(stderr, "[fp8-ocl] fixq build failed (%s):\n%s\n", t.second.c_str(), log.c_str());
        clReleaseProgram(st->fq_prog);
        st->fq_prog = nullptr;
    }
    if(!st->fq_prog)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "fixq kernel build failed on %s", st->ctx.device_name.c_str());
    if(st->fq_port){
        static const char* const kDot[] = {"scalar multiply-adds", "__builtin_amdgcn_sudot4", "__builtin_amdgcn_sdot4",
                                           "cl_khr_integer_dot_product"};
        std::printf("[fp8-ocl] fixq dot4 form: %s\n", st->fq_dot >= 0 && st->fq_dot <= 3 ? kDot[st->fq_dot] : "?");
        std::fflush(stdout);
    }
    st->fq_gemm = clCreateKernel(st->fq_prog, st->fq_sg == 16 ? "fixq" : "fixq_sg8", &err);
    st->fq_sig = clCreateKernel(st->fq_prog, "fq_signature", &err);
    st->fq_cert = clCreateKernel(st->fq_prog, "fq_cert", &err);
    st->fq_pack = clCreateKernel(st->fq_prog, "fq_pack", &err);
    if(!st->fq_gemm || !st->fq_sig || !st->fq_cert || !st->fq_pack)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "fixq kernels missing after build");
    if(std::getenv("CP_FP8_TIMING")){
        cl_ulong priv = 0, spill = 0;
        clGetKernelWorkGroupInfo(st->fq_gemm, st->ctx.device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr);
        clGetKernelWorkGroupInfo(st->fq_gemm, st->ctx.device, 0x4109 /* SPILL_MEM_SIZE_INTEL */, sizeof(spill), &spill, nullptr);
        std::fprintf(stderr, "[fp8-ocl] fixq kernel (K %u) private %llu B, spill %llu B\n", k,
                     (unsigned long long)priv, (unsigned long long)spill);
    }
    st->fq_cw = cw;
    st->fq_pcol = pcol;
    return CP_FP8_CUDA_OK;
}

// The greedy row order on rows
// [0, count) of `order`, `block` rows per tile: start each tile from the hardest
// remaining row (8 * tiny groups + low groups), then add the rows that overlap
// the tile's tiny / low masks most. Low groups set in over 90% of the window's
// rows are ignored. Ties go to the first row in input order, as np.argmax.
void fq_greedy(const uint32_t* tiny, const uint32_t* low, uint32_t* order, size_t count, uint32_t block)
{
    int freq[32]{};
    for(size_t i = 0; i < count; ++i)
        for(uint32_t x = low[order[i]]; x; x &= x - 1) ++freq[__popcnt_index(x)];
    uint32_t keep = 0;
    for(int j = 0; j < 32; ++j) if(!(double(freq[j]) / double(count) > 0.9)) keep |= 1u << j;
    std::vector<uint32_t> fm(count), lm(count), src(order, order + count);
    std::vector<uint8_t> used(count, 0);
    for(size_t i = 0; i < count; ++i){ fm[i] = tiny[src[i]]; lm[i] = low[src[i]] & keep; }
    auto pc = [](uint32_t x){ return int(__popcnt_compat(x)); };
    auto weight = [&](uint32_t f, uint32_t l){ return 8 * pc(f) + pc(l); };
    size_t out = 0;
    for(size_t tile = 0; tile < count / block; ++tile){
        uint32_t f = 0, l = 0;
        for(uint32_t step = 0; step < block; ++step){
            int best = INT32_MIN;
            size_t pick = 0;
            for(size_t i = 0; i < count; ++i){
                if(used[i]) continue;
                const int score = step ? 2 * weight(fm[i] & f, lm[i] & l) - weight(fm[i] & ~f, lm[i] & ~l)
                                       : weight(fm[i], lm[i]);
                if(score > best){ best = score; pick = i; }
            }
            used[pick] = 1;
            order[out++] = src[pick];
            f |= fm[pick];
            l |= lm[pick];
        }
    }
}

// One operand: row signatures on the device, a host sort that groups rows
// failing the same K32 groups (a cheap stand-in for the greedy
// order: 83.8% vs 84.9% certified tile-groups on poshalf K=1024), then packing
// and 16-row certificates in that order.
// band (A only): sort A within row bands of that many rows, so each band of
// cells comes from a contiguous range of packed row tiles, and upload the order
// relative to each band's first row to fq_aperm_band for the GEMM's stores.
int fq_pack_side(DeviceState* st, cl_mem codes, uint32_t rows, uint32_t k, bool is_b,
                 Buffer& planes, Buffer& meta, Buffer& sparse, Buffer& certw, Buffer& perm, Buffer& sig,
                 char* error, size_t error_size, uint32_t band = 0)
{
    const OpenClContext& ctx = st->ctx;
    const uint32_t groups = k / 32, cw = k / 1024, tile = fq_tile(st);
    if(!sig.ensure(ctx, size_t(rows) * cw * 12, CL_MEM_READ_WRITE) || !perm.ensure(ctx, size_t(rows) * 4, CL_MEM_READ_WRITE) ||
       !planes.ensure(ctx, size_t(rows) * k * 2, CL_MEM_READ_WRITE) ||
       !meta.ensure(ctx, size_t(rows) * groups * 8, CL_MEM_READ_WRITE) ||
       !sparse.ensure(ctx, size_t(rows) * groups * 64, CL_MEM_READ_WRITE) ||
       !certw.ensure(ctx, size_t(rows / tile) * cw * 4, CL_MEM_READ_WRITE))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 fixq allocation failed");
    {
        cl_kernel kr = st->fq_sig;
        OCL_CHECK(set_arg(kr, 0, codes));
        OCL_CHECK(set_arg(kr, 1, cl_uint(k)));
        OCL_CHECK(set_arg(kr, 2, cl_uint(is_b ? 0 : 1)));
        OCL_CHECK(set_arg(kr, 3, sig.mem));
        const size_t global[2] = {cw, rows};
        OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
    }
    std::vector<uint32_t> s(size_t(rows) * cw * 3), order(rows);
    if(!ctx.read_buffer(sig.mem, s.data(), s.size() * 4))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 signature readback failed");
    for(uint32_t i = 0; i < rows; ++i) order[i] = i;
    // Sort within windows of `win` rows: the GEMM stores each cell at its
    // canonical column, so a window bounds how far apart neighbouring lanes write.
    // B: windows of 4096 columns, matching the GEMM's column slices (the
    // stores of one slice then stay within 16 KB of each row).
    size_t win = is_b ? 4096 : rows;
    if(const char* e = std::getenv(is_b ? "CP_FQ_BWIN" : "CP_FQ_AWIN")) win = size_t(std::strtoull(e, nullptr, 0));
    if(!win || win % 16 || win > rows) win = rows;
    const bool banded = !is_b && band && band < rows;
    if(banded) win = band;
    for(size_t w0 = 0; w0 < rows; w0 += win)
        std::stable_sort(order.begin() + w0, order.begin() + std::min<size_t>(rows, w0 + win), [&](uint32_t x, uint32_t y){
            return std::lexicographical_compare(s.begin() + size_t(x) * cw, s.begin() + size_t(x + 1) * cw,
                                                s.begin() + size_t(y) * cw, s.begin() + size_t(y + 1) * cw);
        });
    // B (fixed for the whole job): the greedy order per window, which
    // on a poshalf test job lifts the GEMM from 6.97 to 8.11 TMAC/s over the
    // sort alone (A's order barely matters). One K word only.
    const char* g = std::getenv("CP_FQ_GREEDY");
    if(is_b && cw == 1 && win % tile == 0 && !(g && g[0] == '0')){
        const uint32_t* tiny = s.data() + size_t(rows);
        const uint32_t* low = s.data() + size_t(rows) * 2;
        const size_t windows = (rows + win - 1) / win;
        const unsigned nthreads = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), unsigned(windows)));
        std::vector<std::thread> pool;
        std::atomic<size_t> next{0};
        for(unsigned t = 0; t < nthreads; ++t)
            pool.emplace_back([&]{
                for(size_t w; (w = next++) < windows;){
                    const size_t w0 = w * win;
                    fq_greedy(tiny, low, order.data() + w0, std::min<size_t>(win, rows - w0), tile);
                }
            });
        for(auto& th : pool) th.join();
    }
    if(!ctx.write_buffer(perm.mem, order.data(), order.size() * 4))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 order upload failed");
    if(banded){
        std::vector<uint32_t> local(rows);
        for(uint32_t i = 0; i < rows; ++i) local[i] = order[i] - i / band * band;
        if(!st->fq_aperm_band.ensure(ctx, size_t(rows) * 4, CL_MEM_READ_ONLY) ||
           !ctx.write_buffer(st->fq_aperm_band.mem, local.data(), local.size() * 4))
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 band order upload failed");
    }
    if(is_b){
        std::vector<uint32_t>& inv = st->fq_binv_host;
        inv.assign(rows, 0);
        for(uint32_t i = 0; i < rows; ++i) inv[order[i]] = i;
        if(!st->fq_binv.ensure(ctx, size_t(rows) * 4, CL_MEM_READ_ONLY) ||
           !ctx.write_buffer(st->fq_binv.mem, inv.data(), inv.size() * 4))
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 inverse order upload failed");
    }
    {
        cl_kernel kr = st->fq_pack;
        OCL_CHECK(set_arg(kr, 0, codes));
        OCL_CHECK(set_arg(kr, 1, perm.mem));
        OCL_CHECK(set_arg(kr, 2, cl_uint(k)));
        OCL_CHECK(set_arg(kr, 3, cl_uint(is_b ? 1 : 0)));
        OCL_CHECK(set_arg(kr, 4, cl_uint(st->fq_sg)));
        OCL_CHECK(set_arg(kr, 5, planes.mem));
        OCL_CHECK(set_arg(kr, 6, meta.mem));
        OCL_CHECK(set_arg(kr, 7, sparse.mem));
        const size_t global[2] = {groups, rows};
        OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
    }
    {
        cl_kernel kr = st->fq_cert;
        OCL_CHECK(set_arg(kr, 0, sig.mem));
        OCL_CHECK(set_arg(kr, 1, perm.mem));
        OCL_CHECK(set_arg(kr, 2, cl_uint(cw)));
        OCL_CHECK(set_arg(kr, 3, cl_uint(tile)));
        OCL_CHECK(set_arg(kr, 4, certw.mem));
        const size_t global[2] = {cw, rows / tile};
        OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
    }
    return CP_FP8_CUDA_OK;
}

// Packs what changed and computes the cells of rows [row0, row0 + band) of
// a . bt^T into st->fq_cells (row-major band x n FP32 bits relative to row0,
// canonical rows; band = st->fq_band, set by the caller; row0 a multiple of it).
int fq_compute(DeviceState* st, cl_mem a_mem, cl_mem bt_mem, uint32_t m, uint32_t n, uint32_t k,
               uint32_t row0, char* error, size_t error_size)
{
    const uint32_t band = st->fq_band, rows = std::min(band, m - row0);
    int rc = fq_program(st, k, error, error_size);
    if(rc == CP_FP8_CUDA_OK) rc = fq_tables(st, error, error_size);
    if(rc != CP_FP8_CUDA_OK) return rc;
    const bool timing = std::getenv("CP_FP8_TIMING") != nullptr;
    const OpenClContext& ctx = st->ctx;
    auto t0 = std::chrono::steady_clock::now();
    bool packed = false;
    if(!st->fq_res_b || st->fq_n != n){
        st->fq_res_cells = false;
        if((rc = fq_pack_side(st, bt_mem, n, k, true, st->fq_bp, st->fq_bm, st->fq_bsp, st->fq_bcw, st->fq_bperm,
                              st->fq_bsig, error, error_size)))
            return rc;
        st->fq_res_b = true;
        st->fq_n = n;
        packed = true;
    }
    if(!st->fq_res_a || st->fq_m != m || st->fq_abands != band){
        st->fq_res_cells = false;
        if((rc = fq_pack_side(st, a_mem, m, k, false, st->fq_ap, st->fq_am, st->fq_asp, st->fq_acw, st->fq_aperm,
                              st->fq_asig, error, error_size, band)))
            return rc;
        st->fq_res_a = true;
        st->fq_m = m;
        st->fq_abands = band;
        packed = true;
    }
    if(st->fq_res_cells && st->fq_cells_row0 == row0) return CP_FP8_CUDA_OK;
    st->fq_res_cells = false;
    if(!st->fq_cells.ensure(ctx, size_t(band) * n * 4, CL_MEM_READ_WRITE))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 cell buffer (%u x %u) allocation failed", band, n);
    const cl_mem aperm = band < m ? st->fq_aperm_band.mem : st->fq_aperm.mem;
    if(timing && packed){
        OCL_CHECK(clFinish(ctx.queue));
        std::fprintf(stderr, "[fp8-ocl] fixq pack %.3f ms\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
        t0 = std::chrono::steady_clock::now();
    }
    cl_kernel kr = st->fq_gemm;
    if(st->fq_sg == 16){
        OCL_CHECK(set_arg(kr, 0, st->fq_ap.mem));
        OCL_CHECK(set_arg(kr, 1, st->fq_bp.mem));
        OCL_CHECK(set_arg(kr, 2, st->fq_am.mem));
        OCL_CHECK(set_arg(kr, 3, st->fq_bm.mem));
        OCL_CHECK(set_arg(kr, 4, st->fq_asp.mem));
        OCL_CHECK(set_arg(kr, 5, st->fq_bsp.mem));
        OCL_CHECK(set_arg(kr, 6, cl_uint(k)));
        OCL_CHECK(set_arg(kr, 7, cl_uint(n)));
        OCL_CHECK(set_arg(kr, 8, st->fq_cells.mem));
        OCL_CHECK(set_arg(kr, 9, aperm));
        OCL_CHECK(set_arg(kr, 10, st->fq_bperm.mem));
        OCL_CHECK(set_arg(kr, 11, st->fq_pairs.mem));
        OCL_CHECK(set_arg(kr, 12, st->fq_cuts.mem));
        OCL_CHECK(set_arg(kr, 13, st->fq_acw.mem));
        OCL_CHECK(set_arg(kr, 14, st->fq_bcw.mem));
    } else {
        OCL_CHECK(set_arg(kr, 0, st->fq_ap.mem));
        OCL_CHECK(set_arg(kr, 1, st->fq_bp.mem));
        OCL_CHECK(set_arg(kr, 2, st->fq_am.mem));
        OCL_CHECK(set_arg(kr, 3, st->fq_bm.mem));
        OCL_CHECK(set_arg(kr, 4, st->fq_asp.mem));
        OCL_CHECK(set_arg(kr, 5, st->fq_bsp.mem));
        OCL_CHECK(set_arg(kr, 6, st->fq_acw.mem));
        OCL_CHECK(set_arg(kr, 7, st->fq_bcw.mem));
        OCL_CHECK(set_arg(kr, 8, st->fq_pairs.mem));
        OCL_CHECK(set_arg(kr, 9, aperm));
        OCL_CHECK(set_arg(kr, 10, st->fq_bperm.mem));
        OCL_CHECK(set_arg(kr, 11, cl_uint(n)));
        OCL_CHECK(set_arg(kr, 12, st->fq_cells.mem));
    }
    if(std::getenv("CP_FQ_COVERAGE")){
        // Share of (row tile, column tile, K32 group) triples the certificates clear.
        const uint32_t t = fq_tile(st);
        std::vector<uint32_t> ca(size_t(m / t) * st->fq_cw), cb(size_t(n / t) * st->fq_cw);
        if(ctx.read_buffer(st->fq_acw.mem, ca.data(), ca.size() * 4) && ctx.read_buffer(st->fq_bcw.mem, cb.data(), cb.size() * 4)){
            uint64_t bits = 0;
            for(size_t w = 0; w < st->fq_cw; ++w)
                for(size_t i = 0; i < m / t; ++i)
                    for(size_t j = 0; j < n / t; ++j){
                        uint32_t x = ca[i * st->fq_cw + w] & cb[j * st->fq_cw + w];
                        for(; x; x &= x - 1) ++bits;
                    }
            std::fprintf(stderr, "[fp8-ocl] fixq certified tile-groups %.2f%%\n",
                         100.0 * double(bits) / (double(m / t) * (n / t) * (k / 32)));
        }
    }
    if(timing){
        OCL_CHECK(clFinish(ctx.queue));
        t0 = std::chrono::steady_clock::now();
    }
    // One subgroup per 16 x 16 cell tile; four row tiles per work-group when they
    // divide m. Column slices of CP_FQ_SLICE (default 4096) keep B's planes in L2.
    // Portable form: 2048-column slices (RX 6700 XT at 2048 x 131072: 2.31 TMAC/s per
    // attempt; 4096 -1%, one launch over all columns -25%) and 64 x 1 work-groups, so
    // the A rows of a work-group are uniform.
    size_t slice = st->fq_port ? 2048 : 4096;
    if(const char* e = std::getenv("CP_FQ_SLICE")) slice = size_t(std::strtoull(e, nullptr, 0));
    if(!slice || slice > n || slice % 16) slice = n;
    for(size_t c0 = 0; c0 < n; c0 += slice){
        const uint32_t t = fq_tile(st);
        const size_t cols = std::min<size_t>(slice, n - c0);
        size_t lx = st->fq_port && cols % 64 == 0 ? 64 : 16, ly = !st->fq_port && (rows / t) % 4 == 0 ? 4 : 1;
        if(const char* e = std::getenv("CP_FQ_LX")) lx = size_t(std::strtoull(e, nullptr, 0));
        if(const char* e = std::getenv("CP_FQ_LY")) ly = st->fq_port ? 1 : size_t(std::strtoull(e, nullptr, 0));
        // A band's packed rows are the contiguous row tiles [row0 / t, (row0 + rows) / t).
        const size_t offset[2] = {c0, row0 / t}, global[2] = {std::min<size_t>(slice, n - c0), rows / t},
                     local[2] = {lx, ly};
        OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, offset, global, local, 0, nullptr, nullptr));
    }
    if(timing){
        OCL_CHECK(clFinish(ctx.queue));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[fp8-ocl] fixq gemm %.3f ms, %.3f TMAC/s\n", s * 1e3, double(rows) * n * k / s / 1e12);
    }
    st->fq_res_cells = true;
    st->fq_cells_row0 = row0;
    return CP_FP8_CUDA_OK;
}

// Logs the scan path once per change: the engine line printed at start-up names
// the device's best engine, but the matrix shape decides what actually runs.
void fq_log_path(DeviceState* st, uint32_t m, uint32_t n, const std::string& path)
{
    std::string line = std::to_string(m) + " x " + std::to_string(n) + ": " + path;
    if(line == st->fq_logged) return;
    std::printf("[fp8-ocl] %s\n", line.c_str());
    std::fflush(stdout);
    st->fq_logged = std::move(line);
}

// resident: scan the operands left on the device by cp_fp8_ocl_prepare (a and
// bt are ignored); the caller holds g_mutex and has checked the generation.
int scan_impl(int device, const uint8_t* a, const uint8_t* bt,
              uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
              const uint8_t key[32], const uint8_t target_le[32],
              uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
              uint32_t capacity, uint32_t* found, uint32_t* cells_out, char* error, size_t error_size,
              bool resident = false)
{
    if(found) *found = 0;
    if(error && error_size) error[0] = '\0';
    if(device < 0 || !found || (!resident && (!a || !bt)) || !key || !target_le || (capacity && !hits))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid OpenCL scan device or buffer");
    const uint64_t cells = uint64_t(h) * w;
    if(h < 4 || w < 16 || cells < 256 || cells > kMaxTileCells || cells % 16 ||
       m < h || n < w || k < 1024 || k > 65536 || k % 32)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 matrix or lottery tile dimensions");
    const uint64_t tiles = uint64_t(m / h) * (n / w);
    if(first_tile > tiles || tile_count > tiles - first_tile || tile_count > UINT32_MAX)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "scan range exceeds the matrix or per-call tile limit");
    if(g_variant > 2)
        return fail(error, error_size, CP_FP8_CUDA_UNSUPPORTED, "unknown FP8 OpenCL kernel variant %d", g_variant);
    const uint32_t slots = capacity < tile_count ? capacity : uint32_t(tile_count);

    std::unique_lock<std::mutex> lock(g_mutex, std::defer_lock);
    if(!resident) lock.lock();
    DeviceState* st = device_state(device, h, w, error, error_size);
    if(!st) return CP_FP8_CUDA_ERROR;
    if(!tile_count) return CP_FP8_CUDA_OK;  // an empty scan still validates the device
    const bool xmx_ok = st->xscan && m % 8 == 0;
    if(g_variant == 1 && !xmx_ok)
        return fail(error, error_size, CP_FP8_CUDA_UNSUPPORTED,
                    "XMX FP8 path needs Intel DPAS, m %% 8 == 0, h in {4, 8, 16} and w %% subgroup == 0");
    const bool fq_ok = fq_eligible(st, m, n, k) && !std::getenv("CP_FP8_NO_FIXQ");
    if(g_variant == 2 && !fq_ok)
        return fail(error, error_size, CP_FP8_CUDA_UNSUPPORTED,
                    "fixq FP8 path needs Xe2 SIMD16 DPAS or a dot4 form, m %% 16 == 0, n %% 16 == 0, k %% 1024 == 0 and an m x n cell buffer");
    const bool use_fq = g_variant == 2 || (g_variant < 0 && fq_ok);
    const bool use_xmx = !use_fq && (g_variant == 1 || (g_variant < 0 && xmx_ok));
    if(cells_out && !use_xmx && !use_fq)
        return fail(error, error_size, CP_FP8_CUDA_UNSUPPORTED, "cell dump needs the XMX path");
    const OpenClContext& ctx = st->ctx;
    const size_t a_size = size_t(m) * k, bt_size = size_t(n) * k;
    const cl_uint tile_cols = n / w;
    const size_t dbg_size = cells_out ? size_t(m) * tile_cols * w * 4 : 4;
    if((!resident && (!st->a.ensure(ctx, a_size, CL_MEM_READ_ONLY) || !st->bt.ensure(ctx, bt_size, CL_MEM_READ_ONLY))) ||
       !st->key.ensure(ctx, 32, CL_MEM_READ_ONLY) || !st->target.ensure(ctx, 32, CL_MEM_READ_ONLY) ||
       !st->found.ensure(ctx, 4, CL_MEM_READ_WRITE) || !st->dbg.ensure(ctx, dbg_size, CL_MEM_READ_WRITE) ||
       !st->hits.ensure(ctx, size_t(slots ? slots : 1) * sizeof(CpFp8CudaHit), CL_MEM_READ_WRITE))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 buffer allocation failed");
    const uint32_t zero = 0;
    if((!resident && (!ctx.write_buffer(st->a.mem, a, a_size) || !ctx.write_buffer(st->bt.mem, bt, bt_size))) ||
       !ctx.write_buffer(st->key.mem, key, 32) || !ctx.write_buffer(st->target.mem, target_le, 32) ||
       !ctx.write_buffer(st->found.mem, &zero, 4))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 upload failed");
    const cl_mem a_mem = resident ? st->ra.mem : st->a.mem, bt_mem = resident ? st->rbt.mem : st->bt.mem;
    if(!resident){
        ++st->gen;
        st->res_a_planes = st->res_b_planes = false;
        st->fq_res_a = st->fq_res_b = st->fq_res_cells = false;
    }

    const cl_uint kk = k, cap = slots;
    if(use_fq){
        // Row bands when one m x n cell buffer does not fit (fq_band_rows): compute
        // each band of the requested tiles' rows, then hash its tiles.
        const uint32_t band = st->fq_band = fq_band_rows(st, m, n);
        const std::string engine = st->fq_port ? std::string("fixed-scale portable dot4 GEMM") :
                                   st->fq_dp4a ? "fixed-scale dp4a GEMM" : "fixed-scale XMX GEMM";
        fq_log_path(st, m, n, band < m
            ? engine + " in " + std::to_string((m + band - 1) / band) + " row bands of " +
                  std::to_string(band) + " rows" +
                  (uint64_t(m) * n * 4 > st->max_alloc ? " (all cells exceed one allocation)" : " (CP_FQ_BAND)")
            : engine);
        const bool per_item = st->fq_pcol || (st->hash_cells_wi && (band < m || !std::getenv("CP_FQ_HASH_WG")));
        if(st->fq_pcol && !st->hash_cells_pc)
            return fail(error, error_size, CP_FP8_CUDA_ERROR, "fixq packed-column hash kernel missing");
        if(band < m && (!per_item || cells_out))
            return fail(error, error_size, CP_FP8_CUDA_UNSUPPORTED, "fixq row bands need a per-tile hash kernel and no cell dump");
        const bool timing = std::getenv("CP_FP8_TIMING") != nullptr;
        const uint64_t band_tiles = uint64_t(band / h) * tile_cols, last_tile = first_tile + tile_count;
        for(uint64_t t0 = first_tile; t0 < last_tile && per_item;){
            const uint64_t b = t0 / band_tiles, t1 = std::min(last_tile, (b + 1) * band_tiles);
            const uint32_t row0 = uint32_t(b * band), count = uint32_t(t1 - t0);
            int rc = fq_compute(st, a_mem, bt_mem, m, n, k, row0, error, error_size);
            if(rc != CP_FP8_CUDA_OK) return rc;
            const auto start = std::chrono::steady_clock::now();
            // One work-item per tile.
            cl_kernel kr = st->fq_pcol ? st->hash_cells_pc : st->hash_cells_wi;
            cl_uint a = 0;
            OCL_CHECK(set_arg(kr, a++, st->fq_cells.mem));
            if(st->fq_pcol) OCL_CHECK(set_arg(kr, a++, st->fq_binv.mem));
            OCL_CHECK(set_arg(kr, a++, cl_uint(n)));
            OCL_CHECK(set_arg(kr, a++, tile_cols));
            OCL_CHECK(set_arg(kr, a++, cl_ulong(t0)));
            OCL_CHECK(set_arg(kr, a++, cl_uint(count)));
            OCL_CHECK(set_arg(kr, a++, st->key.mem));
            OCL_CHECK(set_arg(kr, a++, st->target.mem));
            OCL_CHECK(set_arg(kr, a++, st->hits.mem));
            OCL_CHECK(set_arg(kr, a++, cap));
            OCL_CHECK(set_arg(kr, a++, st->found.mem));
            OCL_CHECK(set_arg(kr, a++, cl_uint(row0)));
            // Packed columns: one work-group per B order window (256 tiles of
            // 16 columns) keeps each gathered line in one Xe core's L1.
            size_t local = st->fq_pcol ? 256 : 64;
            if(const char* e = std::getenv("CP_FQ_HASH_LOCAL")) local = size_t(std::strtoull(e, nullptr, 0));
            const size_t global = size_t((count + local - 1) / local * local);
            OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 1, nullptr, &global, &local, 0, nullptr, nullptr));
            if(timing){
                OCL_CHECK(clFinish(ctx.queue));
                std::fprintf(stderr, "[fp8-ocl] fixq hash %.3f ms\n",
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e3);
            }
            t0 = t1;
        }
        if(!per_item){
            int rc = fq_compute(st, a_mem, bt_mem, m, n, k, 0, error, error_size);
            if(rc != CP_FP8_CUDA_OK) return rc;
        }
        const auto t0 = std::chrono::steady_clock::now();
        cl_kernel kr = st->hash_cells;
        OCL_CHECK(set_arg(kr, 0, st->fq_cells.mem));
        OCL_CHECK(set_arg(kr, 1, cl_uint(n)));
        OCL_CHECK(set_arg(kr, 2, tile_cols));
        OCL_CHECK(set_arg(kr, 4, st->key.mem));
        OCL_CHECK(set_arg(kr, 5, st->target.mem));
        OCL_CHECK(set_arg(kr, 6, st->hits.mem));
        OCL_CHECK(set_arg(kr, 7, cap));
        OCL_CHECK(set_arg(kr, 8, st->found.mem));
        for(uint64_t offset = per_item ? tile_count : 0; offset < tile_count;){
            const uint64_t groups = std::min<uint64_t>(tile_count - offset, kGroupsPerLaunch);
            OCL_CHECK(set_arg(kr, 3, cl_ulong(first_tile + offset)));
            const size_t local = 64, global = size_t(groups) * local;
            OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 1, nullptr, &global, &local, 0, nullptr, nullptr));
            offset += groups;
        }
        if(timing && !per_item){
            OCL_CHECK(clFinish(ctx.queue));
            std::fprintf(stderr, "[fp8-ocl] fixq hash %.3f ms\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
        }
        if(cells_out){
            // Same layout as the XMX dump: m x (tile_cols * w).
            const size_t row_bytes = size_t(tile_cols) * w * 4;
            if(st->fq_pcol){
                std::vector<uint32_t> row(n);
                for(uint32_t r = 0; r < m; ++r){
                    if(!ctx.read_buffer(st->fq_cells.mem, row.data(), size_t(n) * 4, size_t(r) * n * 4))
                        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 cell readback failed");
                    uint32_t* dst = cells_out + size_t(r) * tile_cols * w;
                    for(size_t c = 0; c < size_t(tile_cols) * w; ++c) dst[c] = row[st->fq_binv_host[c]];
                }
            } else
            for(uint32_t r = 0; r < m; ++r)
                if(clEnqueueReadBuffer(ctx.queue, st->fq_cells.mem, CL_FALSE, size_t(r) * n * 4, row_bytes,
                                       reinterpret_cast<uint8_t*>(cells_out) + r * row_bytes, 0, nullptr, nullptr) != CL_SUCCESS)
                    return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 cell readback failed");
            cells_out = nullptr;  // filled; skip the XMX debug readback below
        }
    } else if(use_xmx){
        fq_log_path(st, m, n, g_variant == 1 ? "XMX tile kernel (selected)"
                              : "XMX tile kernel (the fixed-scale GEMM does not support this shape or device)");
        int rc = CP_FP8_CUDA_OK;
        if(!resident || !st->res_a_planes)
            rc = xmx_prep(st, a_mem, m, k, 0, st->a_planes, st->a_meta, &st->a_imeta, error, error_size);
        if(rc == CP_FP8_CUDA_OK && (!resident || !st->res_b_planes))
            rc = xmx_prep(st, bt_mem, n, k, 1, st->b_planes, st->b_meta, nullptr, error, error_size);
        if(rc != CP_FP8_CUDA_OK) return rc;
        if(resident) st->res_a_planes = st->res_b_planes = true;
        // A work-group covers one block of 8 (or kXmxWideRows) rows and one tile
        // column; tiles outside [first, last) are computed but not reported.
        // The 32-row variant (B reused across 4 row blocks) is still slower on Arc;
        // keep it behind CP_FP8_WIDE for experiments.
        const bool wide = m % kXmxWideRows == 0 && st->xscan_wide != st->xscan && std::getenv("CP_FP8_WIDE");
        const uint64_t per_wg = (wide ? kXmxWideRows : xmx_rows(h)) / h;
        const uint64_t first_rb = first_tile / tile_cols / per_wg;
        const uint64_t last_rb = (first_tile + tile_count - 1) / tile_cols / per_wg;
        const cl_ulong first = first_tile, last = first_tile + tile_count;
        cl_kernel kr = wide ? st->xscan_wide : st->xscan;
        OCL_CHECK(set_arg(kr, 0, a_mem));
        OCL_CHECK(set_arg(kr, 1, bt_mem));
        OCL_CHECK(set_arg(kr, 2, st->a_planes.mem));
        OCL_CHECK(set_arg(kr, 3, st->b_planes.mem));
        OCL_CHECK(set_arg(kr, 4, st->a_meta.mem));
        OCL_CHECK(set_arg(kr, 5, st->b_meta.mem));
        OCL_CHECK(set_arg(kr, 6, kk));
        OCL_CHECK(set_arg(kr, 7, tile_cols));
        OCL_CHECK(set_arg(kr, 9, first));
        OCL_CHECK(set_arg(kr, 10, last));
        OCL_CHECK(set_arg(kr, 11, st->key.mem));
        OCL_CHECK(set_arg(kr, 12, st->target.mem));
        OCL_CHECK(set_arg(kr, 13, st->hits.mem));
        OCL_CHECK(set_arg(kr, 14, cap));
        OCL_CHECK(set_arg(kr, 15, st->found.mem));
        OCL_CHECK(clSetKernelArg(kr, 16, sizeof(cl_mem), cells_out ? &st->dbg.mem : nullptr));
        OCL_CHECK(set_arg(kr, 17, st->a_imeta.mem));
        const bool timing = std::getenv("CP_FP8_TIMING") != nullptr;
        if(timing) OCL_CHECK(clFinish(ctx.queue));
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t rb_per_launch = std::max<uint64_t>(1, kGroupsPerLaunch / tile_cols);
        for(uint64_t rb = first_rb; rb <= last_rb; rb += rb_per_launch){
            const uint64_t nrb = std::min<uint64_t>(rb_per_launch, last_rb - rb + 1);
            OCL_CHECK(set_arg(kr, 8, cl_uint(rb)));
            const size_t local = w, global = size_t(nrb * tile_cols) * w;
            OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 1, nullptr, &global, &local, 0, nullptr, nullptr));
        }
        if(timing){
            OCL_CHECK(clFinish(ctx.queue));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[fp8-ocl] xmx scan kernel %.3f ms, %.3f TMAC/s\n", s * 1e3,
                         double(m) * tile_cols * w * k / s / 1e12);
        }
    } else {
        fq_log_path(st, m, n, "exact scalar replay kernel (no XMX path for this shape or device)");
        for(uint64_t offset = 0; offset < tile_count;){
            const uint64_t groups = std::min<uint64_t>(tile_count - offset, kGroupsPerLaunch);
            const cl_ulong first = first_tile + offset;
            cl_kernel kr = st->scan;
            OCL_CHECK(set_arg(kr, 0, a_mem));
            OCL_CHECK(set_arg(kr, 1, bt_mem));
            OCL_CHECK(set_arg(kr, 2, kk));
            OCL_CHECK(set_arg(kr, 3, tile_cols));
            OCL_CHECK(set_arg(kr, 4, first));
            OCL_CHECK(set_arg(kr, 5, st->key.mem));
            OCL_CHECK(set_arg(kr, 6, st->target.mem));
            OCL_CHECK(set_arg(kr, 7, st->hits.mem));
            OCL_CHECK(set_arg(kr, 8, cap));
            OCL_CHECK(set_arg(kr, 9, st->found.mem));
            const size_t global = size_t(groups) * kLocal, local = kLocal;
            OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 1, nullptr, &global, &local, 0, nullptr, nullptr));
            offset += groups;
        }
    }
    OCL_CHECK(clFinish(ctx.queue));
    uint32_t total = 0;
    if(!ctx.read_buffer(st->found.mem, &total, 4))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 readback failed");
    const uint32_t stored = total < slots ? total : slots;
    if(stored && !ctx.read_buffer(st->hits.mem, hits, size_t(stored) * sizeof(CpFp8CudaHit)))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 hit readback failed");
    if(cells_out && !ctx.read_buffer(st->dbg.mem, cells_out, dbg_size))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 cell readback failed");
    *found = total;
    return CP_FP8_CUDA_OK;
}

} // namespace

extern "C" void cp_fp8_ocl_set_variant(int variant) { g_variant = variant; }

extern "C" int cp_fp8_ocl_scan(int device, const uint8_t* a, const uint8_t* bt,
                               uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                               const uint8_t key[32], const uint8_t target_le[32],
                               uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                               uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    return scan_impl(device, a, bt, m, n, k, h, w, key, target_le, first_tile, tile_count, hits,
                     capacity, found, nullptr, error, error_size);
}

extern "C" int cp_fp8_ocl_scan_cells(int device, const uint8_t* a, const uint8_t* bt,
                                     uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                     uint32_t* cells, char* error, size_t error_size)
{
    uint8_t key[32]{}, target[32]{};
    uint32_t found = 0;
    const uint64_t tiles = uint64_t(m / h) * (n / w);
    return scan_impl(device, a, bt, m, n, k, h, w, key, target, 0, tiles, nullptr, 0, &found, cells,
                     error, error_size);
}

extern "C" int cp_fp8_ocl_cells(int device, const uint8_t* a, const uint8_t* bt, const uint32_t* carry,
                                uint32_t m, uint32_t n, uint32_t k, uint32_t* out,
                                char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(device < 0 || !a || !bt || !out || !m || !n || !k)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid OpenCL cell request");
    std::lock_guard<std::mutex> lock(g_mutex);
    DeviceState* st = device_state(device, 4, 128, error, error_size);
    if(!st) return CP_FP8_CUDA_ERROR;
    const OpenClContext& ctx = st->ctx;
    const size_t a_size = size_t(m) * k, bt_size = size_t(n) * k, c_size = size_t(m) * n * 4;
    if(!st->a.ensure(ctx, a_size, CL_MEM_READ_ONLY) || !st->bt.ensure(ctx, bt_size, CL_MEM_READ_ONLY) ||
       !st->carry.ensure(ctx, c_size, CL_MEM_READ_ONLY) || !st->out.ensure(ctx, c_size, CL_MEM_READ_WRITE))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 buffer allocation failed");
    if(!ctx.write_buffer(st->a.mem, a, a_size) || !ctx.write_buffer(st->bt.mem, bt, bt_size) ||
       (carry && !ctx.write_buffer(st->carry.mem, carry, c_size)))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 upload failed");
    const cl_uint kk = k, nn = n, use = carry ? 1u : 0u;
    cl_kernel kr = st->cells;
    OCL_CHECK(set_arg(kr, 0, st->a.mem));
    OCL_CHECK(set_arg(kr, 1, st->bt.mem));
    OCL_CHECK(set_arg(kr, 2, kk));
    OCL_CHECK(set_arg(kr, 3, nn));
    OCL_CHECK(set_arg(kr, 4, st->carry.mem));
    OCL_CHECK(set_arg(kr, 5, use));
    OCL_CHECK(set_arg(kr, 6, st->out.mem));
    const size_t global[2] = {(n + 15) / 16 * 16, m}, local[2] = {16, 1};
    OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, local, 0, nullptr, nullptr));
    OCL_CHECK(clFinish(ctx.queue));
    if(!ctx.read_buffer(st->out.mem, out, c_size))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 readback failed");
    return CP_FP8_CUDA_OK;
}

struct CpFp8OclPrepared {
    int device = 0;
    uint32_t m = 0, n = 0, k = 0, h = 16, w = 16;  // tile of the last scan (worker: 16x16)
    uint64_t gen = 0;
    bool ready = false, b_ready = false;
    uint8_t b_key[32]{};
    float beta = 0, signal = 0;  // signal: poshalf scale, +0 for zero signals
    uint8_t threshold = 0, exponent = 0;
};

namespace {

int noise_lines(DeviceState* st, const uint8_t key[32], uint32_t side, uint32_t factor, uint32_t count,
                Buffer& out, char* error, size_t error_size)
{
    const OpenClContext& ctx = st->ctx;
    if(!out.ensure(ctx, size_t(count) * 32, CL_MEM_READ_WRITE) || !st->line_key.ensure(ctx, 32, CL_MEM_READ_ONLY))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 noise allocation failed");
    // Blocking write: the key buffer is reused by the next call.
    OCL_CHECK(clEnqueueWriteBuffer(ctx.queue, st->line_key.mem, CL_TRUE, 0, 32, key, 0, nullptr, nullptr));
    cl_kernel kr = st->v4lines;
    OCL_CHECK(set_arg(kr, 0, st->line_key.mem));
    OCL_CHECK(set_arg(kr, 1, cl_uint(side)));
    OCL_CHECK(set_arg(kr, 2, cl_uint(factor)));
    OCL_CHECK(set_arg(kr, 3, cl_uint(count)));
    OCL_CHECK(set_arg(kr, 4, out.mem));
    const size_t global = (count + 63) / 64 * 64, local = 64;
    OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    OCL_CHECK(clFinish(ctx.queue));
    return CP_FP8_CUDA_OK;
}

// is_b: B rows carry the poshalf signal in the second half of K, A rows in the first.
int operand(DeviceState* st, const Buffer& e, const Buffer& f, uint32_t rows, uint32_t k,
            const CpFp8OclPrepared& p, bool is_b, Buffer& out, char* error, size_t error_size)
{
    const OpenClContext& ctx = st->ctx;
    if(!out.ensure(ctx, size_t(rows) * k, CL_MEM_READ_WRITE))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL FP8 operand allocation failed");
    cl_kernel kr = st->v4operand;
    OCL_CHECK(set_arg(kr, 0, e.mem));
    OCL_CHECK(set_arg(kr, 1, f.mem));
    OCL_CHECK(set_arg(kr, 2, cl_uint(rows)));
    OCL_CHECK(set_arg(kr, 3, cl_uint(k)));
    OCL_CHECK(set_arg(kr, 4, cl_float(p.beta)));
    OCL_CHECK(set_arg(kr, 5, cl_uint(p.threshold)));
    OCL_CHECK(set_arg(kr, 6, cl_uint(p.exponent)));
    OCL_CHECK(set_arg(kr, 7, cl_float(p.signal)));
    OCL_CHECK(set_arg(kr, 8, cl_uint(is_b)));
    OCL_CHECK(set_arg(kr, 9, out.mem));
    const size_t global[2] = {(k / 4 + 63) / 64 * 64, rows}, local[2] = {64, 1};
    OCL_CHECK(clEnqueueNDRangeKernel(ctx.queue, kr, 2, nullptr, global, local, 0, nullptr, nullptr));
    return CP_FP8_CUDA_OK;
}

} // namespace

extern "C" int cp_fp8_ocl_create(int device, CpFp8OclPrepared** out, char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(!out) return fail(error, error_size, CP_FP8_CUDA_ERROR, "missing OpenCL preparation output");
    *out = nullptr;
    if(device < 0) return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid OpenCL device %d", device);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if(!device_state(device, 16, 16, error, error_size)) return CP_FP8_CUDA_ERROR;
    }
    auto* p = new(std::nothrow) CpFp8OclPrepared;
    if(!p) return fail(error, error_size, CP_FP8_CUDA_ERROR, "allocating OpenCL preparation state");
    p->device = device;
    *out = p;
    return CP_FP8_CUDA_OK;
}

namespace {
// Zero signals (signal = +0) or complementary positive halves (signal_scale on
// A's first and B's second half of K), as cp_fp8_cuda_prepare[_poshalf].
int prepare_impl(CpFp8OclPrepared* p, const CpFp8PrepInput* input, float signal, bool poshalf,
                 uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    if(error && error_size) error[0] = '\0';
    if(!p) return fail(error, error_size, CP_FP8_CUDA_ERROR, "missing OpenCL preparation state");
    p->ready = false;
    if(!input || !m || !n || m >= (1u << 24) || n > (1u << 24) || k < 1024 || k > 65536 || k % 32)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 preparation shape");
    if(!(input->beta > 0 && std::isfinite(input->beta)) ||
       !(input->scaled_rms >= 4 && std::isfinite(input->scaled_rms)) ||
       input->strip_exp > 15 || input->strip_threshold > 126 ||
       (poshalf && !(signal > 0 && std::isfinite(signal))))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "invalid V4 quantization constants");
    if(!poshalf) signal = 0.0f;
    std::lock_guard<std::mutex> lock(g_mutex);
    DeviceState* st = device_state(p->device, p->h, p->w, error, error_size);
    if(!st) return CP_FP8_CUDA_ERROR;
    const bool reuse_b = p->b_ready && p->gen == st->gen && p->n == n && p->k == k &&
                         !memcmp(p->b_key, input->b_line_key, 32) && p->beta == input->beta &&
                         p->threshold == input->strip_threshold && p->exponent == input->strip_exp &&
                         p->signal == signal;
    p->beta = input->beta;
    p->signal = signal;
    p->threshold = input->strip_threshold;
    p->exponent = input->strip_exp;
    int rc = CP_FP8_CUDA_OK;
    if(!reuse_b){
        p->b_ready = false;
        st->res_b_planes = false;
        st->fq_res_b = false;
        if((rc = noise_lines(st, input->b_line_key, 1, 0, n, st->e_b, error, error_size)) ||
           (rc = noise_lines(st, input->b_line_key, 1, 1, k, st->f_b, error, error_size)) ||
           (rc = noise_lines(st, input->b_line_key, 0, 1, k, st->f_a, error, error_size)) ||
           (rc = operand(st, st->e_b, st->f_b, n, k, *p, true, st->rbt, error, error_size)))
            return rc;
        p->n = n;
        p->k = k;
        memcpy(p->b_key, input->b_line_key, 32);
    }
    st->res_a_planes = false;
    st->fq_res_a = false;
    if((rc = noise_lines(st, input->a_line_key, 0, 0, m, st->e_a, error, error_size)) ||
       (rc = operand(st, st->e_a, st->f_a, m, k, *p, false, st->ra, error, error_size)))
        return rc;
    OCL_CHECK(clFinish(st->ctx.queue));
    p->m = m;
    p->gen = st->gen;
    p->b_ready = p->ready = true;
    return CP_FP8_CUDA_OK;
}
} // namespace

extern "C" int cp_fp8_ocl_prepare(CpFp8OclPrepared* p, const CpFp8PrepInput* input,
                                  uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_impl(p, input, 0.0f, false, m, n, k, error, error_size);
}

extern "C" int cp_fp8_ocl_prepare_poshalf(CpFp8OclPrepared* p, const CpFp8HalfPrepInput* input,
                                          uint32_t m, uint32_t n, uint32_t k, char* error, size_t error_size)
{
    return prepare_impl(p, input ? &input->base : nullptr, input ? input->signal_scale : 0.0f, true,
                        m, n, k, error, error_size);
}

extern "C" int cp_fp8_ocl_scan_prepared(CpFp8OclPrepared* p, uint32_t h, uint32_t w,
                                        const uint8_t key[32], const uint8_t target_le[32],
                                        uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                                        uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    if(found) *found = 0;
    if(error && error_size) error[0] = '\0';
    if(!p || !p->ready) return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL operands have not been prepared");
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_devices.find(p->device);
    if(it == g_devices.end() || it->second->gen != p->gen){
        p->ready = p->b_ready = false;
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL resident operands were replaced; prepare again");
    }
    p->h = h;
    p->w = w;
    return scan_impl(p->device, nullptr, nullptr, p->m, p->n, p->k, h, w, key, target_le, first_tile, tile_count,
                     hits, capacity, found, nullptr, error, error_size, true);
}

extern "C" void cp_fp8_ocl_destroy(CpFp8OclPrepared* p) { delete p; }

extern "C" const char* cp_fp8_ocl_engine(int device)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_devices.find(device);
    if(it == g_devices.end() || !it->second) return "OpenCL exact FP8 emulation";
    if(g_variant != 0 && g_variant != 1 && it->second->fq_port && it->second->hash_cells && !std::getenv("CP_FP8_NO_FIXQ"))
        return it->second->fq_amd ? "AMD dot4 fixed-scale exact GEMM with certificates (OpenCL)"
                                  : "Portable dot4 fixed-scale exact GEMM with certificates (OpenCL)";
    if(g_variant != 0 && g_variant != 1 && it->second->fq_dp4a && it->second->hash_cells && !std::getenv("CP_FP8_NO_FIXQ"))
        return "Intel dp4a fixed-scale exact GEMM with certificates (OpenCL, no XMX)";
    if(g_variant == 0 || !it->second->sg) return "OpenCL exact FP8 scalar replay (no XMX)";
    if(it->second->hash_cells && !std::getenv("CP_FP8_NO_FIXQ") && g_variant != 1){
        if(it->second->sg == 16) return "Intel XMX fixed-scale exact GEMM with certificates (OpenCL, SIMD16)";
        if(it->second->sg == 8 && it->second->split_dpas)
            return "Intel XMX fixed-scale exact GEMM with certificates (OpenCL, SIMD8 split DPAS; K=1024)";
    }
    return it->second->sg == 16 ? "Intel XMX integer emulation (OpenCL, SIMD16)"
                                : "Intel XMX integer emulation (OpenCL, SIMD8)";
}

extern "C" int cp_fp8_ocl_prepared_operands(CpFp8OclPrepared* p, uint8_t* a, uint8_t* bt, char* error, size_t error_size)
{
    if(error && error_size) error[0] = 0;
    if(!p || !p->ready || !a || !bt) return fail(error, error_size, CP_FP8_CUDA_ERROR, "no prepared operands");
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_devices.find(p->device);
    if(it == g_devices.end() || it->second->gen != p->gen)
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL resident operands were replaced");
    DeviceState* st = it->second.get();
    if(!st->ctx.read_buffer(st->ra.mem, a, size_t(p->m) * p->k) || !st->ctx.read_buffer(st->rbt.mem, bt, size_t(p->n) * p->k))
        return fail(error, error_size, CP_FP8_CUDA_ERROR, "OpenCL operand readback failed");
    return CP_FP8_CUDA_OK;
}
