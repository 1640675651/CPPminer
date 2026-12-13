/* Picks a CUDA backend library (cp_cuda_backend.h), loads it on the first CUDA call, and forwards
 * the CUDA entry points to it.
 *
 * By default (auto) the libraries next to the executable are tried newest CUDA major first, and one
 * is passed over when the driver is older than its major (a CUDA 13 build needs a CUDA 13 driver)
 * or when a selected GPU finds neither machine code for its architecture in it nor PTX the driver can
 * compile (CUDA 13 has no Pascal or Volta code). --cuda-runtime N, or CP_CUDA_RUNTIME=N, loads the
 * CUDA N library without these checks. */
#include "cp_state.h" /* first: cp_platform.h includes winsock2.h before windows.h */

#include "cp_cuda_arch.h"
#include "cp_cuda_backend.h"
#include "cp_cuda_loader.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define CP_CUDAAPI __stdcall
#else
#define CP_CUDAAPI
#endif

#if defined(_WIN32)
/* On Optimus laptops the driver reads this from the executable. The static CUDA runtime defines it,
 * but that now lives in the backend library. */
extern "C" __declspec(dllexport) int NvOptimusEnablementCuda = 1;
#endif

namespace {

/* ---- Libraries next to the executable ---- */

struct Library {
    int major = 0;    /* CUDA major version in the file name */
    std::string name; /* file name */
#if defined(_WIN32)
    std::wstring path;
#else
    std::string path;
#endif
};

#if defined(_WIN32)
const char* const kLibraryPattern = "cppminer_cudaN.dll";

std::string library_name(int major)
{
    return "cppminer_cuda" + std::to_string(major) + ".dll";
}

std::string error_text(DWORD code)
{
    char buf[512] = {};
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, code,
                             0, buf, (DWORD)sizeof(buf), NULL);
    while(n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == '.'))
        buf[--n] = '\0';
    return (n ? std::string(buf) + " " : std::string()) + "(error " + std::to_string(code) + ")";
}

std::wstring exe_dir(void)
{
    std::vector<wchar_t> buf(32768);
    const DWORD n = GetModuleFileNameW(NULL, buf.data(), (DWORD)buf.size());
    if(n == 0 || n >= buf.size()) return L".";
    const std::wstring path(buf.data(), n);
    const size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring(L".") : path.substr(0, slash);
}

std::vector<Library> find_libraries(void)
{
    std::vector<Library> out;
    const std::wstring dir = exe_dir();
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW((dir + L"\\cppminer_cuda*.dll").c_str(), &fd);
    if(find == INVALID_HANDLE_VALUE) return out;
    do {
        const wchar_t* p = fd.cFileName + wcslen(L"cppminer_cuda");
        int major = 0, digits = 0;
        for(; *p >= L'0' && *p <= L'9' && digits < 3; p++, digits++) major = major * 10 + (*p - L'0');
        if(digits == 0 || _wcsicmp(p, L".dll") != 0) continue;
        Library lib;
        lib.major = major;
        lib.path = dir + L"\\" + fd.cFileName;
        for(const wchar_t* c = fd.cFileName; *c; c++) lib.name += (char)*c; /* matched: ASCII */
        out.push_back(lib);
    } while(FindNextFileW(find, &fd));
    FindClose(find);
    return out;
}

void* library_open(const Library& lib, std::string* error)
{
    HMODULE h = LoadLibraryExW(lib.path.c_str(), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if(!h) *error = error_text(GetLastError());
    return (void*)h;
}

void* library_symbol(void* h, const char* name)
{
    return reinterpret_cast<void*>(GetProcAddress((HMODULE)h, name));
}

void library_close(void* h)
{
    FreeLibrary((HMODULE)h);
}
#else
const char* const kLibraryPattern = "libcppminer_cudaN.so";

std::string library_name(int major)
{
    return "libcppminer_cuda" + std::to_string(major) + ".so";
}

std::string exe_dir(void)
{
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if(n <= 0) return ".";
    buf[n] = '\0';
    const std::string path(buf);
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

std::vector<Library> find_libraries(void)
{
    std::vector<Library> out;
    const std::string dir = exe_dir();
    DIR* d = opendir(dir.c_str());
    if(!d) return out;
    const char* const prefix = "libcppminer_cuda";
    while(const dirent* e = readdir(d)){
        if(strncmp(e->d_name, prefix, strlen(prefix)) != 0) continue;
        const char* p = e->d_name + strlen(prefix);
        int major = 0, digits = 0;
        for(; *p >= '0' && *p <= '9' && digits < 3; p++, digits++) major = major * 10 + (*p - '0');
        if(digits == 0 || strcmp(p, ".so") != 0) continue;
        Library lib;
        lib.major = major;
        lib.name = e->d_name;
        lib.path = dir + "/" + e->d_name;
        out.push_back(lib);
    }
    closedir(d);
    return out;
}

void* library_open(const Library& lib, std::string* error)
{
    void* h = dlopen(lib.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if(!h){
        const char* e = dlerror();
        *error = e ? e : "dlopen failed";
    }
    return h;
}

void* library_symbol(void* h, const char* name)
{
    return dlsym(h, name);
}

void library_close(void* h)
{
    dlclose(h);
}
#endif

/* ---- Driver and GPUs ---- */

struct Gpu {
    int cc; /* 10 * major + minor compute capability, e.g. 61, 86, 120 */
    std::string name;
    int multiprocessors;
};

struct Driver {
    int version = 0;         /* cuDriverGetVersion, e.g. 13010; 0 if unknown */
    bool gpus_known = false; /* gpus holds every GPU */
    std::vector<Gpu> gpus;
    std::string error;       /* why version or gpus is unknown */
};

std::string version_text(int v)
{
    return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10);
}

/* Asks the driver library directly: the CUDA runtime is inside the backend libraries. The driver
 * library stays loaded; the backend's runtime uses it next. */
Driver query_driver(void)
{
    Driver d;
#if defined(_WIN32)
    HMODULE h = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!h){
        d.error = "nvcuda.dll: " + error_text(GetLastError());
        return d;
    }
    auto symbol = [h](const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); };
#else
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if(!h){
        const char* e = dlerror();
        d.error = e ? e : "libcuda.so.1 not found";
        return d;
    }
    auto symbol = [h](const char* name) { return dlsym(h, name); };
#endif
    typedef int(CP_CUDAAPI * InitFn)(unsigned int);
    typedef int(CP_CUDAAPI * IntFn)(int*);
    typedef int(CP_CUDAAPI * DeviceGetFn)(int*, int);
    typedef int(CP_CUDAAPI * AttributeFn)(int*, int, int);
    typedef int(CP_CUDAAPI * NameFn)(char*, int, int);
    const InitFn cu_init = reinterpret_cast<InitFn>(symbol("cuInit"));
    const IntFn cu_driver_get_version = reinterpret_cast<IntFn>(symbol("cuDriverGetVersion"));
    const IntFn cu_device_get_count = reinterpret_cast<IntFn>(symbol("cuDeviceGetCount"));
    const DeviceGetFn cu_device_get = reinterpret_cast<DeviceGetFn>(symbol("cuDeviceGet"));
    const AttributeFn cu_device_get_attribute =
        reinterpret_cast<AttributeFn>(symbol("cuDeviceGetAttribute"));
    const NameFn cu_device_get_name = reinterpret_cast<NameFn>(symbol("cuDeviceGetName"));
    if(!cu_init || !cu_driver_get_version || !cu_device_get_count || !cu_device_get ||
       !cu_device_get_attribute || !cu_device_get_name){
        d.error = "the driver library lacks the CUDA driver API";
        return d;
    }
    if(cu_driver_get_version(&d.version) != 0) d.version = 0;
    const int rc = cu_init(0);
    if(rc == 100){ /* CUDA_ERROR_NO_DEVICE */
        d.gpus_known = true;
        return d;
    }
    int count = 0;
    if(rc != 0 || cu_device_get_count(&count) != 0){
        d.error = "cuInit failed (CUDA driver error " + std::to_string(rc) + ")";
        return d;
    }
    const int kMajor = 75, kMinor = 76; /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/_MINOR */
    for(int i = 0; i < count; i++){
        int dev = 0, major = 0, minor = 0;
        char name[256] = {};
        if(cu_device_get(&dev, i) != 0 || cu_device_get_attribute(&major, kMajor, dev) != 0 ||
           cu_device_get_attribute(&minor, kMinor, dev) != 0){
            d.error = "cannot query GPU " + std::to_string(i);
            d.gpus.clear();
            return d;
        }
        if(cu_device_get_name(name, (int)sizeof(name) - 1, dev) != 0)
            snprintf(name, sizeof(name), "GPU %d", i);
        int sms = 0;
        cu_device_get_attribute(&sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dev);
        d.gpus.push_back(Gpu{10 * major + minor, name, sms});
    }
    d.gpus_known = true;
    return d;
}

/* ---- The loaded library ---- */

const Driver& driver_info()
{
    static const Driver info = query_driver();
    return info;
}

/* -1: not set, CP_CUDA_RUNTIME decides; 0: auto; N: CUDA N. */
int g_runtime = -1;
std::vector<int> g_devices; /* Empty for --list-devices; otherwise the ordinals the run uses. */
/* cp_cutlass_set_tb before the library was loaded; applied once it is. */
const int kNoTb = -100;
int g_pending_tb = kNoTb;

std::once_flag g_load_once;
std::atomic<const CpCudaBackendApi*> g_api{nullptr};

CpCudaHostApi host_api(void)
{
    CpCudaHostApi h = {};
    h.abi = CP_CUDA_BACKEND_ABI;
    h.size = (uint32_t)sizeof(CpCudaHostApi);
    h.cutlass_fused = &g_cutlass_fused;
    h.verbose = &g_verbose;
    h.m_active = &g_m_active;
    h.n_active = &g_n_active;
    h.seed_label_a = PEARL_SEED_LABEL_A;
    h.api_add_device = &cp_api_add_device;
    h.job_should_cancel = &cp_job_should_cancel;
    h.pool_conn_lost = &cp_pool_conn_lost;
    h.now_sec = &cp_now_sec;
    h.random_u64 = &cp_random_u64;
    h.log_attempt_timing = &cp_log_attempt_timing;
    h.scale_jackpot_target = &cp_scale_jackpot_target;
    h.jackpot_scale_factor = &cp_jackpot_scale_factor;
    h.pp_num_row_parts = &cp_pp_num_row_parts;
    h.pp_num_col_parts = &cp_pp_num_col_parts;
    h.pp_num_row_periods = &cp_pp_num_row_periods;
    h.pp_num_col_periods = &cp_pp_num_col_periods;
    h.pp_macs_per_hash_tile = &cp_pp_macs_per_hash_tile;
    h.pp_mac_rate_from_tiles = &cp_pp_mac_rate_from_tiles;
    h.pp_fmt_mac_rate = &cp_pp_fmt_mac_rate;
    h.commitment_seeds = &pearl_commitment_seeds;
    h.derive_noise_seeds = &pearl_derive_noise_seeds;
    h.b_noise_seed_from_bt = &pearl_b_noise_seed_from_bt;
    h.b_noise_seed_from_root = &pearl_b_noise_seed_from_root;
    h.a_noise_seed_from_hash = &pearl_a_noise_seed_from_hash;
    h.keyed_matrix_digest = &pearl_keyed_matrix_digest;
    h.keyed_digest_int8 = &pearl_keyed_digest_int8;
    h.get_random_hash = &pearl_get_random_hash;
    h.build_perm_pairs_a = &pearl_build_perm_pairs_a;
    h.fuse_noise_row_a = &pearl_fuse_noise_row_a;
    h.proof_witness_blocks = &cp_proof_witness_blocks;
    return h;
}

// Automatic FP8 selection may try CUDA and then choose another backend. Keep the
// loader diagnostics until a caller actually selects CUDA, including failed loads.
struct LoadLog {
    struct Entry { FILE* stream; std::string text; };
    std::vector<Entry> entries;

    template<typename... Args>
    void add(FILE* stream, const char* format, Args... args)
    {
        const int size = snprintf(nullptr, 0, format, args...);
        if(size < 0) return;
        std::string text(size_t(size) + 1, '\0');
        snprintf(&text[0], text.size(), format, args...);
        entries.push_back({stream, std::move(text)});
    }

    void report()
    {
        for(const Entry& entry : entries){
            fputs(entry.text.c_str(), entry.stream);
            fflush(entry.stream);
        }
        entries.clear();
    }
};

int runtime_choice(LoadLog& log)
{
    if(g_runtime >= 0) return g_runtime;
    const char* env = getenv("CP_CUDA_RUNTIME");
    if(!env || !env[0]) return 0;
    const int v = cp_cuda_runtime_parse(env);
    if(v < 0){
        log.add(stderr, "[cuda] CP_CUDA_RUNTIME=%s invalid (auto, 12, 13, ...), using auto\n", env);
        return 0;
    }
    return v;
}

enum class Fp8Path { none, native, integer };

bool integer_default(int cc) { return cc == 75 || (cc >= 80 && cc < 89); }

/* Index of the first GPU the library has no code for, -1 if none (or the GPUs are unknown). */
int uncovered_gpu(const CpCudaBackendApi* api, const Driver& drv, Fp8Path path)
{
    if(!drv.gpus_known) return -1;
    return cp_cuda_first_uncovered_gpu((int)drv.gpus.size(), g_devices.data(), (int)g_devices.size(),
        [&](int dev){
            const int cc = drv.gpus[(size_t)dev].cc;
            // The FP8 image is always native sm_120a, including when the other
            // kernels were built PTX-only and need a newer driver to JIT them.
            if(path == Fp8Path::native) return cc == 120;
            return cp_cuda_build_runs_on(api->sass_archs, api->ptx_archs, api->cudart_version,
                                         drv.version, cc, path == Fp8Path::integer ? 75 : 0);
        });
}

std::string gpu_text(const Driver& drv, int i)
{
    const Gpu& g = drv.gpus[(size_t)i];
    return "GPU " + std::to_string(i) + " (" + g.name + ", sm_" + std::to_string(g.cc) + ")";
}

void load(Fp8Path path, LoadLog& log)
{
    const bool need_fp8 = path != Fp8Path::none;
    const Driver& drv = driver_info();
    if(drv.gpus_known){
        if(need_fp8 && drv.gpus.empty()){
            log.add(stderr, "[fp8] No visible NVIDIA CUDA devices. pearl_fp8 requires a supported NVIDIA tensor-core device.\n");
            return;
        }
        for(int dev : g_devices){
            if(dev < 0 || size_t(dev) >= drv.gpus.size()){
                log.add(stderr, "[cuda] selected GPU %d is unavailable (%zu visible devices)\n",
                        dev, drv.gpus.size());
                return;
            }
            if((path == Fp8Path::native && drv.gpus[dev].cc != 120) ||
               (path == Fp8Path::integer && drv.gpus[dev].cc < 75)){
                log.add(stderr, "[fp8] %s cannot run pearl_fp8. Supported automatic paths are RTX 20/30 integer emulation and native SM120a on RTX 50.\n",
                        gpu_text(drv, dev).c_str());
                for(size_t i = 0; i < drv.gpus.size(); ++i){
                    if(drv.gpus[i].cc == 120 || integer_default(drv.gpus[i].cc)){
                        log.add(stderr, "[fp8] Select %s with --devices %zu.\n", drv.gpus[i].name.c_str(), i);
                        break;
                    }
                }
                return;
            }
        }
    }
    static const CpCudaHostApi host = host_api();
    const int choice = runtime_choice(log);
    std::vector<Library> libs = find_libraries();
    std::sort(libs.begin(), libs.end(),
              [](const Library& a, const Library& b) { return a.major > b.major; });
    if(libs.empty()){
        log.add(stderr, "[cuda] no CUDA backend library (%s) next to the executable\n",
                kLibraryPattern);
        return;
    }

    if(drv.version > 0)
        log.add(stdout, "[cuda] driver supports CUDA %s\n", version_text(drv.version).c_str());
    else
        log.add(stdout, "[cuda] driver version unknown: %s\n", drv.error.c_str());
    if(drv.version > 0 && !drv.gpus_known)
        log.add(stdout, "[cuda] GPU architectures unknown: %s\n", drv.error.c_str());

    bool found = false;
    for(const Library& lib : libs){
        if(choice > 0 && lib.major != choice) continue;
        found = true;
        const bool forced = choice > 0;
        const bool old_driver = !cp_cuda_driver_supports_runtime(drv.version, lib.major);
        if(old_driver && !forced){
            log.add(stdout, "[cuda] %s not used: it needs a CUDA %d driver\n", lib.name.c_str(), lib.major);
            continue;
        }
        std::string error;
        void* h = library_open(lib, &error);
        if(!h){
            log.add(stderr, "[cuda] %s cannot be loaded: %s\n", lib.name.c_str(), error.c_str());
            continue;
        }
        const CpCudaBackendOpenFn open =
            reinterpret_cast<CpCudaBackendOpenFn>(library_symbol(h, CP_CUDA_BACKEND_OPEN));
        const CpCudaBackendApi* api = open ? open(&host) : nullptr;
        if(!api || api->abi != CP_CUDA_BACKEND_ABI || api->size != sizeof(CpCudaBackendApi)){
            log.add(stderr, "[cuda] %s not used: expected CPPminer CUDA plugin ABI %d; use the plugin shipped with this executable\n",
                    lib.name.c_str(), CP_CUDA_BACKEND_ABI);
            library_close(h);
            continue;
        }
        if((path == Fp8Path::native && !api->fp8_scan) || (path == Fp8Path::integer && !api->fp8_integer)){
            log.add(stderr, "[cuda] %s not used: no requested FP8 engine\n", lib.name.c_str());
            library_close(h);
            continue;
        }
        const int gpu = uncovered_gpu(api, drv, path);
        if(gpu >= 0 && !forced){
            log.add(stdout, "[cuda] %s not used: no %scode for %s\n", lib.name.c_str(),
                   need_fp8 ? "FP8 " : "", gpu_text(drv, gpu).c_str());
            library_close(h);
            continue;
        }
        if(old_driver)
            log.add(stderr, "[cuda] warning: %s needs a CUDA %d driver\n", lib.name.c_str(),
                    lib.major);
        if(gpu >= 0)
            log.add(stderr, "[cuda] warning: %s has no code for %s\n", lib.name.c_str(),
                    gpu_text(drv, gpu).c_str());
        log.add(stdout, "[cuda] backend: %s (CUDA %s)\n", lib.name.c_str(),
               version_text(api->cudart_version).c_str());
        if(g_pending_tb != kNoTb) api->cutlass_set_tb(g_pending_tb);
        g_api.store(api);
        return;
    }
    if(choice > 0)
        log.add(stderr, found ? "[cuda] --cuda-runtime %d: %s cannot be used\n"
                              : "[cuda] --cuda-runtime %d: no %s next to the executable\n",
                choice, library_name(choice).c_str());
    else
        log.add(stderr, "[cuda] no CUDA backend library fits this driver and these GPUs\n");
}

/* The library, loaded on the first call; nullptr if none could be (the reason is printed). */
const CpCudaBackendApi* backend(Fp8Path path = Fp8Path::none, bool quiet = false)
{
    static LoadLog log;
    static std::once_flag report_once;
    std::call_once(g_load_once, [&] { load(path, log); });
    if(!quiet) std::call_once(report_once, [&] { log.report(); });
    return g_api.load();
}

/* The library if one is loaded; never loads one. */
const CpCudaBackendApi* loaded(void)
{
    return g_api.load();
}

/* For calls that cannot report failure: mining without the backend is not possible. */
const CpCudaBackendApi* required(const char* what)
{
    const CpCudaBackendApi* api = backend();
    if(!api){
        fprintf(stderr, "[cuda] %s: no usable CUDA backend library\n", what);
        exit(1);
    }
    return api;
}

} /* namespace */

extern "C" {

int cp_cuda_runtime_parse(const char* s)
{
    if(!s) return -1;
    if(!strcmp(s, "auto")) return 0;
    char* end = nullptr;
    const long v = strtol(s, &end, 10);
    if(end == s || *end != '\0' || v < 1 || v > 99) return -1;
    return (int)v;
}

void cp_cuda_set_runtime(int major)
{
    if(loaded())
        fprintf(stderr, "[cuda] --cuda-runtime set after the CUDA backend was loaded; ignored\n");
    g_runtime = major;
}

void cp_cuda_set_devices(const int* devices, int ndev)
{
    g_devices.assign(devices, devices + ndev);
}

/* ---- cp_cuda_worker.h ---- */

void cp_cuda_worker_init(int* devices, int ndev)
{
    required("CUDA worker")->worker_init(devices, ndev);
}

void cp_cuda_worker_shutdown(void)
{
    if(const CpCudaBackendApi* api = loaded()) api->worker_shutdown();
}

void cp_cuda_worker_set_contiguous_tiles(int on)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_contiguous_tiles(on);
}

void cp_cuda_worker_set_period_gemm(int on)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_period_gemm(on);
}

void cp_cuda_worker_set_period_batch(int batch)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_period_batch(batch);
}

void cp_cuda_worker_set_row_period_batch(int batch)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_row_period_batch(batch);
}

void cp_cuda_worker_set_col_period_batch(int batch)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_col_period_batch(batch);
}

void cp_cuda_worker_set_step_major_ap(int on)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_step_major_ap(on);
}

void cp_cuda_worker_set_cutlass_fused(int on)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_cutlass_fused(on);
}

void cp_cuda_worker_set_cuda_mma(int mode)
{
    if(const CpCudaBackendApi* api = backend()) api->worker_set_cuda_mma(mode);
}

void cp_cuda_worker_begin_job(const uint8_t job_key[32], int m, int n, uint32_t cert_version)
{
    required("CUDA worker")->worker_begin_job(job_key, m, n, cert_version);
}

int cp_cuda_worker_handles_matrix_prep(void)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->worker_handles_matrix_prep() : 0;
}

int cp_cuda_worker_mine_attempt(const uint8_t* ab_seed, int ab_seed_len, const uint8_t job_key[32],
                                const uint32_t pool_tgt[8], int m, int n, int cpu_matrices,
                                const int8_t* h_A_noisy, const int8_t* h_B_noisy,
                                const uint8_t* a_key, int8_t* h_A_sig, int8_t* h_Bt_sig,
                                int* out_t_rows, int* out_t_cols, uint64_t* out_tiles_scanned)
{
    return required("CUDA worker")
        ->worker_mine_attempt(ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
                              h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig, out_t_rows,
                              out_t_cols, out_tiles_scanned);
}

int cp_cuda_worker_fetch_share_signals(int8_t* h_A_sig, int8_t* h_Bt_sig)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->worker_fetch_share_signals(h_A_sig, h_Bt_sig) : -1;
}

int cp_cuda_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout,
                                       CpShareWitness** out)
{
    const CpCudaBackendApi* api = backend();
    if(!api){
        if(out) *out = NULL;
        return -1;
    }
    return api->worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
}

/* ---- cp_fp8_cuda.h ---- */

const CpFp8CudaOps* cp_cuda_fp8_ops(int device, bool force_integer, bool* integer, bool quiet)
{
    const auto& gpus = driver_info().gpus;
    *integer = force_integer || (device >= 0 && size_t(device) < gpus.size() && integer_default(gpus[device].cc));
    const CpCudaBackendApi* api = backend(*integer ? Fp8Path::integer : Fp8Path::native, quiet);
    if(!api) return nullptr;
    const auto* ops = *integer ? api->fp8_integer : api->fp8_prepared;
    if(!ops && !quiet) fprintf(stderr, "[fp8] CUDA plugin lacks the selected V4 worker. Use the plugin shipped with this executable.\n");
    return ops;
}

int cp_cuda_multiprocessors(int device)
{
    const auto& gpus = driver_info().gpus;
    return device >= 0 && size_t(device) < gpus.size() ? gpus[device].multiprocessors : 0;
}

int cp_cuda_auto_int8_mma(void)
{
    const char* packed = getenv("CP_CUDA_PACKED");
    const char* rowpoke = getenv("CP_CUDA_PREP_ROWPOKE");
    if((packed && !strcmp(packed, "0")) || (rowpoke && rowpoke[0] == '0') ||
       g_pending_tb != kNoTb || cp_cutlass_tb_parse(getenv("CP_CUDA_TB")) >= 0)
        return CP_CUTLASS_MMA_AUTO;

    const auto& gpus = driver_info().gpus;
    bool native = !g_devices.empty();
    for(int dev : g_devices){
        if(dev < 0 || size_t(dev) >= gpus.size() || gpus[dev].cc < 80)
            return CP_CUTLASS_MMA_AUTO;
        native = native && gpus[dev].cc == 120 && cp_gpu_onchip_8x20_supported(dev);
    }
    // The worker checks the portable kernel image and shared memory on every device
    // before allocating on-chip tables, and falls back to materialized operands as a group.
    return native ? CP_CUDA_MMA_ONCHIP_8X20 : CP_CUDA_MMA_ONCHIP;
}

void cp_cuda_int8_preferences(int device, int mma, int requested_m, int* rows, int* columns)
{
    const auto& gpus = driver_info().gpus;
    if(device < 0 || size_t(device) >= gpus.size()) return;
    const Gpu& gpu = gpus[device];
    if(gpu.cc != 120 || gpu.multiprocessors != 46 || gpu.name != "NVIDIA GeForce RTX 5070 Ti Laptop GPU")
        return;

    const bool onchip = mma == CP_CUDA_MMA_ONCHIP_8X20;
    const char* rowpoke = getenv("CP_CUDA_PREP_ROWPOKE");
    if(rowpoke && rowpoke[0] == '0') return;
    const char* packed = getenv("CP_CUDA_PACKED");
    if(!onchip && (mma != CP_CUTLASS_MMA_AUTO || g_pending_tb != kNoTb || getenv("CP_CUDA_TB") ||
                   (packed && !strcmp(packed, "0")))) return;

    *rows = 65536;
    const int preferred_n = onchip ? 163840 : 262144;
    // Keep the automatic width within the area budget if the user specifies a taller matrix.
    const int alignment = onchip ? CP_ONCHIP_8X20_CTA_N : 256;
    const long long available = CP_MATRIX_AREA_MAX / (requested_m ? requested_m : *rows);
    *columns = available >= preferred_n ? preferred_n : int(available / alignment) * alignment;
}

int cp_gpu_onchip_8x20_supported(int device)
{
    const CpCudaBackendApi* api = backend();
    return api && api->onchip_8x20_supported(device);
}

int cp_fp8_cuda_scan(int device, const uint8_t* a, const uint8_t* bt,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                     const uint8_t key[32], const uint8_t target_le[32],
                     uint64_t first_tile, uint64_t tile_count, CpFp8CudaHit* hits,
                     uint32_t capacity, uint32_t* found, char* error, size_t error_size)
{
    const CpCudaBackendApi* api = backend(Fp8Path::native);
    if(!api || !api->fp8_scan){
        if(found) *found = 0;
        if(error && error_size)
            snprintf(error, error_size, "%s", api ? "CUDA backend was built without the SM120a FP8 kernel"
                                                  : "no compatible CUDA backend library found");
        return CP_FP8_CUDA_UNSUPPORTED;
    }
    return api->fp8_scan(device, a, bt, m, n, k, h, w, key, target_le, first_tile,
                         tile_count, hits, capacity, found, error, error_size);
}

/* ---- cp_gpu.h ---- */

int cp_gpu_list_devices(void)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->gpu_list_devices() : 0;
}

int cp_gpu_proof_rows(int m)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->gpu_proof_rows(m) : m;
}

int cp_gpu_run_alignment_tests(int dev, int m, int n)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->gpu_run_alignment_tests(dev, m, n) : 1;
}

int cp_gpu_run_scan_profile(int dev, int m, int n, int warmup, int runs)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->gpu_run_scan_profile(dev, m, n, warmup, runs) : 1;
}

/* ---- cp_cutlass.h ---- */

/* --cuda-tb is parsed before any CUDA call: held until the library is loaded. */
void cp_cutlass_set_tb(int tb)
{
    if(const CpCudaBackendApi* api = loaded())
        api->cutlass_set_tb(tb);
    else
        g_pending_tb = tb;
}

/* ---- cp_qpow_cuda_worker.h ---- */

int cp_qpow_cuda_worker_init(const int* devices, int ndev)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->qpow_init(devices, ndev) : -1;
}

void cp_qpow_cuda_worker_shutdown(void)
{
    if(const CpCudaBackendApi* api = loaded()) api->qpow_shutdown();
}

int cp_qpow_cuda_worker_is_ready(void)
{
    const CpCudaBackendApi* api = loaded();
    return api ? api->qpow_is_ready() : 0;
}

void cp_qpow_cuda_worker_set_batch_size(uint32_t batch)
{
    if(const CpCudaBackendApi* api = backend()) api->qpow_set_batch_size(batch);
}

uint64_t cp_qpow_cuda_worker_batch_size(void)
{
    const CpCudaBackendApi* api = backend();
    return api ? api->qpow_batch_size() : 0;
}

int cp_qpow_cuda_worker_search(const uint8_t header[32], const uint8_t target_be[64],
                               const uint8_t start_be[64], uint8_t out_nonces_be[][64],
                               int max_shares, int* out_nshares, uint64_t* out_hashes)
{
    const CpCudaBackendApi* api = loaded();
    if(!api) return CP_QPOW_CUDA_ERROR;
    return api->qpow_search(header, target_be, start_be, out_nonces_be, max_shares, out_nshares,
                            out_hashes);
}

} /* extern "C" */
