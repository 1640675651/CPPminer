#include "cp_worker.h"
#include "cp_noise.h"
#include "cp_proof.h"
#include "cp_state.h"
#include "cp_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
#include "cp_cpu_worker.h"
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
#include "cp_cuda_worker.h"
#include "cp_gpu.h"
#include "cp_qpow_cuda_worker.h"
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
#include "cp_opencl_worker.h"
#include "cp_qpow_opencl_worker.h"
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
#include "cp_onednn_worker.h"
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
#include "cp_wgpu_worker.h"
#include "cp_pearl_wgpu_worker.h"
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
#include "cp_pearl_hexagon_worker.h"
#endif
#include "cp_proxy.h"
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
#include "cp_pearl_npu_worker.h"
#endif

static CpBackendId g_backend = CP_BACKEND_NONE;
/* 0 = pearl, 1 = quantus (matches CpAlgoId). */
static int g_algo = 0;

extern "C" void cp_worker_set_algo(int algo_id)
{
    g_algo = algo_id;
}

extern "C" int cp_worker_algo(void)
{
    return g_algo;
}

extern "C" int cp_worker_has_cpu(void)
{
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_cuda(void)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_opencl(void)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_onednn(void)
{
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_wgpu(void)
{
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_hexagon(void)
{
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_intel_npu(void)
{
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    return 1;
#else
    return 0;
#endif
}

extern "C" int cp_worker_has_proxy(void)
{
    return 1;
}

static CpBackendId default_backend(void)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    return CP_BACKEND_CUDA;
#elif defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    return CP_BACKEND_ONEDNN;
#elif defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    return CP_BACKEND_CPU;
#elif defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    return CP_BACKEND_OPENCL;
#elif defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    return CP_BACKEND_WGPU;
#elif defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    return CP_BACKEND_HEXAGON;
#elif defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    return CP_BACKEND_INTEL_NPU;
#else
    return CP_BACKEND_NONE;
#endif
}

extern "C" int cp_worker_select(CpBackendId id)
{
    if(id == CP_BACKEND_NONE) id = default_backend();
    switch(id){
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    case CP_BACKEND_CPU:
        g_backend = CP_BACKEND_CPU;
        return 0;
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA:
        g_backend = CP_BACKEND_CUDA;
        return 0;
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        g_backend = CP_BACKEND_OPENCL;
        return 0;
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        g_backend = CP_BACKEND_ONEDNN;
        return 0;
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        g_backend = CP_BACKEND_WGPU;
        return 0;
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        g_backend = CP_BACKEND_HEXAGON;
        return 0;
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        g_backend = CP_BACKEND_INTEL_NPU;
        return 0;
#endif
    case CP_BACKEND_PROXY:
        g_backend = CP_BACKEND_PROXY;
        return 0;
    default:
        fprintf(stderr, "[worker] backend %d not built into this binary\n", (int)id);
        return -1;
    }
}

extern "C" CpBackendId cp_worker_backend_id(void)
{
    if(g_backend == CP_BACKEND_NONE)
        g_backend = default_backend();
    return g_backend;
}

extern "C" const char* cp_worker_backend_name(void)
{
    switch(cp_worker_backend_id()){
    case CP_BACKEND_CPU: return "cpu";
    case CP_BACKEND_CUDA: return "cuda";
    case CP_BACKEND_OPENCL: return "opencl";
    case CP_BACKEND_ONEDNN: return "onednn";
    case CP_BACKEND_WGPU: return "wgpu";
    case CP_BACKEND_HEXAGON: return "hexagon";
    case CP_BACKEND_INTEL_NPU: return "intel_npu";
    case CP_BACKEND_PROXY: return "proxy";
    default: return "none";
    }
}

extern "C" void cp_worker_init(int* devices, int ndev)
{
    if(g_backend == CP_BACKEND_NONE)
        g_backend = default_backend();
    switch(g_backend){
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    case CP_BACKEND_CPU:
        (void)devices; (void)ndev;
        cp_cpu_worker_init();
        return;
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA:
        cp_cuda_worker_init(devices, ndev);
        return;
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        cp_opencl_worker_init(devices, ndev);
        return;
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        cp_onednn_worker_init(devices, ndev);
        return;
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            cp_pearl_wgpu_worker_init(devices, ndev);
        else
            cp_wgpu_worker_init(devices, ndev);
        return;
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        (void)devices; (void)ndev;
        cp_pearl_hexagon_worker_init();
        return;
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        cp_pearl_npu_worker_init(devices, ndev);
        return;
#endif
    case CP_BACKEND_PROXY:
        (void)devices; (void)ndev;
        cp_proxy_host_init();
        return;
    default:
        fprintf(stderr, "[worker] no backend available\n");
        break;
    }
}

extern "C" int cp_worker_is_ready(void)
{
    switch(cp_worker_backend_id()){
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        /* No device (driver crashed or missing) or another miner holds it: exit
         * instead of staying on the pool and failing every job. */
        return cp_opencl_worker_is_ready();
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        return cp_onednn_worker_is_ready();
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            return cp_pearl_wgpu_worker_is_ready();
        return cp_wgpu_worker_is_ready();
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        return cp_pearl_hexagon_worker_is_ready();
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        return cp_pearl_npu_worker_is_ready();
#endif
    case CP_BACKEND_PROXY:
        return cp_proxy_host_is_ready();
    default:
        return 1;
    }
}

extern "C" void cp_worker_set_ocl_platform(int platform_index)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_platform(platform_index);
#else
    (void)platform_index;
#endif
}

extern "C" void cp_worker_set_onednn_platform(int platform_index)
{
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    cp_onednn_worker_set_platform(platform_index);
#else
    (void)platform_index;
#endif
}

extern "C" void cp_worker_set_ocl_tile(int mr, int nr)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_tile(mr, nr);
#else
    (void)mr;
    (void)nr;
#endif
}

extern "C" void cp_worker_set_ocl_macro(int macro_m, int macro_n)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_macro(macro_m, macro_n);
#else
    (void)macro_m;
    (void)macro_n;
#endif
}

extern "C" void cp_worker_set_ocl_issue_mode(int mode)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_issue_mode(mode);
#else
    (void)mode;
#endif
}

extern "C" void cp_worker_set_ocl_issue_broadcast(int on)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_issue_broadcast(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_ocl_dot_policy(int policy)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_dot_policy(policy);
#else
    (void)policy;
#endif
}

extern "C" void cp_worker_set_ocl_cpm_type(int type)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_cpm_type(type);
#else
    (void)type;
#endif
}

extern "C" void cp_worker_set_ocl_lds(int on)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_use_lds(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_ocl_double_buff(int on)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_set_double_buffer(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_wgpu_lds(int mode)
{
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    cp_pearl_wgpu_worker_set_use_lds(mode);
#else
    (void)mode;
#endif
}

extern "C" void cp_worker_set_wgpu_tile(int mr, int nr)
{
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    cp_pearl_wgpu_worker_set_tile(mr, nr);
#else
    (void)mr;
    (void)nr;
#endif
}

extern "C" void cp_worker_set_wgpu_macro(int macro_m, int macro_n)
{
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    cp_pearl_wgpu_worker_set_macro(macro_m, macro_n);
#else
    (void)macro_m;
    (void)macro_n;
#endif
}

extern "C" void cp_worker_set_hexagon_launch(int row_macros, int col_macros)
{
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    cp_pearl_hexagon_worker_set_launch(row_macros, col_macros);
#else
    (void)row_macros;
    (void)col_macros;
#endif
}

extern "C" void cp_worker_set_intel_npu_launch(int row_macros, int col_macros)
{
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    cp_pearl_npu_worker_set_launch(row_macros, col_macros);
#else
    (void)row_macros;
    (void)col_macros;
#endif
}

extern "C" void cp_worker_intel_npu_launch_shape(int* rows, int* cols)
{
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    cp_pearl_npu_worker_launch_shape(rows, cols);
#else
    *rows = 0;
    *cols = 0;
#endif
}

extern "C" void cp_worker_set_intel_npu_fused_jackpot(int on)
{
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    cp_pearl_npu_worker_set_fused_jackpot(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_hexagon_fused_jackpot(int on)
{
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    cp_pearl_hexagon_worker_set_fused_jackpot(on);
#else
    (void)on;
#endif
}

extern "C" int cp_worker_configure_ocl(int device_index, int batch_request)
{
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    cp_opencl_worker_request_macro_batch(batch_request);
    cp_opencl_configure_tile_for_worker(device_index);
    return cp_opencl_worker_resolved_macro_batch();
#else
    (void)device_index;
    return batch_request;
#endif
}

extern "C" int cp_worker_list_devices(void)
{
    if(g_backend == CP_BACKEND_NONE)
        g_backend = default_backend();
    switch(g_backend){
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        return cp_opencl_worker_list_devices();
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        return cp_onednn_worker_list_devices();
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA:
        return cp_gpu_list_devices();
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            return cp_pearl_wgpu_worker_list_devices();
        return cp_wgpu_worker_list_devices();
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        return cp_pearl_hexagon_worker_list_devices();
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        return cp_pearl_npu_worker_list_devices();
#endif
    case CP_BACKEND_CPU:
        printf("[cpu] host CPU backend (no device list)\n");
        return 0;
    case CP_BACKEND_PROXY:
        printf("[proxy] remote workers connect over TCP (no device list)\n");
        return 0;
    default:
        fprintf(stderr, "[worker] no backend available for --list-devices\n");
        return 0;
    }
}

extern "C" void cp_worker_shutdown(void)
{
    switch(g_backend){
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    case CP_BACKEND_CPU: cp_cpu_worker_shutdown(); break;
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA: cp_cuda_worker_shutdown(); break;
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL: cp_opencl_worker_shutdown(); break;
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN: cp_onednn_worker_shutdown(); break;
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            cp_pearl_wgpu_worker_shutdown();
        else
            cp_wgpu_worker_shutdown();
        break;
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON: cp_pearl_hexagon_worker_shutdown(); break;
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU: cp_pearl_npu_worker_shutdown(); break;
#endif
    case CP_BACKEND_PROXY: cp_proxy_host_shutdown(); break;
    default: break;
    }
}

extern "C" void cp_worker_apply_backend_defaults(void)
{
    const int layout = cp_worker_default_tile_layout();
    const int contiguous =
        (layout == CP_TILE_LAYOUT_CONTIGUOUS || layout == CP_TILE_LAYOUT_CONTIGUOUS_8x8 ||
         layout == CP_TILE_LAYOUT_CONTIGUOUS_4x8 || layout == CP_TILE_LAYOUT_CONTIGUOUS_16x16 ||
         layout == CP_TILE_LAYOUT_CONTIGUOUS_4x64);
    pearl_set_contiguous_tiles(contiguous);
    if(cp_worker_backend_id() == CP_BACKEND_PROXY) {
        /* Profile pearl-int8-contig16-sparse1-v1: 16x16 hash tiles. */
        cp_pp_set_hash_tile(16, 16);
        pearl_set_contiguous_tile_shape(16, 16);
    }
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU) {
        /* 16x16 hash tile: two 8x16 micro tiles, or four 16x4 quarters (Case33GemmXor). */
        cp_pp_set_hash_tile(16, 16);
        pearl_set_contiguous_tile_shape(16, 16);
    }
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0) {
        /* Match the fused kernel's hash tile: jackpot scale, MAC accounting, proof layout. */
        cp_pp_set_hash_tile(cp_pearl_wgpu_worker_hash_tile_mr(), cp_pearl_wgpu_worker_hash_tile_w());
        pearl_set_contiguous_tile_shape(cp_pearl_wgpu_worker_hash_tile_mr(),
                                        cp_pearl_wgpu_worker_hash_tile_w());
    }
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON) {
        /* 4x64 hash tile: half of the 4x128 HVX register tile. */
        cp_pp_set_hash_tile(4, 64);
        pearl_set_contiguous_tile_shape(4, 64);
    }
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    if(cp_worker_backend_id() == CP_BACKEND_INTEL_NPU) {
        /* 16x16 hash tile: the TileXorAcc kernel's tile (cp_npu::kTileRows x kTileCols). */
        cp_pp_set_hash_tile(16, 16);
        pearl_set_contiguous_tile_shape(16, 16);
    }
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_contiguous_tiles(contiguous);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    (void)contiguous;
#endif
}

extern "C" int cp_worker_uses_contiguous_tiles(void)
{
    const int layout = cp_worker_default_tile_layout();
    return layout == CP_TILE_LAYOUT_CONTIGUOUS || layout == CP_TILE_LAYOUT_CONTIGUOUS_8x8 ||
           layout == CP_TILE_LAYOUT_CONTIGUOUS_4x8 || layout == CP_TILE_LAYOUT_CONTIGUOUS_16x16 ||
           layout == CP_TILE_LAYOUT_CONTIGUOUS_4x64;
}

extern "C" void cp_worker_set_period_gemm(int on)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_period_gemm(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_period_batch(int batch)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA){
        if(g_algo == 1)
            cp_qpow_cuda_worker_set_batch_size((uint32_t)(batch < 0 ? 0 : batch));
        else
            cp_cuda_worker_set_period_batch(batch);
    }
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL){
        if(g_algo == 1)
            cp_qpow_opencl_worker_set_batch_size((uint32_t)(batch < 0 ? 0 : batch));
        else
            cp_opencl_worker_set_macro_batch(batch);
    }
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        cp_onednn_worker_set_col_period_batch(batch);
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU){
        if(g_algo == 1)
            cp_wgpu_worker_set_batch_size((uint32_t)(batch < 1 ? 1 : batch));
        else
            cp_pearl_wgpu_worker_set_macro_batch(batch);
    }
#endif
    (void)batch;
}

extern "C" void cp_worker_set_row_period_batch(int batch)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_row_period_batch(batch);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        cp_onednn_worker_set_row_period_batch(batch);
#endif
    (void)batch;
}

extern "C" void cp_worker_set_col_period_batch(int batch)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_col_period_batch(batch);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL){
        if(g_algo == 1)
            cp_qpow_opencl_worker_set_batch_size((uint32_t)(batch < 0 ? 0 : batch));
        else
            cp_opencl_worker_set_macro_batch(batch);
    }
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        cp_onednn_worker_set_col_period_batch(batch);
#endif
    (void)batch;
}

extern "C" void cp_worker_set_step_major_ap(int on)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_step_major_ap(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_cutlass_fused(int on)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_cutlass_fused(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_cuda_mma(int mode)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_set_cuda_mma(mode);
#else
    (void)mode;
#endif
}

extern "C" void cp_worker_set_onednn_fused_jackpot(int on)
{
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        cp_onednn_worker_set_fused_jackpot(on);
#else
    (void)on;
#endif
}

extern "C" void cp_worker_set_prepack_mode(CpPrepackMode mode)
{
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        cp_cpu_worker_set_prepack_mode(mode);
#else
    (void)mode;
#endif
}

extern "C" void cp_worker_set_inplace_prepack(int on)
{
    cp_worker_set_prepack_mode(on ? CP_PREPACK_REUSE : CP_PREPACK_SEPARATE);
}

extern "C" int cp_worker_set_simd_isa(CpSimdIsa isa)
{
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return cp_cpu_worker_set_simd_isa(isa);
#else
    (void)isa;
#endif
    return 0;
}

extern "C" int cp_worker_prefers_host_matrices(void)
{
    return cp_worker_backend_id() == CP_BACKEND_CPU;
}

extern "C" int cp_worker_writes_host_signal_a(void)
{
    if(cp_worker_backend_id() == CP_BACKEND_CPU || cp_worker_backend_id() == CP_BACKEND_HEXAGON ||
       cp_worker_backend_id() == CP_BACKEND_INTEL_NPU || cp_worker_backend_id() == CP_BACKEND_PROXY)
        return 1;
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        return !cp_onednn_worker_gpu_prep_ready();
#endif
    return 0;
}

extern "C" int8_t* cp_worker_alloc_host_signal_a(size_t bytes)
{
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return cp_pearl_hexagon_worker_alloc_signal_a(bytes);
#endif
    return (int8_t*)calloc(1, bytes);
}

extern "C" void cp_worker_free_host_signal_a(int8_t* p)
{
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON){
        cp_pearl_hexagon_worker_free_signal_a(p);
        return;
    }
#endif
    free(p);
}

extern "C" int cp_worker_worker_handles_matrix_prep(void)
{
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        return 1;
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return cp_cpu_worker_handles_matrix_prep();
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        /* --cpu-gen passes host-built noisy operands to the CUDA worker. */
        return !g_cpu_matrix_gen && cp_cuda_worker_handles_matrix_prep();
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL)
        return cp_opencl_worker_handles_matrix_prep();
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        return cp_onednn_worker_handles_matrix_prep();
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0)
        return cp_pearl_wgpu_worker_handles_matrix_prep();
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return 1;
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    if(cp_worker_backend_id() == CP_BACKEND_INTEL_NPU)
        return 1;
#endif
    return 0;
}

extern "C" void cp_worker_begin_job(const uint8_t job_key[32], int m, int n,
                                    uint32_t cert_version)
{
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        cp_cpu_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        cp_cuda_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL)
        cp_opencl_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        cp_onednn_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0)
        cp_pearl_wgpu_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        cp_pearl_hexagon_worker_begin_job(job_key, m, n, cert_version);
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    if(cp_worker_backend_id() == CP_BACKEND_INTEL_NPU)
        cp_pearl_npu_worker_begin_job(job_key, m, n, cert_version);
#endif
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        cp_proxy_host_begin_job(job_key, m, n, cert_version);
    (void)job_key;
    (void)m;
    (void)n;
    (void)cert_version;
}

extern "C" void cp_worker_end_job(void)
{
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        cp_proxy_host_end_job();
}

extern "C" int cp_contiguous_tile_layout_for_shape(int mr, int w)
{
    if(mr == 4 && w == 8) return CP_TILE_LAYOUT_CONTIGUOUS_4x8;
    if(mr == 4 && w == 64) return CP_TILE_LAYOUT_CONTIGUOUS_4x64;
    if(mr == 8 && w == 8) return CP_TILE_LAYOUT_CONTIGUOUS_8x8;
    if(mr == 8 && w == 16) return CP_TILE_LAYOUT_CONTIGUOUS;
    if(mr == 16 && w == 16) return CP_TILE_LAYOUT_CONTIGUOUS_16x16;
    return -1;
}

extern "C" int cp_worker_default_tile_layout(void)
{
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return CP_TILE_LAYOUT_CONTIGUOUS_16x16;
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return CP_TILE_LAYOUT_CONTIGUOUS_4x64;
    if(cp_worker_backend_id() == CP_BACKEND_INTEL_NPU || cp_worker_backend_id() == CP_BACKEND_PROXY)
        return CP_TILE_LAYOUT_CONTIGUOUS_16x16;
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN) {
        /* The kernel selection only accepts provable hash tiles (cp_onednn_worker.cpp). */
        const int layout = cp_contiguous_tile_layout_for_shape(cp_onednn_hash_tile_mr(), cp_onednn_hash_tile_w());
        return layout >= 0 ? layout : CP_TILE_LAYOUT_CONTIGUOUS;
    }
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL) {
        if(cp_opencl_hash_tile_mr() == 4 && cp_opencl_hash_tile_w() == 8)
            return CP_TILE_LAYOUT_CONTIGUOUS_4x8;
        if(cp_opencl_hash_tile_w() == 8)
            return CP_TILE_LAYOUT_CONTIGUOUS_8x8;
        return CP_TILE_LAYOUT_CONTIGUOUS;
    }
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0) {
        if(cp_pearl_wgpu_worker_hash_tile_mr() == 4 && cp_pearl_wgpu_worker_hash_tile_w() == 8)
            return CP_TILE_LAYOUT_CONTIGUOUS_4x8;
        if(cp_pearl_wgpu_worker_hash_tile_w() == 8)
            return CP_TILE_LAYOUT_CONTIGUOUS_8x8;
        return CP_TILE_LAYOUT_CONTIGUOUS;
    }
#endif
    return CP_TILE_LAYOUT_SCATTERED;
}

extern "C" int cp_worker_proof_tile_layout(void)
{
    if(g_cutlass_fused && pearl_onchip_8x20()) return CP_TILE_LAYOUT_ONCHIP_8X20;
    return g_cutlass_fused ? CP_TILE_LAYOUT_CUTLASS : cp_worker_default_tile_layout();
}

extern "C" int cp_worker_mine_attempt(
    const uint8_t* ab_seed, int ab_seed_len,
    const uint8_t job_key[32],
    const uint32_t pool_tgt[8],
    int m, int n,
    int cpu_matrices,
    const int8_t* h_A_noisy, const int8_t* h_B_noisy,
    const uint8_t* a_key,
    int8_t* h_A_sig, int8_t* h_Bt_sig,
    int* out_t_rows, int* out_t_cols,
    uint64_t* out_tiles_scanned)
{
    switch(cp_worker_backend_id()){
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    case CP_BACKEND_CPU:
        return cp_cpu_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA:
        return cp_cuda_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        return cp_opencl_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        return cp_onednn_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            return cp_pearl_wgpu_worker_mine_attempt(
                ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
                h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
                out_t_rows, out_t_cols, out_tiles_scanned);
        fprintf(stderr, "[worker] mine_attempt: quantus wgpu uses qpow path\n");
        return -1;
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        return cp_pearl_hexagon_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        return cp_pearl_npu_worker_mine_attempt(
            ab_seed, ab_seed_len, job_key, pool_tgt, m, n, cpu_matrices,
            h_A_noisy, h_B_noisy, a_key, h_A_sig, h_Bt_sig,
            out_t_rows, out_t_cols, out_tiles_scanned);
#endif
    case CP_BACKEND_PROXY:
        (void)ab_seed; (void)ab_seed_len; (void)job_key; (void)cpu_matrices;
        (void)h_A_noisy; (void)h_B_noisy; (void)a_key; (void)h_Bt_sig;
        return cp_proxy_host_mine_attempt(pool_tgt, m, n, h_A_sig, out_t_rows, out_t_cols,
                                          out_tiles_scanned);
    default:
        fprintf(stderr, "[worker] mine_attempt: no backend\n");
        return -1;
    }
}

extern "C" int cp_worker_fetch_share_signals(int8_t* h_A_sig, int8_t* h_Bt_sig)
{
    switch(cp_worker_backend_id()){
    case CP_BACKEND_PROXY:
        (void)h_A_sig;
        (void)h_Bt_sig;
        return 0; /* the proxy writes the hit's signal row on the host */
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    case CP_BACKEND_CPU:
        (void)h_A_sig;
        (void)h_Bt_sig;
        return 0; /* already on host */
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    case CP_BACKEND_HEXAGON:
        (void)h_A_sig;
        (void)h_Bt_sig;
        return 0; /* signal A is written on the host */
#endif
#if defined(CP_ENABLE_INTEL_NPU) && CP_ENABLE_INTEL_NPU
    case CP_BACKEND_INTEL_NPU:
        (void)h_A_sig;
        (void)h_Bt_sig;
        return 0; /* signal A is written on the host */
#endif
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    case CP_BACKEND_CUDA:
        return cp_cuda_worker_fetch_share_signals(h_A_sig, h_Bt_sig);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    case CP_BACKEND_OPENCL:
        return cp_opencl_worker_fetch_share_signals(h_A_sig, h_Bt_sig);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    case CP_BACKEND_ONEDNN:
        return cp_onednn_worker_fetch_share_signals(h_A_sig, h_Bt_sig);
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    case CP_BACKEND_WGPU:
        if(g_algo == 0)
            return cp_pearl_wgpu_worker_fetch_share_signals(h_A_sig, h_Bt_sig);
        return -1;
#endif
    default:
        fprintf(stderr, "[worker] fetch_share_signals: no backend\n");
        return -1;
    }
}

extern "C" int cp_worker_supports_share_witness(void)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        return !g_cpu_matrix_gen;
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL)
        return !g_cpu_matrix_gen;
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    /* oneDNN ignores --cpu-gen; it falls back to host prep only if the prep kernels fail. */
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        return cp_onednn_worker_gpu_prep_ready();
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    /* Pearl wgpu always generates and hashes A on the GPU (it ignores --cpu-gen). */
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0)
        return 1;
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return cp_pearl_hexagon_worker_supports_share_witness();
#endif
    return 0;
}

extern "C" int cp_worker_proof_rows(int m)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        return cp_gpu_proof_rows(m);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL)
        return cp_opencl_worker_proof_rows(m);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        return cp_onednn_worker_proof_rows(m);
#endif
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return cp_cpu_worker_proof_rows(m);
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return cp_pearl_hexagon_worker_proof_rows(m);
#endif
    return m;
}

extern "C" int cp_worker_host_signal_rows(int m)
{
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        return cp_proxy_host_signal_rows(m);
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    /* constant-64: the host A also holds the entropy row */
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return cp_cpu_worker_proof_rows(m);
#endif
    return m;
}

extern "C" void cp_worker_hit_shape(int* m, int* n)
{
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        cp_proxy_host_last_hit_shape(m, n);
}

extern "C" const int8_t* cp_worker_hit_bt(void)
{
    if(cp_worker_backend_id() == CP_BACKEND_PROXY)
        return cp_proxy_host_last_hit_bt();
    return NULL;
}

extern "C" int cp_worker_proof_bt_fill(void)
{
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    if(cp_worker_backend_id() == CP_BACKEND_CPU)
        return cp_cpu_worker_signal_bt_fill();
#endif
    return 0;
}

extern "C" int cp_worker_needs_host_bt(void)
{
    /* The CPU, OpenCL, oneDNN, wgpu, Hexagon and Intel NPU workers build noisy B from the zero-B seed
     * and never write signal B^T, even with --cpu-gen. */
    const int backend = cp_worker_backend_id();
    if(backend == CP_BACKEND_CPU || backend == CP_BACKEND_OPENCL || backend == CP_BACKEND_ONEDNN ||
       backend == CP_BACKEND_WGPU || backend == CP_BACKEND_HEXAGON || backend == CP_BACKEND_INTEL_NPU ||
       backend == CP_BACKEND_PROXY)
        return 0;
    return !cp_worker_supports_share_witness();
}

extern "C" int cp_worker_fetch_share_witness(int t_rows, int t_cols, int tile_layout,
                                             CpShareWitness** out)
{
#if defined(CP_ENABLE_CUDA) && CP_ENABLE_CUDA
    if(cp_worker_backend_id() == CP_BACKEND_CUDA)
        return cp_cuda_worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
#endif
#if defined(CP_ENABLE_OPENCL) && CP_ENABLE_OPENCL
    if(cp_worker_backend_id() == CP_BACKEND_OPENCL)
        return cp_opencl_worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
#endif
#if defined(CP_ENABLE_ONEDNN) && CP_ENABLE_ONEDNN
    if(cp_worker_backend_id() == CP_BACKEND_ONEDNN)
        return cp_onednn_worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
#endif
#if defined(CP_ENABLE_WGPU) && CP_ENABLE_WGPU
    if(cp_worker_backend_id() == CP_BACKEND_WGPU && g_algo == 0)
        return cp_pearl_wgpu_worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
#endif
#if defined(CP_ENABLE_HEXAGON) && CP_ENABLE_HEXAGON
    if(cp_worker_backend_id() == CP_BACKEND_HEXAGON)
        return cp_pearl_hexagon_worker_fetch_share_witness(t_rows, t_cols, tile_layout, out);
#endif
    (void)t_rows;
    (void)t_cols;
    (void)tile_layout;
    if(out) *out = NULL;
    return -1;
}
