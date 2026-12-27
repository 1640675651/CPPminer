#pragma once



#include "case32_gemm_ocl.hpp"

#include "case33_ocl_prep.hpp"
#include "cp_config.h"

#include "opencl_context.hpp"



#include <cstdint>

#include <functional>

#include <string>

#include <vector>



struct Case33GemmOcl {

    Case33GemmOcl() = default;

    ~Case33GemmOcl();



    void set_dot_policy(Case32OclDotPolicy mode) { dot_policy_ = mode; }
    Case32OclDotPolicy dot_policy() const { return dot_policy_; }

    void set_macro_batch(int batch);

    int macro_batch() const { return macro_batch_; }

    /* 0 = auto (DPI on AMD/NVIDIA; broadcast cpm on Intel), 1 = broadcast/cpm, 2 = packed per-C dot4. */
    void set_issue_mode(int mode);
    /* Legacy: on → broadcast (1), off → auto (0). */
    void set_issue_broadcast(int on);
    /* Scalar (no int8 dot) MAC nest. Auto resolves at build; ignored with packed issue. */
    void set_cpm_type(Case32OclCpmType type) { cpm_type_ = type; }
    /* True when the adopted kernel is the scalar broadcast/mad24 nest. */
    bool cpm_type_used() const { return cpm_type_used_; }
    /* Resolved nest: "float", "int", "mad24" or "mad24, packed". */
    const char *cpm_type_name() const;
    /* Stage A/B panels in __local (CASE32_USE_LDS). Default off. */
    void set_use_lds(int on);
    bool use_lds() const { return use_lds_; }
    /* Register double-buffered k-group loop (CASE32_PIPELINE). Default off. */
    void set_double_buffer(int on);
    /* Constant-64 operands (before init_context; GPU prep only): signal A and B are 64 except one
       dummy row of A that the GEMM never reads; the dot instructions with a sign mode run as u8.
       const64() tells whether it is active. */
    void set_const64(bool on) { const64_req_ = on; }
    bool const64() const { return const64_; }
    /* --align-test only: the caller's host matrices hold bytes in [1, 127] and may run the
       constant-64 kernels without GPU prep. */
    void set_const64_host_operands(bool on) { const64_host_operands_ = on; }
    bool double_buffer() const { return double_buffer_; }



    bool init_context(const char *kernel_cl_path, int device_index = 0,
                      int platform_filter = -1, bool gpu_prep = true);

    bool prepare_job(int M, int N, int K, const int8_t *b_colmajor);

    /* GPU prep path: noise + coalesced prepack directly into device GEMM buffers. */
    bool prepare_job_gpu(int M, int N, int K, const uint8_t b_noise_seed[32]);
    /* Constant-64: the all-64 B's commitment (root, sub-roots for the share witness), its noise seed
       and the per-job noisy B. */
    bool prepare_job_gpu_const64(int M, int N, int K, const uint8_t job_key[32], int salted,
                                 uint8_t b_noise_seed[32], uint8_t bt_root[32],
                                 std::vector<uint8_t> *bt_subroots);
    bool prepare_attempt_gpu(const uint8_t *ab_seed, int ab_seed_len,
                             const uint8_t job_key[32], const uint8_t b_noise_seed[32],
                             int salted, uint8_t a_key_out[32]);
    /* Keyed digest of the all-zero B^T (n x K) for zero-B jobs, on the GPU. */
    bool zero_b_digest_gpu(int n, int K, const uint8_t job_key[32], uint8_t out[32]) {
        return prep_.ready() && prep_.zero_matrix_keyed_hash(n, K, job_key, out);
    }
    bool read_A_sig(int8_t *h_A_sig);
    int a_witness_subroots() const { return prep_.a_witness_subroots(); }
    bool read_A_witness(const uint32_t *block_idx, int num_blocks, size_t block_bytes,
                        uint8_t *blocks_out, uint8_t *subroots_out, uint8_t root_out[32]) const;

    bool prepare_attempt_a(const int8_t *a_rowmajor);

    bool available() const { return available_; }



    /* Device-side jackpot scan: one batched kernel launch per macro batch; host readback is

     * found_flag (+ t_rows/t_cols only on hit). */

    bool scan_for_share(const uint32_t a_key8[8], const uint32_t bound[8], int *out_found,
                        int *out_t_rows, int *out_t_cols, uint64_t *out_tiles_scanned,
                        const std::function<bool()> &should_cancel = {},
                        const std::function<void(uint64_t)> &on_progress = {});



    /* Correctness check: run the whole M x N GEMM with fuse_jackpot = 0 and read back
       every milestone word as out[ms * tile_count + spatial_id] (the layout of
       case32::reference_milestone_tile_xor). Needs prepare_job + prepare_attempt_a. */
    bool compute_milestone_tile_xor(std::vector<uint32_t> *out);

    const char *backend() const { return backend_; }

    const char *device_name() const { return device_name_.c_str(); }
    std::string pci_bus_id() const { return OpenClContext::pci_bus_id(ocl_.device); }

    const char *platform_name() const { return platform_name_.c_str(); }

    int device_index() const { return device_flat_index_; }

    bool discrete_gpu() const { return discrete_gpu_; }

    const char *dpi_status() const { return dpi_status_; }

    bool integer_dot_product() const { return ocl_.has_integer_dot_product; }
    bool integer_dot_product_hw() const { return ocl_.has_integer_dot_product_hw; }

    size_t max_work_group_size() const { return ocl_.max_work_group_size; }



private:

    bool build_kernel_(const char *kernel_cl_path);

    bool run_wmma_selftest_();

    bool configure_dpas_(const char *label);

    bool run_dpas_selftest_();

    bool setup_dims_(int M, int N, int K);

    bool ensure_jackpot_bufs_();

    /* Packed mad24 (CASE32_MAD24X2); all no-ops for the other kernels. */
    bool alloc_pack2_buffers_(size_t a_bytes, size_t b_bytes);
    bool run_pack2_prep_(bool is_a);
    bool ensure_msg_buf_();
    void release_pack2_buffers_();
    void release_pack2_kernels_();

    bool run_macro_batch_(int mb_begin, int batch_count, cl_mem tile_xor_out = nullptr);



    bool context_ready_ = false;

    bool available_ = false;

    OpenClContext ocl_;



    int M_ = 0;

    int N_ = 0;

    int K_ = 0;

    int milestone_k_ = 0;

    int blocks_k_ = 0;

    int blocks_per_milestone_ = 0;

    int num_milestones_ = 0;

    int macro_rows_ = 0;

    int macro_cols_ = 0;

    int tile_cols_ = 0;

    size_t tile_count_ = 0;

    int macro_blocks_ = 0;

    int macro_batch_ = CP_MACRO_BATCH_DEFAULT;

    Case32OclDotPolicy dot_policy_ = Case32OclDotPolicy::Auto;

    int issue_mode_ = 0; /* 0=auto, 1=broadcast/cpm, 2=packed */

    Case32OclCpmType cpm_type_ = Case32OclCpmType::Auto;
    Case32OclCpmType resolved_cpm_type_ = Case32OclCpmType::Float;
    bool cpm_type_used_ = false;

    bool use_lds_ = false;
    bool double_buffer_ = false;
    bool const64_req_ = false;
    bool const64_ = false;   // also builds the GEMM with CASE32_UNSIGNED
    bool const64_host_operands_ = false;
    bool pack2_ = false;        /* packed mad24 wanted for the scalar mad24 loop */
    bool pack2_active_ = false; /* ... and kernel_ is that kernel */
    bool pack2_image_ = false;  /* it reads A/B through image1d_buffer views */
    int reqd_wg_size_ = 0; /* > 0: kernel built with reqd_work_group_size(n,1,1) */
    int wmma_arch_ = 0;       /* Wmma backend: 11 (gfx11) or 12 (gfx12) */
    int wmma_g12_ksplit_ = 0; /* gfx12 A/B k mapping (CP_OCL_WMMA_G12_KSPLIT) */
    int wmma_pipeline_ = 0;   /* register double buffer (CP_OCL_WMMA_PIPELINE) */
    int wmma_wave_n_ = 64;    /* wave sub-tile width: 64 or 32 (CP_OCL_WMMA_WAVE_N) */
    int wmma_wg_size_ = 0;    /* WIs per macro-block work-group on the Wmma backend */
    int dpas_sg_ = 0;         /* Dpas backend: sub-group size 8 (Xe-HPG) or 16 (Xe2) */
    int dpas_ak_ = 0;         /* SG 16 A packing variant (CP_OCL_DPAS_AK) */
    int dpas_tm_ = 0;         /* hash tiles per sub-group: rows x cols */
    int dpas_tn_ = 0;
    int dpas_wg_size_ = 0;    /* WIs per macro-block work-group */
    bool dpas_emulate_ = false; /* CP_OCL_DPAS_EMULATE functional model on AMD */

    Case32OclDotBackend adopted_backend_ = Case32OclDotBackend::Scalar;

    bool using_integer_dot_ = false;

    bool using_asm_dot_ = false;

    bool using_builtin_dot_ = false;

    bool using_cpm_ = false;

    bool using_gcn_ = false;



    cl_kernel kernel_ = nullptr;

    cl_mem a_buf_ = nullptr;

    cl_mem b_buf_ = nullptr;

    cl_mem dummy_buf_ = nullptr;

    cl_kernel scan_kernel_ = nullptr;
    cl_kernel pack2_prep_a_ = nullptr;
    cl_kernel pack2_prep_b_ = nullptr;
    cl_mem msg_buf_ = nullptr;
    size_t msg_buf_bytes_ = 0;
    cl_mem a_view_ = nullptr;
    cl_mem b_view_ = nullptr;
    cl_mem a_corr_ = nullptr;
    cl_mem b_corr_ = nullptr;

    cl_mem a_key_buf_ = nullptr;

    cl_mem bound_buf_ = nullptr;

    cl_mem found_buf_ = nullptr;

    cl_mem out_rows_buf_ = nullptr;

    cl_mem out_cols_buf_ = nullptr;



    std::vector<int8_t> a_pre_host_;

    std::vector<int8_t> b_pre_host_;

    Case33OclPrep prep_;

    std::string device_name_;

    std::string platform_name_;

    int device_flat_index_ = -1;

    bool discrete_gpu_ = false;

    char backend_[192] = {};

    char dpi_status_[192] = {};

};



std::string cp_ocl_resolve_kernel_path();


