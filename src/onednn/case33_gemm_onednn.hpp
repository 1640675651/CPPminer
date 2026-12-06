#pragma once

#include "case5_ngen_gemm.hpp"
#include "case33_ocl_prep.hpp"
#include "cp_config.h"
#include "opencl_context.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

/* Case 3.3 Intel GPU: gemmstone / oneDNN catalog int8 GEMM + milestoned tile XOR + GPU jackpot. */
struct Case33GemmOnednn {
    Case33GemmOnednn() = default;
    ~Case33GemmOnednn();

    void set_row_period_batch(int batch);
    void set_col_period_batch(int batch);
    void set_fused_jackpot(bool fused);
    /* Constant-64 operands (before init_context): signal A and B are 64 except one dummy row of A that
       the GEMM never reads, operands go to the GEMM as u8. Falls back to the plain mode when the kernel
       or the GPU prep cannot do it (const64() tells which one runs). */
    void set_const64(bool on) { const64_req_ = on; }
    bool const64() const { return const64_; }
    // The jackpot mode in use after init_context (Xe2 falls back to the separate jackpot).
    bool fused_jackpot() const { return fused_jackpot_; }
    void set_gemm_layout(bool a_row_major, bool b_row_major);
    int row_period_batch() const { return row_period_batch_; }
    int col_period_batch() const { return col_period_batch_; }

    bool init_context(int device_index = 0, int platform_filter = -1);
    bool prepare_job(int M, int N, int K, const int8_t *b_rowmajor);
    bool prepare_job_gpu(int M, int N, int K, const uint8_t b_noise_seed[32]);
    /* Constant-64 mode: commitment of the all-64 B on the GPU (root and sub-roots for the share witness),
       B's noise seed, and the per-job noisy B. */
    bool prepare_job_gpu_const64(int M, int N, int K, const uint8_t job_key[32], int salted,
                                 uint8_t b_noise_seed[32], uint8_t bt_root[32],
                                 std::vector<uint8_t> *bt_subroots);
    bool prepare_attempt_a(const int8_t *a_rowmajor);
    bool prepare_attempt_gpu(const uint8_t *ab_seed, int ab_seed_len, const uint8_t job_key[32],
                             const uint8_t b_noise_seed[32], int salted, uint8_t a_key_out[32]);
    bool read_A_sig(int8_t *h_A_sig);
    int a_witness_subroots() const { return prep_ready_ ? prep_.a_witness_subroots() : -1; }
    bool read_A_witness(const uint32_t *block_idx, int num_blocks, size_t block_bytes,
                        uint8_t *blocks_out, uint8_t *subroots_out, uint8_t root_out[32]) const;

    bool available() const { return available_; }

    bool scan_for_share(const uint32_t a_key8[8], const uint32_t bound[8], int *out_found,
                        int *out_t_rows, int *out_t_cols, uint64_t *out_tiles_scanned,
                        const std::function<bool()> &should_cancel = {},
                        const std::function<void(uint64_t)> &on_progress = {});

    const char *backend() const { return backend_; }
    const char *device_name() const { return device_name_.c_str(); }
    const char *platform_name() const { return platform_name_.c_str(); }
    int device_index() const { return device_flat_index_; }
    uint64_t device_global_mem() const; // CL_DEVICE_GLOBAL_MEM_SIZE (0 if unknown)
    const case5_ngen::DriverInfo &driver_info() const { return info_; }
    bool gpu_prep_ready() const { return prep_ready_; }
    /* Host time at which the GPU finished this attempt's prep (async prep, fused jackpot); 0 if unknown. */
    double prep_done_sec() const { return prep_.attempt_done_sec(); }

private:
    bool setup_dims_(int M, int N, int K);
    void compute_tile_grid_(int m, int n, int &out_tile_rows, int &out_tile_cols,
                            int &out_tile_count) const;
    bool ensure_matrix_bufs_();
    bool ensure_panel_tile_xor_buf_(int panel_tile_count);
    // tile_xor holds the 16 folded jackpot words per tile (fused path, or the XMX kernel's
    // in-kernel fold) rather than num_milestones_ raw milestone XORs.
    bool tile_xor_folded_() const { return fused_jackpot_ || info_.fold16; }
    int tile_xor_words_() const { return tile_xor_folded_() ? folded_msg_words_ : num_milestones_; }
    bool build_jackpot_kernel_();
    bool ensure_jackpot_bufs_();
    bool upload_a_(const int8_t *a_rowmajor);
    bool upload_b_(const int8_t *b_bt_rowmajor);
    int64_t panel_offset_a_(int64_t row_offset) const;
    int64_t panel_offset_b_(int64_t col_offset) const;
    bool run_gemm_panel_(int m_panel, int n_panel, int64_t offset_a_rows, int64_t offset_b_cols,
                         int panel_tile_count, int panel_tile_cols, int tr_base, int tc_base,
                         bool finish_queue, int *out_found = nullptr);
    bool run_gpu_jackpot_panel_(int panel_tile_count, int panel_tile_cols, int tr_base,
                                int tc_base, int *out_found, bool finish_queue);
    bool enqueue_gemm_panel_(cl_command_queue queue, cl_mem tile_xor, int m_panel, int n_panel,
                             int64_t offset_a_rows, int64_t offset_b_cols, int panel_tile_count,
                             int panel_tile_cols, int tr_base, int tc_base, cl_uint num_wait,
                             const cl_event *wait, cl_event *done);
    bool enqueue_jackpot_panel_(cl_command_queue queue, cl_mem tile_xor, int panel_tile_count,
                                int panel_tile_cols, int tr_base, int tc_base, cl_uint num_wait,
                                const cl_event *wait, cl_event *done);
    bool try_init_esimd_();
    void release_esimd_();
    bool scan_esimd_(const uint32_t *a_key, const uint32_t *bound,
                     int *out_found, int *out_t_rows, int *out_t_cols,
                     uint64_t *out_tiles_scanned, const std::function<bool()> &should_cancel,
                     const std::function<void(uint64_t)> &on_progress);
    bool ensure_pipeline_(int panel_tile_count);
    int scan_pipelined_(int *out_found, int *out_t_rows, int *out_t_cols,
                        uint64_t *out_tiles_scanned, const std::function<bool()> &should_cancel,
                        const std::function<void(uint64_t)> &on_progress);
    bool ensure_fused_pipeline_(int panel_count);
    int scan_fused_pipelined_(int *out_found, int *out_t_rows, int *out_t_cols,
                              uint64_t *out_tiles_scanned, const std::function<bool()> &should_cancel,
                              const std::function<void(uint64_t)> &on_progress);
    bool run_gemm_jackpot_panel_(int m_panel, int n_panel, int64_t offset_a_rows,
                                 int64_t offset_b_cols, int panel_tile_count, int panel_tile_cols,
                                 int tr_base, int tc_base, int *out_found, int *out_t_rows = nullptr,
                                 int *out_t_cols = nullptr);
    bool debug_audit_tile_xor_panel_(int panel_tile_count, int panel_tile_cols, int panel_tile_rows,
                                     int tr_base, int tc_base, int row_batch, int col_batch);
    bool ensure_coop_audit_buf_(int panel_tile_count);
    bool coop_audit_panel_(int panel_tile_count, int tr_base, int tc_base);
    bool scan_tile_xor_panel_host_(const uint32_t a_key8[8], const uint32_t bound[8],
                                   int panel_tile_rows, int panel_tile_cols, int panel_tile_count,
                                   int tr_base, int tc_base, int *out_found, int *out_t_rows,
                                   int *out_t_cols, uint64_t *out_tiles_scanned,
                                   const std::function<bool()> &should_cancel,
                                   const std::function<void(uint64_t)> &on_progress);

    bool context_ready_ = false;
    bool available_ = false;
    bool prep_ready_ = false;
    bool const64_req_ = false;
    bool const64_ = false;
    OpenClContext ocl_;
    Case33OclPrep prep_;

    int M_ = 0;
    int N_ = 0;
    int K_ = 0;
    int lda_ = 0;
    int ldb_ = 0;
    int ldc_ = 0;

    int tile_cols_ = 0;
    int tile_rows_ = 0;
    int tile_count_ = 0;
    int num_milestones_ = 0;
    int folded_msg_words_ = 0;
    int milestone_k_ = 128;
    bool fused_jackpot_ = false;
    bool a_row_major_ = true;
    bool b_row_major_ = false;
    uint32_t scan_jackpot_key_[8] = {};
    bool scan_key_dev_ = false;        // this scan's key is prep_.a_key_buffer() (device only)
    bool scan_key_host_valid_ = false; // scan_jackpot_key_ holds it
    bool ensure_host_scan_key_();      // fetch the device key for host-side users
    // The bound changes with the pool target (per job), not per attempt: device copies are rewritten
    // only when the value differs from what was last written (or the buffer was reallocated).
    uint32_t bound_buf_val_[8] = {};
    bool bound_buf_valid_ = false;
    uint32_t found_bound_val_[8] = {};
    bool found_bound_valid_ = false;
    bool stage_found_bound_();         // fused: scan_jackpot_bound_ -> found_buf_[0..31] if stale
    uint32_t scan_jackpot_bound_[8] = {};
    int xor_period_ = 1;
    int row_period_batch_ = CP_ONEDNN_PERIOD_BATCH_DEFAULT;
    int col_period_batch_ = CP_ONEDNN_PERIOD_BATCH_DEFAULT;
    int hash_tile_rows_ = 0;
    int hash_tile_cols_ = 0;

    case5_ngen::DriverInfo info_;
    cl_kernel kernel_ = nullptr;
    cl_mem a_buf_ = nullptr;
    cl_mem b_buf_ = nullptr;
    cl_mem c_buf_ = nullptr;
    cl_mem tile_xor_buf_ = nullptr;
    bool esimd_ = false;
    void *esimd_lib_ = nullptr;
    struct CpEsimdScan *esimd_scan_ = nullptr;
    void *esimd_panel_fn_ = nullptr;   // cp_esimd_scan_panel_fn
    void *esimd_wait_fn_ = nullptr;    // cp_esimd_wait_fn
    void *esimd_destroy_fn_ = nullptr; // cp_esimd_destroy_fn
    int esimd_es_ = 8;
    int esimd_tile_m_ = 0;
    int esimd_tile_n_ = 0;
    cl_mem esimd_found_ = nullptr;
    /* Pipelined scan: out-of-order queue, double tile_xor, async found flags. */
    cl_command_queue pipe_queue_ = nullptr;
    cl_mem pipe_tile_xor_[2] = {};
    int pipe_tile_xor_cap_ = 0;
    int pipe_found_host_[2] = {};
    /* Pipelined fused scan (in-order queue, two panels in flight): per-panel tile arguments uploaded once
       per attempt, a zero block for the found flag / coordinate resets, and per-slot host copies of
       found_buf_[32..47] (flag, pad, coordinates) filled by asynchronous reads. */
    cl_mem fpipe_args_buf_ = nullptr;
    cl_mem fpipe_zero_buf_ = nullptr;
    int fpipe_args_cap_ = 0;
    std::vector<uint32_t> fpipe_args_host_;   // what fpipe_args_buf_ holds (empty: unknown)
    void *fpipe_host_[2] = {};
    bool fpipe_args_staged_ = false;   // enqueue_gemm_panel_ skips its per-panel argument write
    cl_program jackpot_program_ = nullptr;
    cl_kernel jackpot_kernel_ = nullptr;
    cl_kernel blake3_kernel_ = nullptr;
    cl_mem a_key_buf_ = nullptr;
    cl_mem bound_buf_ = nullptr;
    cl_mem found_buf_ = nullptr;
    cl_mem out_rows_buf_ = nullptr;
    cl_mem out_cols_buf_ = nullptr;

    size_t a_buf_bytes_ = 0;
    size_t b_buf_bytes_ = 0;
    int panel_tile_xor_cap_ = 0;
    int coop_audit_tiles_ = 0;   // CASE5_COOP_AUDIT: tiles the found buffer's digest/message regions hold
    std::vector<uint32_t> coop_audit_prev_msg_;   // previous panel's messages (stale-slot diagnosis)
    int panel_tile_cols_hint_ = 0;
    bool jackpot_ready_ = false;

    std::vector<uint32_t> tile_xor_host_;
    std::vector<int8_t> a_host_;
    std::vector<int8_t> b_host_;
    std::vector<int8_t> pack_scratch_;
    std::string device_name_;
    std::string platform_name_;
    int device_flat_index_ = -1;
    char backend_[320] = {};
};
