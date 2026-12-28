#include "cp_mine.h"
#include "cp_config.h"
#include "cp_cutlass.h"
#include "cp_fee.h"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_pool.h"
#include "cp_share_queue.h"
#include "cp_state.h"
#include "cp_util.h"
#include "cp_worker.h"
#include "cp_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static CpShareQueue *g_share_queue = NULL;
static bool g_allow_8x8_fallback = false;

void cp_mine_allow_8x8_fallback(int on)
{
    g_allow_8x8_fallback = on != 0;
}

void cp_mine_init_host_buffers(void)
{
    size_t szAp = (size_t)cp_worker_host_signal_rows(g_m_active) * K_DIM;
    size_t szBpT = (size_t)g_n_active * K_DIM;
    /* Zero once at launch: OpenCL/oneDNN/wgpu zero-B keep B^T as committed zeros; the CPU's
     * zero-B one-row and Hexagon's per-column A writes assume the rest of A stays in [-64, 63]
     * (the CPU constant-64 signal sets its 64 rows itself). Do not re-zero per job/attempt.
     * Share-witness backends prove from device sub-roots and need neither buffer; CPU proves
     * its constant (64 or zero) B^T without one. */
    if (!cp_worker_supports_share_witness()) {
        h_Ap_global = cp_worker_alloc_host_signal_a(szAp);
        if (!h_Ap_global) {
            fprintf(stderr, "OOM host matrices\n");
            exit(1);
        }
    }
    if (cp_worker_needs_host_bt()) {
        h_BpT_global = (int8_t *)calloc(1, szBpT);
        if (!h_BpT_global) {
            fprintf(stderr, "OOM host matrices\n");
            exit(1);
        }
    }
    if (!g_share_queue) {
        /* Depth 1: single host A/B handoff slot (no snapshot memcpy). */
        g_share_queue = cp_share_queue_create(1);
        if (!g_share_queue) {
            fprintf(stderr, "OOM share proof queue\n");
            exit(1);
        }
    }
}

void cp_mine_free_host_buffers(void)
{
    if (g_share_queue) {
        cp_share_queue_destroy(g_share_queue);
        g_share_queue = NULL;
    }
    cp_worker_free_host_signal_a(h_Ap_global);
    free(h_BpT_global);
    h_Ap_global = NULL;
    h_BpT_global = NULL;
}

int cp_mine_last_share_outcome(void)
{
    if (!g_share_queue) {
        return CP_SHARE_OUTCOME_NONE;
    }
    return cp_share_queue_last_outcome(g_share_queue);
}

int cp_mine_job(const uint8_t *header, int hlen, const char *job_id, const char *target_hex,
                const uint32_t pool_tgt[8], uint32_t cert_version, int sock, int *msg_id) {
    bool using_8x8 = false;
    if (pearl_onchip_8x20()) {
        uint32_t scaled[8];
        memcpy(scaled, pool_tgt, sizeof(scaled));
        if (!cp_scale_target_le(scaled, cp_jackpot_scale_factor())) {
            if (!g_allow_8x8_fallback || g_m_active % 256 || g_n_active % 256) {
                fprintf(stderr, "[pearl] 8x20 scaled share target exceeds the V3 verifier's 256-bit limit\n");
                return CP_JOB_ERROR;
            }
            printf("[pearl] using 8x8 on-chip tiles for this job's share target\n");
            cp_worker_set_cuda_mma(CP_CUDA_MMA_ONCHIP);
            pearl_set_onchip_8x20(0);
            using_8x8 = true;
        }
    }
    int rc = CP_JOB_NONE;
    char job_key[320];
    char hdr_prefix[20];
    cp_bin_to_hex(header, 8, hdr_prefix);
    snprintf(job_key, sizeof(job_key), "%s:%.16s", job_id, hdr_prefix);

    cp_job_mine_begin(job_key);

    const char *tmp = "pp";
    char hdr_path[512], proof_path[512];
#ifdef _WIN32
    snprintf(hdr_path, sizeof(hdr_path), "%s\\%s_header.bin", g_workdir, tmp);
    snprintf(proof_path, sizeof(proof_path), "%s\\%s_proof.b64", g_workdir, tmp);
#else
    snprintf(hdr_path, sizeof(hdr_path), "%s/%s_header.bin", g_workdir, tmp);
    snprintf(proof_path, sizeof(proof_path), "%s/%s_proof.b64", g_workdir, tmp);
#endif
    cp_path_abs(hdr_path, sizeof(hdr_path));
    cp_path_abs(proof_path, sizeof(proof_path));
    cp_path_to_posix(hdr_path);
    cp_path_to_posix(proof_path);

    double t0 = cp_now_sec();
    const size_t szAp = static_cast<size_t>(cp_worker_host_signal_rows(g_m_active)) * K_DIM;
    const size_t szBpT = static_cast<size_t>(g_n_active) * K_DIM;
    int8_t *h_A_scan = NULL;
    int8_t *h_B_scan = NULL;
    uint8_t ab_seed[128];
    uint8_t a_key[32];
    uint8_t job_key_bytes[32];
    uint8_t b_seed[32];
    int t_rows = -1;
    int t_cols = -1;
    int found = 0;
    int ab_len = 0;
    int tiles_per_attempt = 0;
    uint64_t nonce = 0;
    uint64_t attempts = 0;
    uint64_t tiles_scanned_total = 0;
    uint64_t tiles_at_prev_share = 0;
    double t_prev_share = 0.0;
    /* Start of the first attempt: the progress line's rate leaves out the job setup. */
    double t_attempts0 = 0.0;
    int fee_scan_logged = 0;

    /* These are assigned inside the scope below so that early goto job_done
     * does not cross initializations (GCC 15 C++17 strictness). */
    int host_matrices = 0;
    int zero_b_gpu = 0;
    int handoff_bt = 0;
    int defer_host_reclaim = 0;
    int share_witness = 0;

    {
        host_matrices = (g_cpu_matrix_gen || cp_worker_prefers_host_matrices()) &&
                        !cp_worker_worker_handles_matrix_prep();
        if (host_matrices) {
            h_A_scan = (int8_t *)malloc(szAp);
            h_B_scan = (int8_t *)malloc(szBpT);
            if (!h_A_scan || !h_B_scan) {
                fprintf(stderr, "OOM scan buffers\n");
                rc = CP_JOB_ERROR;
                goto job_done;
            }
        }

        pearl_job_key(header, hlen, job_key_bytes);
        cp_worker_begin_job(job_key_bytes, g_m_active, g_n_active, cert_version);
        tiles_per_attempt = cp_pp_num_row_parts(g_m_active, cp_worker_uses_contiguous_tiles()) *
                            cp_pp_num_col_parts(g_n_active, cp_worker_uses_contiguous_tiles());
        cp_fee_set_tiles_per_matrix((uint64_t)tiles_per_attempt);
        t_prev_share = t0;
        tiles_at_prev_share = 0;

        if (g_share_queue) {
            /* the proof covers the committed A, which may have a dummy row past the scanned ones */
            const CpShareJobCtx share_ctx = {sock, msg_id, cp_worker_proof_rows(g_m_active),
                                             g_n_active, cert_version, hdr_path, proof_path,
                                             cp_worker_proof_bt_fill()};
            cp_share_queue_begin_job(g_share_queue, &share_ctx, job_key);
        }

        zero_b_gpu = cp_worker_worker_handles_matrix_prep() && !g_cpu_matrix_gen;
        /* CPU/OpenCL/CUDA zero-B: shared zero B^T, hand off A only.
         * --cpu-gen / host matrices still hand off both signal mats. */
        handoff_bt = (host_matrices || !zero_b_gpu) && cp_worker_needs_host_bt();
        /* Defer reclaim + D2H on share when signal mats live on device between attempts
         * (CUDA / OpenCL GPU-prep). CPU and the oneDNN host fallback write A on the host
         * every attempt and must reclaim before the next one (proof handoff otherwise
         * leaves h_Ap NULL -> rc=-2).
         * OpenCL/CUDA gate fetch_share_signals on this flag — do not clear it for them. */
        defer_host_reclaim =
                !cp_worker_writes_host_signal_a() && !host_matrices && !g_cpu_matrix_gen;
        share_witness = cp_worker_supports_share_witness() && !host_matrices;
    }

    t_attempts0 = cp_now_sec();
    fee_scan_logged = 0;
    for (;;) {
        if (cp_job_should_cancel()) {
            printf("[pearl] job cancelled\n");
            fflush(stdout);
            rc = CP_JOB_CANCELLED;
            goto job_done;
        }
        cp_fee_prepare_matrix();
        if (cp_fee_needs_switch()) {
            printf("[fee] wallet switch required (debt=%llu, %s)\n",
                   (unsigned long long)cp_fee_debt(),
                   cp_fee_next_is_dev() ? "dev fee" : "user");
            fflush(stdout);
            rc = CP_JOB_FEE_SWITCH;
            goto job_done;
        }
        if (cp_fee_next_is_dev() && !fee_scan_logged) {
            /* once per job: a fee window can be hundreds of attempts */
            fee_scan_logged = 1;
            printf("[fee] scanning under developer wallet (debt=%llu, T=%llu, W=%llu)\n",
                   (unsigned long long)cp_fee_debt(),
                   (unsigned long long)cp_fee_tiles_per_matrix(),
                   (unsigned long long)cp_fee_window());
            fflush(stdout);
        }
        if (g_max_nonce > 0 && nonce >= (uint64_t)g_max_nonce) {
            printf("[pearl] stopped after max_nonce=%d\n", g_max_nonce);
            fflush(stdout);
            rc = CP_JOB_NONE;
            goto job_done;
        }

        /* Reclaim host matrices when this attempt will write them (CPU / host-gen).
         * GPU prep defers reclaim until a share hit so scanning can continue while
         * proof holds the single A buffer. */
        if (g_share_queue && !defer_host_reclaim && !share_witness) {
            cp_share_queue_reclaim_matrices(g_share_queue, &h_Ap_global,
                                           handoff_bt ? &h_BpT_global : NULL);
            if (!h_Ap_global || (handoff_bt && !h_BpT_global)) {
                fprintf(stderr, "[pearl] host matrix buffers missing after reclaim\n");
                rc = CP_JOB_ERROR;
                goto job_done;
            }
        }

        ab_len = pearl_effective_seed(header, hlen, nonce, ab_seed, (int)sizeof(ab_seed));
        if (ab_len < 0) {
            fprintf(stderr, "[pearl] effective_seed failed nonce=%llu\n",
                    (unsigned long long)nonce);
            rc = CP_JOB_ERROR;
            goto job_done;
        }

        /* The matrix generation mode is the same for every attempt: log it once. */
        static bool gen_logged = false;
        const bool log_gen = !gen_logged;
        gen_logged = true;
        if (host_matrices) {
            if (log_gen) {
                printf("[gen] nonce=%llu: host A/B + noise (%s)...\n",
                       (unsigned long long)nonce, cp_worker_backend_name());
                fflush(stdout);
            }

            if (pearl_generate_ab(ab_seed, ab_len, g_m_active, g_n_active, K_DIM, h_Ap_global,
                                  h_BpT_global) != 0) {
                printf("[pearl] job cancelled during A,B generation\n");
                fflush(stdout);
                rc = CP_JOB_CANCELLED;
                goto job_done;
            }

            pearl_commitment_seeds(job_key_bytes, h_Ap_global, h_BpT_global, g_m_active, g_n_active,
                                   K_DIM, cert_version >= 3, b_seed, a_key);

            if (pearl_build_noisy_matrices(g_m_active, g_n_active, K_DIM, R_RANK, b_seed, a_key,
                                           h_Ap_global, h_BpT_global, h_A_scan, h_B_scan) != 0) {
                if (cp_job_should_cancel()) {
                    printf("[pearl] job cancelled during noise fusion\n");
                    fflush(stdout);
                    rc = CP_JOB_CANCELLED;
                } else {
                    printf("[gen] noisy matrix build failed\n");
                    fflush(stdout);
                    rc = CP_JOB_ERROR;
                }
                goto job_done;
            }
        } else if (log_gen) {
            if (cp_worker_worker_handles_matrix_prep()) {
                printf("[gen] nonce=%llu: preparing A signal and noise (%s)...\n",
                       (unsigned long long)nonce, cp_worker_backend_name());
            } else {
                printf("[gen] nonce=%llu: device matrix gen + noise...\n",
                       (unsigned long long)nonce);
            }
            fflush(stdout);
        }

        uint64_t scan_tiles = 0;
        const int worker_cpu_prep =
                cp_worker_worker_handles_matrix_prep() ? g_cpu_matrix_gen : host_matrices;
        found = cp_worker_mine_attempt(ab_seed, ab_len, job_key_bytes, pool_tgt, g_m_active,
                                       g_n_active, worker_cpu_prep,
                                       host_matrices ? h_A_scan : NULL,
                                       host_matrices ? h_B_scan : NULL, host_matrices ? a_key : NULL,
                                       h_Ap_global, h_BpT_global, &t_rows, &t_cols, &scan_tiles);
        tiles_scanned_total += scan_tiles;
        cp_api_add_work((double)scan_tiles * cp_pp_macs_per_hash_tile());
        attempts++;

        if (found < 0) {
            if (cp_job_should_cancel()) {
                printf("[pearl] job cancelled during %s scan\n", cp_worker_backend_name());
                rc = CP_JOB_CANCELLED;
            } else {
                fprintf(stderr, "[pearl] %s mine_attempt failed (rc=%d)\n",
                        cp_worker_backend_name(), found);
                rc = CP_JOB_ERROR;
            }
            fflush(stdout);
            cp_fee_note_tiles(scan_tiles);
            goto job_done;
        }

        if (found == 0) {
            if (attempts % 5 == 0) {
                double sec = cp_now_sec() - t_attempts0;
                if (sec < 1e-3) {
                    sec = 1e-3;
                }
                char mac_buf[32];
                cp_pp_fmt_mac_rate(cp_pp_mac_rate_from_tiles(tiles_scanned_total, sec), mac_buf,
                                   sizeof(mac_buf));
                printf("[pearl] attempts=%llu (%.2f/s) %s (cumulative avg, prep included)\n",
                       (unsigned long long)attempts, (double)attempts / sec, mac_buf);
                fflush(stdout);
            }
            /* Matrix finished with no hit — update fee debt after completion logs. */
            cp_fee_note_tiles(scan_tiles);
            nonce++;
            continue;
        }

        /* Hit: log on the mining thread before fee accounting / proof enqueue. */
        printf("[pearl] %s hit nonce=%llu t_rows=%d t_cols=%d - building proof (async)...\n",
               cp_worker_backend_name(), (unsigned long long)nonce, t_rows, t_cols);
        fflush(stdout);

        if (cp_job_should_cancel()) {
            printf("[pearl] job cancelled after %s hit (stale)\n", cp_worker_backend_name());
            fflush(stdout);
            cp_fee_note_tiles(scan_tiles);
            rc = CP_JOB_CANCELLED;
            goto job_done;
        }

        if (!g_share_queue) {
            fprintf(stderr, "[pearl] share queue unavailable\n");
            cp_fee_note_tiles(scan_tiles);
            rc = CP_JOB_ERROR;
            goto job_done;
        }

        {
            const double now_hit = cp_now_sec();
            double interval_sec = now_hit - t_prev_share;
            if (interval_sec < 1e-3) {
                interval_sec = 1e-3;
            }
            const uint64_t tiles_since_prev = tiles_scanned_total - tiles_at_prev_share;

            if (share_witness) {
                CpShareWitness *witness = NULL;
                if (cp_worker_fetch_share_witness(t_rows, t_cols, cp_worker_proof_tile_layout(),
                                                  &witness) != 0) {
                    fprintf(stderr, "[pearl] failed to fetch share witness nonce=%llu\n",
                            (unsigned long long)nonce);
                    cp_fee_note_tiles(scan_tiles);
                    rc = CP_JOB_ERROR;
                    goto job_done;
                }
                const CpShareHit hit = {nonce, t_rows, t_cols, tiles_since_prev, interval_sec, 0};
                if (cp_share_queue_enqueue_witness(g_share_queue, &hit, header, hlen, job_id,
                                                   target_hex, &witness) != 0) {
                    cp_share_witness_free(witness);
                    fprintf(stderr, "[pearl] failed to enqueue share nonce=%llu\n",
                            (unsigned long long)nonce);
                    cp_fee_note_tiles(scan_tiles);
                    rc = CP_JOB_ERROR;
                    goto job_done;
                } else {
                    tiles_at_prev_share = tiles_scanned_total;
                    t_prev_share = now_hit;
                    if (g_mock) {
                        printf("[mock] first share enqueued (nonce=%llu); waiting for proof/verify\n",
                               (unsigned long long)nonce);
                        fflush(stdout);
                        cp_fee_note_tiles(scan_tiles);
                        rc = CP_JOB_NONE;
                        goto job_done;
                    }
                }
                cp_fee_note_tiles(scan_tiles);
                nonce++;
                continue;
            }

            if (g_share_queue) {
                cp_share_queue_reclaim_matrices(g_share_queue, &h_Ap_global,
                                               handoff_bt ? &h_BpT_global : NULL);
            }
            if (!h_Ap_global || (handoff_bt && !h_BpT_global)) {
                fprintf(stderr, "[pearl] host matrix buffers missing before proof handoff\n");
                cp_fee_note_tiles(scan_tiles);
                rc = CP_JOB_ERROR;
                goto job_done;
            }
            if (defer_host_reclaim) {
                if (cp_worker_fetch_share_signals(
                            h_Ap_global, handoff_bt ? h_BpT_global : NULL) != 0) {
                    fprintf(stderr, "[pearl] failed to fetch signal matrices nonce=%llu\n",
                            (unsigned long long)nonce);
                    cp_fee_note_tiles(scan_tiles);
                    rc = CP_JOB_ERROR;
                    goto job_done;
                }
            }
            /* proxy: each remote worker mines its own shape; prove at the hit's */
            int hit_m = g_m_active;
            int hit_n = g_n_active;
            cp_worker_hit_shape(&hit_m, &hit_n);
            const CpShareHit hit = {nonce,
                                    t_rows,
                                    t_cols,
                                    tiles_since_prev,
                                    interval_sec,
                                    handoff_bt,
                                    hit_m != g_m_active || hit_n != g_n_active ? hit_m : 0,
                                    hit_m != g_m_active || hit_n != g_n_active ? hit_n : 0,
                                    cp_worker_hit_bt()};
            if (cp_share_queue_enqueue_hit(g_share_queue, &hit, header, hlen, job_id, target_hex,
                                           &h_Ap_global, szAp, &h_BpT_global, szBpT) != 0) {
                fprintf(stderr, "[pearl] failed to enqueue share nonce=%llu\n",
                        (unsigned long long)nonce);
                cp_fee_note_tiles(scan_tiles);
                rc = CP_JOB_ERROR;
                goto job_done;
            } else {
                tiles_at_prev_share = tiles_scanned_total;
                t_prev_share = now_hit;
                if (g_mock) {
                    printf("[mock] first share enqueued (nonce=%llu); waiting for proof/verify\n",
                           (unsigned long long)nonce);
                    fflush(stdout);
                    cp_fee_note_tiles(scan_tiles);
                    rc = CP_JOB_NONE;
                    goto job_done;
                }
            }
        }

        cp_fee_note_tiles(scan_tiles);
        nonce++;
    }

job_done:
    cp_worker_end_job();
    if (g_share_queue) {
        cp_share_queue_end_job(g_share_queue);
        cp_share_queue_reclaim_matrices(g_share_queue, &h_Ap_global, &h_BpT_global);
    }
    free(h_A_scan);
    free(h_B_scan);
    if (using_8x8) {
        cp_worker_set_cuda_mma(CP_CUDA_MMA_ONCHIP_8X20);
        pearl_set_onchip_8x20(1);
    }
    /* A failure caused by the cancellation itself is not a backend error. */
    if (cp_job_should_cancel() && rc != CP_JOB_FEE_SWITCH) rc = CP_JOB_CANCELLED;
    cp_job_mine_end();
    if (cp_pool_conn_lost()) {
        return CP_JOB_CANCELLED;
    }
    return rc;
}

int cp_mine_mock(void)
{
    /* Fixed legal stratum-style job id + deterministic 76-byte incomplete header. */
    static const char k_mock_job_id[] = "00000000-0000-4000-8000-000000000001";
    uint8_t header[INCOMPLETE_HEADER_BYTES];
    memset(header, 0, sizeof(header));
    /* Minimal non-zero fields so the blob is not all-zero (version + tag). */
    header[0] = 0x01;
    header[1] = 0x00;
    header[2] = 0x00;
    header[3] = 0x00;
    memcpy(header + 4, "CPMOCK", 6);
    header[10] = 0x01; /* mock revision */

    /* Mock difficulty → pool target (same path as mining.set_difficulty). */
    const double mock_diff = cp_resolve_mock_diff(0);
    uint32_t tgt[8];
    cp_mock_target_from_difficulty(mock_diff, tgt);
    char target_hex[65];
    cp_le_words_to_be_target_hex(tgt, target_hex);

    printf("[mock] job_id=%s (offline, no pool)\n", k_mock_job_id);
    printf("[mock] difficulty=%.1f target=%.16s... cert_version=%u%s\n",
           mock_diff, target_hex, (unsigned)g_cert_version,
           g_cert_version_forced ? " (forced)" : "");
    printf("[mock] mining until first share + zk-pow verify...\n");
    fflush(stdout);

    const int rc = cp_mine_job(header, INCOMPLETE_HEADER_BYTES, k_mock_job_id, target_hex, tgt,
                               g_cert_version, -1, NULL);
    const int outcome = cp_mine_last_share_outcome();
    cp_mine_free_host_buffers();
    cp_worker_shutdown();

    if(rc == CP_JOB_CANCELLED){
        fprintf(stderr, "[mock] cancelled before share\n");
        return 1;
    }
    if(rc == CP_JOB_ERROR){
        fprintf(stderr, "[mock] FAIL: backend or resource failure\n");
        return 1;
    }
    if(outcome == CP_SHARE_OUTCOME_OK){
        printf("[mock] PASS: first share built and verified\n");
        fflush(stdout);
        return 0;
    }
    if(outcome == CP_SHARE_OUTCOME_NONE){
        fprintf(stderr, "[mock] FAIL: no share produced\n");
    } else if(outcome == CP_SHARE_OUTCOME_VERIFY_FAIL){
        fprintf(stderr, "[mock] FAIL: share verify failed\n");
    } else if(outcome == CP_SHARE_OUTCOME_PROOF_FAIL){
        fprintf(stderr, "[mock] FAIL: proof build failed\n");
    } else {
        fprintf(stderr, "[mock] FAIL: share outcome=%d\n", outcome);
    }
    return 1;
}
