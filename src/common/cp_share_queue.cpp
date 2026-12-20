#include "cp_share_queue.h"

#include "cp_config.h"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_pool.h"
#include "cp_proof.h"
#include "cp_state.h"
#include "cp_share_witness.h"
#include "cp_util.h"
#include "cp_worker.h"
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
#include "cp_cpu_affinity.h"
#endif

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

namespace {

struct ShareSnapshot {
    uint64_t nonce = 0;
    int t_rows = -1;
    int t_cols = -1;
    uint64_t tiles_since_prev = 0;
    double interval_sec = 0.0;
    int m = 0; /* proven shape when it differs from the job's (CpShareHit), else 0 */
    int n = 0;

    char job_key[320]{};
    char job_id[128]{};
    char target_hex[80]{};
    uint8_t header[INCOMPLETE_HEADER_BYTES]{};
    int header_len = 0;

    int8_t *a_sig = nullptr;
    size_t sz_a = 0;
    int8_t *bt_sig = nullptr;
    size_t sz_bt = 0;
    int bt_owned = 0;
    const int8_t *bt_shared = nullptr; /* borrowed B^T (CpShareHit.bt_shared) */
    /* Set instead of a_sig/bt_sig when the backend proves from device sub-roots. */
    CpShareWitness *witness = nullptr;
};

/* Verify from memory: the header the share was mined with and the proof just built. (Reading them
 * back from pp_header.bin / pp_proof.b64 raced with other miners sharing the working directory.) */
static int verify_proof(const uint8_t *header, int header_len, const char *target_hex,
                        const char *b64, size_t b64_len, uint32_t cert_version) {
    uint8_t target_be[32];
    char errbuf[4096];

    if (!target_hex || !target_hex[0]) {
        return -1;
    }
    if (header_len != INCOMPLETE_HEADER_BYTES) {
        fprintf(stderr, "verify: header must be %d bytes\n", INCOMPLETE_HEADER_BYTES);
        return -1;
    }
    if (cp_hex_to_bytes(target_hex, target_be, 32) != 32) {
        fprintf(stderr, "verify: invalid target hex\n");
        return -1;
    }

    errbuf[0] = 0;
    if (cp_proof_verify(header, (size_t)header_len, (const uint8_t *)b64, b64_len, target_be,
                        cert_version, errbuf, sizeof(errbuf)) != 0) {
        fprintf(stderr, "verify FAIL: %s\n", errbuf[0] ? errbuf : "unknown");
        return -1;
    }
    return 0;
}

struct CpShareQueueImpl {
    explicit CpShareQueueImpl(int max_depth_in) : max_depth(max_depth_in > 0 ? max_depth_in : 1) {}

    const int max_depth;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<ShareSnapshot *> pending;
    std::thread worker;
    bool shutdown = false;
    bool job_active = false;
    int in_flight = 0;
    /* Single-slot handoff: matrices owned by proof until returned here. */
    bool matrices_loaned = false;
    int8_t *returned_a = nullptr;
    int8_t *returned_bt = nullptr;
    CpShareJobCtx job_ctx{};
    char job_key[320]{};
    std::atomic<int> last_outcome{CP_SHARE_OUTCOME_NONE};

    void worker_main();
    void process_snapshot(ShareSnapshot *snap);
    void return_snapshot_matrices(ShareSnapshot *snap);
    void set_outcome(int outcome);
};

/* Move snapshot matrices into the reclaim slot (or free on shutdown). Does not delete snap. */
void CpShareQueueImpl::return_snapshot_matrices(ShareSnapshot *snap) {
    if (!snap) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx);
    if (snap->a_sig) {
        if (shutdown) {
            cp_worker_free_host_signal_a(snap->a_sig);
        } else if (returned_a) {
            cp_worker_free_host_signal_a(returned_a);
            returned_a = snap->a_sig;
        } else {
            returned_a = snap->a_sig;
        }
        snap->a_sig = nullptr;
    }
    if (snap->bt_owned && snap->bt_sig) {
        if (shutdown) {
            free(snap->bt_sig);
        } else if (returned_bt) {
            free(returned_bt);
            returned_bt = snap->bt_sig;
        } else {
            returned_bt = snap->bt_sig;
        }
        snap->bt_sig = nullptr;
        snap->bt_owned = 0;
    }
    matrices_loaned = false;
    cv.notify_all();
}

static void share_snapshot_delete(ShareSnapshot *snap) {
    if (!snap) {
        return;
    }
    /* Matrices should already have been returned; free any leftovers. */
    cp_worker_free_host_signal_a(snap->a_sig);
    if (snap->bt_owned) {
        free(snap->bt_sig);
    }
    cp_share_witness_free(snap->witness);
    delete snap;
}

static const int8_t *share_bt_for_proof(const ShareSnapshot *snap) {
    if (snap->bt_shared) {
        return snap->bt_shared;
    }
    if (snap->bt_owned && snap->bt_sig) {
        return snap->bt_sig;
    }
    return h_BpT_global;
}

static const uint8_t *mining_cfg_for_layout(int tile_layout) {
    switch (tile_layout) {
    case CP_TILE_LAYOUT_ONCHIP_8X20:
        return PEARL_ONCHIP_8X20_CONFIG;
    case CP_TILE_LAYOUT_CUTLASS:
        return PEARL_CUTLASS_CONFIG;
    case CP_TILE_LAYOUT_CONTIGUOUS_8x8:
        return PEARL_CONTIGUOUS_8x8_CONFIG;
    case CP_TILE_LAYOUT_CONTIGUOUS_4x8:
        return PEARL_CONTIGUOUS_4x8_CONFIG;
    case CP_TILE_LAYOUT_CONTIGUOUS_16x16:
        return PEARL_CONTIGUOUS_16x16_CONFIG;
    case CP_TILE_LAYOUT_CONTIGUOUS_4x64:
        return PEARL_CONTIGUOUS_4x64_CONFIG;
    case CP_TILE_LAYOUT_CONTIGUOUS:
        return PEARL_CONTIGUOUS_CONFIG;
    default:
        return PEARL_SCATTERED_CONFIG;
    }
}

static int build_snapshot_proof(const ShareSnapshot *snap, const CpShareJobCtx &job_ctx,
                                char *b64, char *errbuf, size_t errcap) {
    const int m = snap->m > 0 ? snap->m : job_ctx.m;
    const int n = snap->n > 0 ? snap->n : job_ctx.n;
    const CpShareWitness *w = snap->witness;
    if (w) {
        const CpMatrixWitness a = {w->a_subroots, w->a_num_subroots, w->a_blocks,
                                   w->a_block_idx, w->a_num_blocks, w->a_root};
        const CpMatrixWitness bt = {w->bt_subroots, w->bt_num_subroots, w->bt_blocks,
                                    w->bt_blocks ? w->bt_block_idx : nullptr,
                                    w->bt_blocks ? w->bt_num_blocks : 0,
                                    w->bt_num_subroots ? w->bt_root : nullptr};
        return cp_proof_build_witness(snap->header, (size_t)snap->header_len,
                                      mining_cfg_for_layout(w->tile_layout), 52, &a, &bt,
                                      m, n, K_DIM, R_RANK, snap->t_rows,
                                      snap->t_cols, w->tile_layout, b64, PLAIN_PROOF_B64_MAX,
                                      errbuf, errcap);
    }
    const int tile_layout = cp_worker_proof_tile_layout();
    const int8_t *bt = share_bt_for_proof(snap);
    return cp_proof_build_fill(snap->header, (size_t)snap->header_len,
                               mining_cfg_for_layout(tile_layout), 52, snap->a_sig, bt,
                               bt ? 0 : job_ctx.bt_fill, m, n, K_DIM, R_RANK, snap->t_rows,
                               snap->t_cols, tile_layout, b64, PLAIN_PROOF_B64_MAX, errbuf,
                               errcap);
}

void CpShareQueueImpl::set_outcome(int outcome) {
    last_outcome.store(outcome);
}

void CpShareQueueImpl::process_snapshot(ShareSnapshot *snap) {
    if (!snap) {
        return;
    }

    if (!cp_job_key_matches(snap->job_key)) {
        printf("[pearl] stale share nonce=%llu dropped (job changed)\n",
               (unsigned long long)snap->nonce);
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_DROPPED);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    char *b64 = (char *)malloc(PLAIN_PROOF_B64_MAX);
    if (!b64) {
        fprintf(stderr, "[pearl] OOM proof b64 buffer (nonce=%llu)\n",
                (unsigned long long)snap->nonce);
        set_outcome(CP_SHARE_OUTCOME_PROOF_FAIL);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    char errbuf[512];
    errbuf[0] = 0;
    const double proof_started = cp_now_sec();
    const int prc = build_snapshot_proof(snap, job_ctx, b64, errbuf, sizeof(errbuf));
    const double proof_build_sec = cp_now_sec() - proof_started;
    if (prc != 0) {
        printf("[pearl] proof build failed (nonce=%llu): %s\n", (unsigned long long)snap->nonce,
               errbuf[0] ? errbuf : "unknown");
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_PROOF_FAIL);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    const int bn = (int)strlen(b64);
    if (bn < 32) {
        printf("[pearl] proof too short (%d) nonce=%llu\n", bn, (unsigned long long)snap->nonce);
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_PROOF_FAIL);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    /* Only --dry-run (and --mock) keeps the proof and its header on disk; a real run writes nothing. */
    if (g_dry_run) {
        if (!cp_write_file_bin(job_ctx.hdr_path, snap->header, (size_t)snap->header_len) ||
            !cp_write_file_bin(job_ctx.proof_path, b64, (size_t)bn)) {
            fprintf(stderr, "[pearl] dry-run: could not save %s / %s\n", job_ctx.hdr_path,
                    job_ctx.proof_path);
        }
    }

    if (!cp_job_key_matches(snap->job_key)) {
        printf("[pearl] stale share nonce=%llu dropped before verify/submit\n",
               (unsigned long long)snap->nonce);
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_DROPPED);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    double proof_verify_sec = 0.0;
    if (g_plain_verify && snap->target_hex[0]) {
        const double verify_started = cp_now_sec();
        if (verify_proof(snap->header, snap->header_len, snap->target_hex, b64, (size_t)bn,
                         job_ctx.cert_version) != 0) {
            printf("[pearl] verify failed (nonce=%llu cert_version=%u)\n",
                   (unsigned long long)snap->nonce, (unsigned)job_ctx.cert_version);
            fflush(stdout);
            set_outcome(CP_SHARE_OUTCOME_VERIFY_FAIL);
            free(b64);
            return_snapshot_matrices(snap);
            share_snapshot_delete(snap);
            return;
        }
        proof_verify_sec = cp_now_sec() - verify_started;
        printf("[pearl] verify OK (nonce=%llu cert_version=%u)\n",
               (unsigned long long)snap->nonce, (unsigned)job_ctx.cert_version);
        fflush(stdout);
    }

    printf("[pearl] proof timing: build=%.3fs verify=%.3fs\n",
           proof_build_sec, proof_verify_sec);

    double hs = cp_pp_mac_rate_from_tiles(snap->tiles_since_prev, snap->interval_sec);
    if (snap->interval_sec < 1e-3) {
        hs = cp_pp_mac_rate_from_tiles(snap->tiles_since_prev, 1e-3);
    }
    {
        char mac_buf[32];
        cp_pp_fmt_mac_rate(hs, mac_buf, sizeof(mac_buf));
        printf("[pearl] proof ready (%d chars) nonce=%llu %s (hs=%.0f)\n", bn,
               (unsigned long long)snap->nonce, mac_buf, hs);
    }
    fflush(stdout);

    /* Kryptex stratum v2: the authorize response said "type":"v2", so the proof goes
     * gzip-compressed (base64 of the gzip stream in the same plain_proof field).
     * Dry-run/mock also compress, to report what gzip buys on this backend. */
    const int pool_gzip = cp_pool_proof_gzip();
    char *gz_b64 = nullptr;
    if (pool_gzip || g_dry_run) {
        gz_b64 = (char *)malloc(PLAIN_PROOF_B64_MAX);
        if (gz_b64) {
            errbuf[0] = 0;
            const double gz_started = cp_now_sec();
            if (cp_proof_gzip_b64(b64, gz_b64, PLAIN_PROOF_B64_MAX, errbuf, sizeof(errbuf)) != 0) {
                printf("[pearl] proof gzip failed (nonce=%llu): %s%s\n",
                       (unsigned long long)snap->nonce, errbuf[0] ? errbuf : "unknown",
                       pool_gzip ? " - submitting plain base64" : "");
                free(gz_b64);
                gz_b64 = nullptr;
            } else {
                printf("[pearl] proof gzip: %d -> %zu chars (%.1fx, %.3fs)%s\n", bn,
                       strlen(gz_b64), (double)bn / (double)(strlen(gz_b64) ? strlen(gz_b64) : 1),
                       cp_now_sec() - gz_started,
                       pool_gzip ? "" : " (not submitted compressed: pool is not v2)");
            }
            fflush(stdout);
        }
    }
    const char *submit_b64 = (pool_gzip && gz_b64) ? gz_b64 : b64;

    if (g_dry_run) {
        printf("[pearl] dry-run: proof saved to %s (nonce=%llu)\n", job_ctx.proof_path,
               (unsigned long long)snap->nonce);
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_OK);
        free(gz_b64);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    if (!job_ctx.msg_id) {
        set_outcome(CP_SHARE_OUTCOME_OK);
        free(gz_b64);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    const int submit_id = (*job_ctx.msg_id)++;
    /* Track before sending: a reply processed before a late track() would leave the id
     * waiting and trip the reader's submit-reply watchdog on a healthy connection. */
    cp_pool_track_submit(submit_id);
    if (!cp_pool_send_plain_proof_submit(job_ctx.sock, submit_id, snap->job_id, submit_b64, hs)) {
        cp_pool_untrack_submit(submit_id);
        printf("[pearl] submit failed (nonce=%llu)\n", (unsigned long long)snap->nonce);
        fflush(stdout);
        set_outcome(CP_SHARE_OUTCOME_PROOF_FAIL);
        free(gz_b64);
        free(b64);
        return_snapshot_matrices(snap);
        share_snapshot_delete(snap);
        return;
    }

    printf("[net] plain_proof submit sent (nonce=%llu%s)\n", (unsigned long long)snap->nonce,
           submit_b64 == gz_b64 ? ", gzip" : "");
    cp_pool_log_share_submit_outcome(submit_id);
    fflush(stdout);

    set_outcome(CP_SHARE_OUTCOME_OK);
    free(gz_b64);
    free(b64);
    return_snapshot_matrices(snap);
    share_snapshot_delete(snap);
}

void CpShareQueueImpl::worker_main() {
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    cp_cpu_affinity_release_thread();
#endif
    for (;;) {
        ShareSnapshot *snap = nullptr;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&] { return shutdown || !pending.empty(); });
            if (shutdown && pending.empty()) {
                break;
            }
            snap = pending.front();
            pending.pop_front();
            in_flight++;
        }

        process_snapshot(snap);

        {
            std::lock_guard<std::mutex> lock(mtx);
            in_flight--;
            cv.notify_all();
        }
    }
}

} /* namespace */

struct CpShareQueue {
    CpShareQueueImpl impl;
    explicit CpShareQueue(int max_depth) : impl(max_depth) {}
};

extern "C" CpShareQueue *cp_share_queue_create(int max_depth) {
    auto *q = new (std::nothrow) CpShareQueue(max_depth);
    if (!q) {
        return nullptr;
    }
    q->impl.worker = std::thread(&CpShareQueueImpl::worker_main, &q->impl);
    return q;
}

extern "C" void cp_share_queue_destroy(CpShareQueue *q) {
    if (!q) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(q->impl.mtx);
        q->impl.shutdown = true;
    }
    q->impl.cv.notify_all();
    if (q->impl.worker.joinable()) {
        q->impl.worker.join();
    }
    while (!q->impl.pending.empty()) {
        ShareSnapshot *snap = q->impl.pending.front();
        q->impl.pending.pop_front();
        share_snapshot_delete(snap);
    }
    cp_worker_free_host_signal_a(q->impl.returned_a);
    free(q->impl.returned_bt);
    q->impl.returned_a = nullptr;
    q->impl.returned_bt = nullptr;
    delete q;
}

extern "C" void cp_share_queue_begin_job(CpShareQueue *q, const CpShareJobCtx *ctx,
                                         const char *job_key) {
    if (!q || !ctx || !job_key) {
        return;
    }
    std::lock_guard<std::mutex> lock(q->impl.mtx);
    q->impl.job_ctx = *ctx;
    strncpy(q->impl.job_key, job_key, sizeof(q->impl.job_key) - 1);
    q->impl.job_key[sizeof(q->impl.job_key) - 1] = '\0';
    q->impl.job_active = true;
    q->impl.last_outcome.store(CP_SHARE_OUTCOME_NONE);
}

extern "C" void cp_share_queue_end_job(CpShareQueue *q) {
    if (!q) {
        return;
    }
    std::unique_lock<std::mutex> lock(q->impl.mtx);
    q->impl.job_active = false;
    q->impl.cv.wait(lock, [&] {
        return q->impl.pending.empty() && q->impl.in_flight == 0 && !q->impl.matrices_loaned;
    });
}

extern "C" int cp_share_queue_last_outcome(const CpShareQueue *q) {
    if (!q) {
        return CP_SHARE_OUTCOME_NONE;
    }
    return q->impl.last_outcome.load();
}

extern "C" void cp_share_queue_reclaim_matrices(CpShareQueue *q, int8_t **a_io, int8_t **bt_io) {
    if (!q) {
        return;
    }
    std::unique_lock<std::mutex> lock(q->impl.mtx);
    q->impl.cv.wait(lock, [&] {
        if (q->impl.shutdown) {
            return true;
        }
        const bool need_a = a_io && !*a_io;
        const bool need_bt = bt_io && !*bt_io;
        if (!need_a && !need_bt) {
            return true;
        }
        if (need_a && q->impl.returned_a) {
            return true;
        }
        if (need_bt && q->impl.returned_bt) {
            return true;
        }
        /* Still waiting on proof to finish handoff. */
        if ((need_a || need_bt) && q->impl.matrices_loaned) {
            return false;
        }
        /* Nothing loaned and nothing to reclaim — caller must already hold buffers. */
        return true;
    });

    if (a_io && !*a_io && q->impl.returned_a) {
        *a_io = q->impl.returned_a;
        q->impl.returned_a = nullptr;
    }
    if (bt_io && !*bt_io && q->impl.returned_bt) {
        *bt_io = q->impl.returned_bt;
        q->impl.returned_bt = nullptr;
    }
}

static ShareSnapshot *new_snapshot(const CpShareQueue *q, const CpShareHit *hit,
                                   const uint8_t *header, int hlen, const char *job_id,
                                   const char *target_hex) {
    auto *snap = new (std::nothrow) ShareSnapshot();
    if (!snap) {
        return nullptr;
    }

    snap->nonce = hit->nonce;
    snap->t_rows = hit->t_rows;
    snap->t_cols = hit->t_cols;
    snap->tiles_since_prev = hit->tiles_since_prev;
    snap->interval_sec = hit->interval_sec;
    snap->m = hit->m;
    snap->n = hit->n;
    snap->bt_shared = hit->bt_shared;

    strncpy(snap->job_id, job_id, sizeof(snap->job_id) - 1);
    snap->job_id[sizeof(snap->job_id) - 1] = '\0';
    strncpy(snap->job_key, q->impl.job_key, sizeof(snap->job_key) - 1);
    snap->job_key[sizeof(snap->job_key) - 1] = '\0';
    if (target_hex) {
        strncpy(snap->target_hex, target_hex, sizeof(snap->target_hex) - 1);
        snap->target_hex[sizeof(snap->target_hex) - 1] = '\0';
    }

    const size_t hdr_copy = (size_t)hlen < sizeof(snap->header) ? (size_t)hlen : sizeof(snap->header);
    memcpy(snap->header, header, hdr_copy);
    snap->header_len = (int)hdr_copy;
    return snap;
}

extern "C" int cp_share_queue_enqueue_witness(CpShareQueue *q, const CpShareHit *hit,
                                              const uint8_t *header, int hlen,
                                              const char *job_id, const char *target_hex,
                                              CpShareWitness **witness_io) {
    if (!q || !hit || !header || hlen <= 0 || !job_id || !witness_io || !*witness_io) {
        return -1;
    }
    ShareSnapshot *snap = new_snapshot(q, hit, header, hlen, job_id, target_hex);
    if (!snap) {
        return -1;
    }
    {
        std::unique_lock<std::mutex> lock(q->impl.mtx);
        if (!q->impl.job_active || q->impl.shutdown) {
            delete snap;
            return -1;
        }
        q->impl.cv.wait(lock, [&] {
            return q->impl.shutdown ||
                   ((int)q->impl.pending.size() < q->impl.max_depth && q->impl.in_flight == 0);
        });
        if (q->impl.shutdown || !q->impl.job_active) {
            delete snap;
            return -1;
        }
        snap->witness = *witness_io;
        *witness_io = nullptr;
        q->impl.pending.push_back(snap);
    }
    q->impl.cv.notify_one();
    return 0;
}

extern "C" int cp_share_queue_enqueue_hit(CpShareQueue *q, const CpShareHit *hit,
                                          const uint8_t *header, int hlen, const char *job_id,
                                          const char *target_hex, int8_t **a_io, size_t sz_a,
                                          int8_t **bt_io, size_t sz_bt) {
    if (!q || !hit || !header || hlen <= 0 || !job_id || !a_io || !*a_io || sz_a == 0) {
        return -1;
    }
    if (hit->handoff_bt && (!bt_io || !*bt_io || sz_bt == 0)) {
        return -1;
    }

    ShareSnapshot *snap = new_snapshot(q, hit, header, hlen, job_id, target_hex);
    if (!snap) {
        return -1;
    }
    snap->sz_a = sz_a;
    snap->sz_bt = sz_bt;

    {
        std::unique_lock<std::mutex> lock(q->impl.mtx);
        if (!q->impl.job_active || q->impl.shutdown) {
            delete snap;
            return -1;
        }
        /* Depth-1 ownership: wait until prior handoff is fully returned and queue has room. */
        q->impl.cv.wait(lock, [&] {
            return q->impl.shutdown ||
                   (!q->impl.matrices_loaned && (int)q->impl.pending.size() < q->impl.max_depth &&
                    q->impl.in_flight == 0);
        });
        if (q->impl.shutdown || !q->impl.job_active) {
            delete snap;
            return -1;
        }

        /* If a prior proof returned buffers that mining never reclaimed, reclaim into I/O
         * pointers first — but we are about to hand off the caller's current buffers. Any
         * stale returned_* would leak; free them (miner should have reclaimed already). */
        if (q->impl.returned_a) {
            cp_worker_free_host_signal_a(q->impl.returned_a);
            q->impl.returned_a = nullptr;
        }
        if (q->impl.returned_bt) {
            free(q->impl.returned_bt);
            q->impl.returned_bt = nullptr;
        }

        snap->a_sig = *a_io;
        *a_io = nullptr;
        if (hit->handoff_bt) {
            snap->bt_sig = *bt_io;
            *bt_io = nullptr;
            snap->bt_owned = 1;
        }

        q->impl.matrices_loaned = true;
        q->impl.pending.push_back(snap);
    }
    q->impl.cv.notify_one();
    return 0;
}
