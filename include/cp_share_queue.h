#ifndef CP_SHARE_QUEUE_H
#define CP_SHARE_QUEUE_H

#include <stddef.h>
#include <stdint.h>

#include "cp_share_witness.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpShareQueue CpShareQueue;

typedef struct CpShareJobCtx {
    int sock;
    int *msg_id;
    int m;
    int n;
    uint32_t cert_version;
    const char *hdr_path;
    const char *proof_path;
    /* Every byte of the signal B^T when the proof has no B^T buffer (0 = zero-B, 64 = CPU
     * constant-64). */
    int bt_fill;
} CpShareJobCtx;

typedef struct CpShareHit {
    uint64_t nonce;
    int t_rows;
    int t_cols;
    /* Tiles scanned since the previous share (or job start for the first). */
    uint64_t tiles_since_prev;
    /* Wall seconds since the previous share (or job start for the first). */
    double interval_sec;
    /* If non-zero, also hand off B (bt_io). Zero-B GPU paths leave B shared as zeros. */
    int handoff_bt;
    /* Proven shape of this hit when it differs from the job's (proxy workers each choose one);
     * 0 = use CpShareJobCtx m / n. */
    int m;
    int n;
    /* Borrowed signal B^T for this proof (kept alive by the backend until shutdown), or NULL for
     * the usual one (handed-off B^T, else the shared h_BpT_global). Proxy const64 hits. */
    const int8_t *bt_shared;
} CpShareHit;

/* Last processed share outcome (after end_job / drain). */
#define CP_SHARE_OUTCOME_NONE         0
#define CP_SHARE_OUTCOME_OK           1
#define CP_SHARE_OUTCOME_PROOF_FAIL  (-1)
#define CP_SHARE_OUTCOME_VERIFY_FAIL (-2)
#define CP_SHARE_OUTCOME_DROPPED     (-3)

CpShareQueue *cp_share_queue_create(int max_depth);
void cp_share_queue_destroy(CpShareQueue *q);

void cp_share_queue_begin_job(CpShareQueue *q, const CpShareJobCtx *ctx, const char *job_key);
void cp_share_queue_end_job(CpShareQueue *q);
int cp_share_queue_last_outcome(const CpShareQueue *q);

/*
 * Hands off host signal matrices to the proof worker (no memcpy).
 * Takes ownership of *a_io (required) and *bt_io when hit->handoff_bt.
 * Sets handed-off pointers to NULL. Blocks if a prior handoff is still in use
 * (single-slot / depth-1 ownership).
 */
int cp_share_queue_enqueue_hit(CpShareQueue *q, const CpShareHit *hit, const uint8_t *header,
                               int hlen, const char *job_id, const char *target_hex,
                               int8_t **a_io, size_t sz_a, int8_t **bt_io, size_t sz_bt);

/*
 * Hands off a device-derived proof witness instead of host matrices (hit->handoff_bt ignored).
 * Takes ownership of *witness_io and sets it to NULL on success.
 */
int cp_share_queue_enqueue_witness(CpShareQueue *q, const CpShareHit *hit, const uint8_t *header,
                                   int hlen, const char *job_id, const char *target_hex,
                                   CpShareWitness **witness_io);

/*
 * Waits until any loaned matrices are returned, then restores them into *a_io / *bt_io
 * when those pointers are NULL. No-op if the miner already holds the buffers.
 */
void cp_share_queue_reclaim_matrices(CpShareQueue *q, int8_t **a_io, int8_t **bt_io);

#ifdef __cplusplus
}
#endif

#endif /* CP_SHARE_QUEUE_H */
