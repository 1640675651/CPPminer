#ifndef CP_FP8_FFI_H
#define CP_FP8_FFI_H

#include <stddef.h>
#include <stdint.h>
#include "cp_fp8_prep.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpFp8Attempt CpFp8Attempt;
typedef struct CpFp8ScanInput {
    /* Host arrays owned by the attempt, row-major E4M3, m*k and n*k bytes. */
    const uint8_t *a;
    const uint8_t *b;
    uint8_t jackpot_key[32]; /* BLAKE3 keyed hash of the 64-byte lottery message */
    uint8_t bound_le[32];    /* inclusive target, already scaled by h*w*k */
} CpFp8ScanInput;

/* Prepare a dense B200 attempt with the immediate parent, rank 32 and 1024-byte leaves.
 * Pass the original wire headers (76, 108 bytes), or NULL for both to use the
 * deterministic offline job. An optional 32-byte little-endian target overrides
 * the header's target for share acceptance, without changing the committed header.
 * m and n are row counts, h and w are the lottery tile dimensions. */
CpFp8Attempt *cp_fp8_prepare(const uint8_t *header76, const uint8_t *parent108,
                            const uint8_t *target_le32, uint64_t nonce,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                            CpFp8ScanInput *out, char *err, size_t cap);

/* Use absolute tile origins. 1 returns a verified canonical PlainProofV4, 0 means
 * the valid tile failed policy or target, -1 indicates an error (including a
 * GPU/CPU digest mismatch). The raw, unencoded proof bytes
 * are borrowed until the next cp_fp8_prove on this attempt or cp_fp8_free. */
int cp_fp8_prove(CpFp8Attempt *attempt, uint32_t row, uint32_t col, const uint8_t gpu_digest[32],
                const uint8_t **proof, size_t *len, char *err, size_t cap);
void cp_fp8_free(CpFp8Attempt *attempt);

/* Same header, target, verification and proof ownership rules as above. m is
 * the number of scanned A rows; a final unscanned entropy row makes the
 * commitment and lottery different for each nonce. */
typedef struct CpFp8ConstantAttempt CpFp8ConstantAttempt;
CpFp8ConstantAttempt *cp_fp8_prepare_constant(const uint8_t *header76, const uint8_t *parent108,
                                              const uint8_t *target_le32, uint64_t nonce,
                                              uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                              CpFp8PrepInput *out, char *err, size_t cap);
/* Same ownership and proof API. Scanned rows contain signed +1 in the
 * first half of A, second half of B, and zero elsewhere, with BF16 unit scales. */
CpFp8ConstantAttempt *cp_fp8_prepare_poshalf(const uint8_t *header76, const uint8_t *parent108,
                                            const uint8_t *target_le32, uint64_t nonce,
                                            uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                            CpFp8HalfPrepInput *out, char *err, size_t cap);
/* The optional accelerator supplies the immutable values and scales trees.
 * The Rust worker retains their hashes for proof openings and nonce updates. */
CpFp8ConstantAttempt *cp_fp8_prepare_resident(const uint8_t *header76, const uint8_t *parent108,
                                              const uint8_t *target_le32, uint64_t nonce,
                                              uint32_t m, uint32_t n, uint32_t k, uint32_t h, uint32_t w,
                                              int poshalf, CpFp8BuildCommitment build_commitment, int device,
                                              CpFp8HalfPrepInput *out, char *err, size_t cap);
int cp_fp8_prove_constant(CpFp8ConstantAttempt *attempt, uint32_t row, uint32_t col,
                          const uint8_t gpu_digest[32], const uint8_t **proof, size_t *len,
                          char *err, size_t cap);
void cp_fp8_free_constant(CpFp8ConstantAttempt *attempt);

#ifdef __cplusplus
}
#endif
#endif
