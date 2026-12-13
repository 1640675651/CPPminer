#ifndef CP_FP8_PREP_H
#define CP_FP8_PREP_H

#include <stdint.h>

/* Host transcript for a dense V4 B200 attempt with zero signals in all scanned
 * rows and BF16 unit block scales. The commitment includes a fresh unscanned
 * A row. The CUDA backend consumes only these fixed-size inputs per nonce. */
typedef struct CpFp8PrepInput {
    uint8_t a_line_key[32];   /* BLAKE3 noise-line subkey under seedA for E_A */
    uint8_t b_line_key[32];   /* Subkey under seedB for E_B, F_A and F_B */
    uint8_t jackpot_key[32];
    uint8_t bound_le[32];     /* Inclusive, scaled by h*w*k */
    float beta;               /* V4 zero-row scale, decoded from BF16 */
    float scaled_rms;         /* alpha times the floored zero-row L2 */
    uint8_t strip_threshold;  /* Positive E4M3 magnitude code */
    uint8_t strip_exp;        /* Biased exponent field before shifting by 3 */
} CpFp8PrepInput;

/* Scanned A rows contain +1 in the first half of K, B rows in the second.
 * base contains the noise and strip constants for these rows. signal_scale
 * is the upstream alpha times the unit block scale on an active cell. */
typedef struct CpFp8HalfPrepInput {
    CpFp8PrepInput base;
    float signal_scale;
} CpFp8HalfPrepInput;

#endif
