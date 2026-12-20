#ifndef PEARL_SG_SCAN_H
#define PEARL_SG_SCAN_H
#include <stdint.h>

typedef enum { SG_ANY, SG_CONST64, SG_SPARSE1 } sg_profile;
/* Lease limit advertised by the worker. The host can split larger attempts. */
#define SG_MAX_UNITS 65536u

typedef struct {
    char work[33];
    sg_profile profile;
    uint32_t m, n, first, count;
    uint8_t signal_seed[8], a_noise[32], b_noise[32], bound_be[32];
} assignment;

typedef struct sg_engine sg_engine;
sg_engine *sg_open(void);
void sg_close(sg_engine *engine);
/* control returns 0 to continue, 1 for cancellation, -1 for a session error.
 * emit returns zero on success. prefix counts only fully scanned leading units. */
int sg_scan(sg_engine *engine, const assignment *work, int (*control)(void *),
            int (*emit)(void *, uint32_t), void *user, uint32_t *prefix);
#endif
