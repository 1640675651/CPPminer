#pragma once
#include <stddef.h>
#include <stdint.h>

extern "C" {
struct CpFp8GatewayJob;
struct CpFp8JobData {
    uint8_t header[76];
    uint8_t parent[108];
    uint8_t target_le[32];
};

/* A snapshot of the exact job returned by getMiningInfo, including its share target. */
CpFp8GatewayJob *cp_fp8_gateway_fetch(const char *host, uint16_t port, CpFp8JobData *data,
                                     char *error, size_t error_size);
/* 1 = queued by gateway, 0 = rejected by gateway, -1 = delivery unconfirmed. */
int cp_fp8_gateway_submit(const CpFp8GatewayJob *job, const uint8_t *proof, size_t proof_size,
                          char *error, size_t error_size);
void cp_fp8_gateway_free(CpFp8GatewayJob *job);
}
