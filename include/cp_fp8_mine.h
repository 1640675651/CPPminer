#pragma once
#include "cp_options.h"
#include "cp_worker.h"

int cp_fp8_mine(const CpOptions& options);

/* 1 if this build's FP8 scan for `backend` can run on options.devs[0] (probes the
 * device without scanning), else 0. Used for implicit backend selection. */
int cp_fp8_backend_usable(const CpOptions& options, CpBackendId backend);
