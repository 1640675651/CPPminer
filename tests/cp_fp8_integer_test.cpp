#include "cp_fp8_digest_fixture.h"

extern const CpFp8CudaOps cp_fp8_integer_ops;

int main()
{
    const char* ordinal = std::getenv("CP_FP8_TEST_DEVICE");
    if(!ordinal){
        std::puts("Set CP_FP8_TEST_DEVICE to a CUDA GPU with INT8 tensor cores.");
        return 77;
    }
    char* end;
    const long device = std::strtol(ordinal, &end, 10);
    if(end == ordinal || *end || device < 0 || device > INT32_MAX) return 1;
    if(!check_poshalf(int(device), cp_fp8_integer_ops)) return 1;
    std::puts("Integer FP8 preparation, edge tiles, cache invalidation and V4 digest fixtures passed.");
    return 0;
}
