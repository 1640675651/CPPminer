struct NoiseLineKey { uint8_t bytes[32]; };
struct RowQuant {
    float beta;
    uint8_t threshold;
    uint8_t exponent;
    float signal_scale;
};

bool valid_quantization(const CpFp8PrepInput& input, float signal_scale, bool poshalf)
{
    return input.beta > 0 && isfinite(input.beta) && input.scaled_rms >= 4 && isfinite(input.scaled_rms) &&
           input.strip_exp <= 15 && input.strip_threshold <= 126 &&
           (!poshalf || (signal_scale > 0 && isfinite(signal_scale)));
}

__device__ __forceinline__ float bf16_rn(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Upstream sample_line in v4/api/noise.rs. Each address hashes a full 64-byte
// block under the noise-line subkey; the first eight output words are rank 32.
__global__ void noise_lines(NoiseLineKey key, uint8_t side, uint8_t factor,
                            uint32_t count, uint8_t* lines)
{
    const uint32_t line = blockIdx.x * blockDim.x + threadIdx.x;
    if(line >= count) return;
    uint8_t block[64] = {};
    block[0] = side;
    block[1] = factor;
    d_b3_store32(block + 2, line);
    uint32_t words[8];
    d_b3_key_words(key.bytes, words);
    d_b3_compress_in_place(words, block, 64, 0,
                           D_B3_KEYED | D_B3_CHUNK_START | D_B3_CHUNK_END | D_B3_ROOT);

    uint32_t sum = 0;
#pragma unroll
    for(int j = 0; j < 32; ++j){
        const int magnitude = 1 + ((words[j / 4] >> (8 * (j % 4))) & 127);
        sum += magnitude * magnitude;
    }
    // sum <= 2^19; sum*1024 is exactly representable as FP32. A square root
    // just below an integer can round up, so check before using the floor.
    const uint32_t square = sum * 1024;
    uint32_t root = __float2uint_rz(__fsqrt_rn(float(square)));
    if(root * root > square) --root;
    const float scale = bf16_rn(__fdiv_rn(8192.0f, bf16_rn(float(root))));
#pragma unroll
    for(int word = 0; word < 8; ++word){
        uint32_t packed = 0;
#pragma unroll
        for(int j = 0; j < 4; ++j){
            const uint8_t draw = uint8_t(words[word] >> (8 * j));
            const int mag = (draw & 127) + 1;
            const float entry = bf16_rn(float(draw & 128 ? -mag : mag) * scale);
            packed |= uint32_t(__nv_cvt_float_to_fp8(entry, __NV_SATFINITE, __NV_E4M3)) << (8 * j);
        }
        reinterpret_cast<uint32_t*>(lines)[size_t(line) * 8 + word] = packed;
    }
}

__device__ __forceinline__ uint8_t strip_code(float mixed, bool coin, RowQuant q)
{
    const uint8_t code = __nv_cvt_float_to_fp8(mixed, __NV_SATFINITE, __NV_E4M3);
    if(coin && (code & 127) < q.threshold)
        return (code & 0x87) | (q.exponent << 3) | 1;
    return code;
}


struct Lottery {
    uint8_t key[32];
    uint8_t target[32];
};


__device__ bool wins(const uint32_t digest[8], const uint8_t target[32])
{
    for(int i = 7; i >= 0; --i){
        const uint32_t bound = d_b3_load32(target + 4 * i);
        if(digest[i] != bound) return digest[i] < bound;
    }
    return true;
}


template<typename T> struct DeviceBuffer {
    T* ptr = nullptr;
    size_t capacity = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer(){ if(ptr) cudaFree(ptr); }

    cudaError_t reserve(size_t count)
    {
        if(count <= capacity) return cudaSuccess;
        if(ptr){
            const cudaError_t rc = cudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
            if(rc != cudaSuccess) return rc;
        }
        const cudaError_t rc = cudaMalloc(&ptr, count * sizeof(T));
        if(rc == cudaSuccess) capacity = count;
        return rc;
    }
};

int fail(char* error, size_t size, const char* message, int code = CP_FP8_CUDA_ERROR)
{
    if(error && size) snprintf(error, size, "%s", message);
    return code;
}

#define FP8_CHECK(call) do { \
    cudaError_t rc = (call); \
    if(rc != cudaSuccess){ \
        if(error && error_size) snprintf(error, error_size, "%s: %s", #call, cudaGetErrorString(rc)); \
        return CP_FP8_CUDA_ERROR; \
    } \
} while(0)

// A completed layout.txt marks a complete pair. Create the directory exclusively
// so another process or a retry cannot overwrite an existing capture.
void dump_operands(const char* directory, const uint8_t* a, const uint8_t* bt,
                   uint32_t m, uint32_t n, uint32_t k, bool permuted,
                   const uint8_t key[32], const uint8_t target[32])
{
    namespace fs = std::filesystem;
    const fs::path dir(directory);
    if(!fs::create_directory(dir)) throw std::runtime_error("capture directory already exists");
    std::vector<uint8_t> buffer(4 * 1024 * 1024);
    auto write_operand = [&](const char* name, const uint8_t* device, size_t bytes){
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(dir / name, std::ios::binary);
        for(size_t offset = 0; offset < bytes; ){
            const size_t chunk = (std::min)(buffer.size(), bytes - offset);
            const auto rc = cudaMemcpy(buffer.data(), device + offset, chunk, cudaMemcpyDeviceToHost);
            if(rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
            out.write(reinterpret_cast<const char*>(buffer.data()), chunk);
            offset += chunk;
        }
        out.close();
    };
    const uint32_t b_rows = permuted ? (n + 63u) & ~63u : n;
    write_operand("A.bin", a, size_t(m) * k);
    write_operand("B.bin", bt, size_t(b_rows) * k);

    std::ofstream layout;
    layout.exceptions(std::ios::badbit | std::ios::failbit);
    layout.open(dir / "layout.tmp");
    layout << "M=" << m << "\nN=" << n << "\nK=" << k
           << "\nformat=E4M3\nrow_stride_bytes=" << k << "\nA_order=row-major"
           << "\nB_physical_rows=" << b_rows << "\nB_order="
           << (permuted ? "permuted-64 (physical 8*j+2*t+b holds logical 16*t+2*j+b)"
                                : "row-major") << '\n';
    auto hex = [&](const char* name, const uint8_t* bytes){
        constexpr char digits[] = "0123456789abcdef";
        layout << name << '=';
        for(size_t i = 0; i < 32; ++i) layout << digits[bytes[i] >> 4] << digits[bytes[i] & 15];
        layout << '\n';
    };
    hex("jackpot_key", key);
    hex("target_le", target);
    layout.close();
    fs::rename(dir / "layout.tmp", dir / "layout.txt");
}


int dump_once(bool& checked, const uint8_t* a, const uint8_t* b, uint32_t m, uint32_t n, uint32_t k,
              bool permuted, const uint8_t* key, const uint8_t* bound, char* error, size_t error_size)
{
    if(checked) return CP_FP8_CUDA_OK;
    const char* dir = std::getenv("CP_FP8_DUMP_DIR");
    if(dir && *dir){
        try {
            dump_operands(dir, a, b, m, n, k, permuted, key, bound);
        } catch(const std::exception& e){
            if(error && error_size) snprintf(error, error_size, "writing FP8 dump to %s: %s", dir, e.what());
            return CP_FP8_CUDA_ERROR;
        }
    }
    checked = true;
    return CP_FP8_CUDA_OK;
}
