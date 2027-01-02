// Compare both bytes of Krater's packed E4M3 conversion with the HIP device implementation.
// Each lane traverses every FP32 bit pattern, including NaNs, signed zero and halfway cases.
#include "basalt/kernels/fp8_gfx1100.cuh"
#include "basalt/kernels/fp8_gemm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "hip_fp8_pair_parity: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

__global__ void compare_pairs(uint32_t base, uint32_t mask, uint32_t* failure) {
    const uint32_t bits = base + blockIdx.x * blockDim.x + threadIdx.x;
    const float2 v = make_float2(__uint_as_float(bits), __uint_as_float(bits ^ mask));
    const auto expected = __hip_cvt_float2_to_fp8x2(v, __HIP_SATFINITE, __HIP_E4M3);
    const auto actual = basalt::kernels::gfx1100::pack_e4m3(v);
    if (actual != expected && atomicCAS(failure, 0u, 1u) == 0u) {
        failure[1] = bits;
        failure[2] = expected;
        failure[3] = actual;
        failure[4] = bits ^ mask;
    }
}

// Reference the previous lookup table, including signed zeros and both NaN encodings.
__device__ uint16_t reference_half(uint8_t code) {
    constexpr uint16_t sub[] = {0, 0x1800, 0x1c00, 0x1e00, 0x2000, 0x2100, 0x2200, 0x2300};
    const unsigned mag = code & 127;
    return ((code & 128) << 8) | (mag < 8 ? sub[mag] : mag == 127 ? 0x7e00 : 0x2000 + (mag << 7));
}

__global__ void compare_unpack(uint32_t* failure) {
#if defined(__gfx1100__)
    const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    // Each halfword visits all 65536 pairs, with different data in adjacent lanes.
    const uint32_t v = pair | ((pair ^ 0xabcd) << 16);
    const uint4 codes = make_uint4(v, ~v, v ^ 0x55555555u, v ^ 0xaaaaaaaau);
    alignas(16) uint16_t out[16];
    basalt::kernels::gfx1100::unpack_e4m3(codes, out);
    const auto* bytes = reinterpret_cast<const uint8_t*>(&codes);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const auto expected = reference_half(bytes[i]);
        if (out[i] != expected && atomicCAS(failure, 0u, 2u) == 0u) {
            failure[1] = bytes[i];
            failure[2] = expected;
            failure[3] = out[i];
            failure[4] = i;
        }
    }
#endif
}
// Check the public HC down dispatch against two shorter products. The 8193rd
// token needs a partial tile and the guard catches writes past the last row.
template <class T>
T* upload(const std::vector<T>& host) {
    T* ptr = nullptr;
    check(hipMalloc(&ptr, host.size() * sizeof(T)));
    check(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return ptr;
}

void check_tiles() {
    constexpr int tokens = 8193, rows = 256, k = 8192;
    std::vector<uint8_t> codes((tokens + rows) * k);
    uint32_t seed = 19;
    for (auto& code : codes) {
        seed = 1664525u * seed + 1013904223u;
        code = seed >> 24;
        if ((code & 127) == 127) --code;  // finite E4M3
    }
    std::vector<float> xs(tokens);
    std::vector<uint16_t> ws(rows);
    for (int i = 0; i < tokens; ++i) xs[i] = (1 + i % 17) / 1024.0f;
    for (int i = 0; i < rows; ++i) ws[i] = 0x3a00 + i;
    auto* x = upload(codes);
    auto* sx = upload(xs);
    auto* sw = upload(ws);
    constexpr uint32_t guard = 0x7fc0deadu;
    std::vector<uint32_t> actual((tokens + 128) * rows, guard), expected = actual;
    float* y = nullptr;
    const size_t bytes = actual.size() * sizeof(float);
    check(hipMalloc(&y, bytes));
    const auto run = [&](int start, int count) {
        const basalt::kernels::Fp8A8Gemm g{x + start * k, sx + start, x + tokens * k, sw, rows, k, count};
        basalt::kernels::fp8_a8_gemm_f32(g, y + start * rows, nullptr);
    };
    check(hipMemcpy(y, expected.data(), bytes, hipMemcpyHostToDevice));
    run(0, 4096);
    run(4096, tokens - 4096);
    check(hipMemcpy(expected.data(), y, bytes, hipMemcpyDeviceToHost));
    std::vector<uint32_t> reference;   // the 128 tile's, a kernel of its own
    for (int n : {8192, tokens}) {
        check(hipMemcpy(y, actual.data(), bytes, hipMemcpyHostToDevice));
        run(0, n);
        check(hipMemcpy(actual.data(), y, bytes, hipMemcpyDeviceToHost));
        if (reference.empty()) reference = actual;
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto ref = i < n * rows ? expected[i] : guard;
            if (actual[i] != ref || (i < n * rows && (actual[i] & 0x7f800000u) == 0x7f800000u)) {
                std::fprintf(stderr, "%d tokens, index %zu: expected %08x, got %08x\n", n, i, ref, actual[i]);
                std::exit(1);
            }
            actual[i] = guard;
        }
    }
    // Reads of some hundred tokens take tiles that fetch several K steps ahead. Same sums, no write past the end.
    for (int n : {344, 345, 703, 704, 1100, 2047, 4095}) {
        std::fill(actual.begin(), actual.end(), guard);
        check(hipMemcpy(y, actual.data(), bytes, hipMemcpyHostToDevice));
        run(0, n);
        check(hipMemcpy(actual.data(), y, bytes, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i)
            if (actual[i] != (i < (size_t) n * rows ? reference[i] : guard)) {
                std::fprintf(stderr, "%d tokens, index %zu differs from the long tile\n", n, i);
                std::exit(1);
            }
    }
    check(hipFree(y));
    check(hipFree(sw));
    check(hipFree(sx));
    check(hipFree(x));
    std::puts("HC down matches the small tiles at 8192 and 8193 tokens, guards intact");
}
}  // namespace

int main() {
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && devices == 0)) return 77;
    check(status);
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0) return 77;
    uint32_t result[5] = {};
    uint32_t* failure = nullptr;
    check(hipMalloc(&failure, sizeof(result)));
    check(hipMemset(failure, 0, sizeof(result)));
    compare_unpack<<<256, 256>>>(failure);
    check(hipGetLastError());
    // Bound the duration of individual dispatches on a display GPU.
    constexpr unsigned batch = 1u << 24;
    // Opposite signs exercise both bytes on the fast path. Complementing all bits
    // also checks mixed pairs where only one value needs the HIP fallback.
    for (uint64_t base = 0; base < (1ull << 32); base += batch) {
        compare_pairs<<<batch / 256, 256>>>(static_cast<uint32_t>(base), 0x80000000u, failure);
        compare_pairs<<<batch / 256, 256>>>(static_cast<uint32_t>(base), 0xffffffffu, failure);
    }
    check(hipGetLastError());
    check(hipMemcpy(result, failure, sizeof(result), hipMemcpyDeviceToHost));
    check(hipFree(failure));
    if (result[0] == 2) {
        std::fprintf(stderr, "E4M3 %02x at index %u: expected %04x, got %04x\n",
                     result[1], result[4], result[2], result[3]);
        return 1;
    }
    if (result[0]) {
        std::fprintf(stderr, "FP32 pair %08x/%08x: HIP %04x, Krater %04x\n",
                     result[1], result[4], result[2], result[3]);
        return 1;
    }
    check_tiles();
    std::puts("E4M3 pack matches HIP for all FP32 patterns, unpack matches the LUT for every byte pair");
}
