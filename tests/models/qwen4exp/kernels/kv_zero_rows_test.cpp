// A grouped QSA pool spans multiple mappings. Reset only the selected layer.
#include "basalt/gpu/runtime.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"

#include <cstdio>
#include <vector>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    constexpr size_t pitch = 256, rows = 65539, chunk = 16384;
    basalt::core::KvArena arena;
    std::string err;
    if (!arena.open({pitch}, rows, 1, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (arena.flat()) return 77;
    arena.set_extent_cells(chunk);
    if (!arena.map(rows, err)) {
        std::fprintf(stderr, "map: %s\n", err.c_str());
        return 1;
    }
    uint8_t* dst = arena.array(0);
    std::vector<uint8_t> data(rows * pitch, 0x5a);
    if (cudaMemcpy(dst, data.data(), data.size(), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) return 1;
    using basalt::kernels::kv_zero_rows;
    kv_zero_rows(dst, pitch, pitch, 0, stream);
    kv_zero_rows(dst + 64, pitch, 128, rows, stream);
    kv_zero_rows(dst + 7, pitch, 13, rows - 1, stream);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaStreamDestroy(stream) != cudaSuccess ||
        cudaMemcpy(data.data(), dst, data.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    for (size_t i = 0; i < data.size(); ++i) {
        const size_t col = i % pitch;
        const bool cleared = (col >= 64 && col < 192) || (col >= 7 && col < 20 && i / pitch < rows - 1);
        if (data[i] != (cleared ? 0 : 0x5a)) {
            std::fprintf(stderr, "wrong byte at row %zu, column %zu\n", i / pitch, col);
            return 1;
        }
    }
    return 0;
}
