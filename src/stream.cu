#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "workloads.h"

namespace {

constexpr unsigned kElements = 1u << 28;
constexpr unsigned kThreads = 256;
constexpr unsigned kBlocks = kElements / (4 * kThreads);
constexpr float kAlpha = 1.25f;
constexpr unsigned kSeedX = 1729;
constexpr unsigned kSeedY = 314159;
static_assert(kBlocks * kThreads * 4 == kElements);

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceFree {
    void operator()(float4* ptr) const noexcept { cudaFree(ptr); }
};
using Buffer = std::unique_ptr<float4, DeviceFree>;

Buffer allocate() {
    float4* ptr = nullptr;
    check(cudaMalloc(&ptr, kElements * sizeof(float)), "allocate stream buffer");
    return Buffer(ptr);
}

// Deterministic signed samples. The 24-bit integer maps to [-1,1) exactly
// in FP32, so the CPU can reproduce any chunk independently of launch order.
__host__ __device__ float sample(unsigned i, unsigned seed) {
    unsigned v = i ^ seed;
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return (static_cast<int>(v >> 8) - 8388608) * (1.0f / 8388608.0f);
}

__global__ void fill_kernel(float4* dst, unsigned seed) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = j * 4;
    dst[j] = make_float4(sample(i, seed), sample(i + 1, seed),
                         sample(i + 2, seed), sample(i + 3, seed));
}

__global__ void copy_kernel(const float4* __restrict__ x, float4* __restrict__ out) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    out[j] = x[j];
}

__global__ void scale_kernel(const float4* __restrict__ x, float4* __restrict__ out,
                             float alpha) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 a = x[j];
    out[j] = make_float4(alpha * a.x, alpha * a.y, alpha * a.z, alpha * a.w);
}

__global__ void triad_kernel(const float4* __restrict__ x, const float4* __restrict__ y,
                             float4* __restrict__ out, float alpha) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 a = x[j], b = y[j];
    out[j] = make_float4(fmaf(alpha, b.x, a.x), fmaf(alpha, b.y, a.y),
                         fmaf(alpha, b.z, a.z), fmaf(alpha, b.w, a.w));
}

__global__ void relu_kernel(const float4* __restrict__ x, float4* __restrict__ out) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 a = x[j];
    out[j] = make_float4(fmaxf(0.0f, a.x), fmaxf(0.0f, a.y),
                         fmaxf(0.0f, a.z), fmaxf(0.0f, a.w));
}

class StreamWorkload final : public Workload {
public:
    StreamWorkload(int id, cudaStream_t stream)
        : id_(id), x_(allocate()), y_(id == 3 ? allocate() : nullptr), out_(allocate()) {
        fill_kernel<<<kBlocks, kThreads, 0, stream>>>(x_.get(), kSeedX);
        check(cudaGetLastError(), "initialize x");
        if (y_) {
            fill_kernel<<<kBlocks, kThreads, 0, stream>>>(y_.get(), kSeedY);
            check(cudaGetLastError(), "initialize y");
        }
        check(cudaStreamSynchronize(stream), "initialize stream inputs");
    }

    void launch(cudaStream_t stream) override {
        switch (id_) {
            case 1:
                copy_kernel<<<kBlocks, kThreads, 0, stream>>>(x_.get(), out_.get());
                break;
            case 2:
                scale_kernel<<<kBlocks, kThreads, 0, stream>>>(x_.get(), out_.get(), kAlpha);
                break;
            case 3:
                triad_kernel<<<kBlocks, kThreads, 0, stream>>>(x_.get(), y_.get(), out_.get(), kAlpha);
                break;
            case 4:
                relu_kernel<<<kBlocks, kThreads, 0, stream>>>(x_.get(), out_.get());
                break;
        }
        check(cudaGetLastError(), "launch stream kernel");
    }

    void validate(cudaStream_t stream) override {
        // Poison the output first so even an unwritten ReLU zero is detectable.
        check(cudaMemsetAsync(out_.get(), 0xff, kElements * sizeof(float), stream),
              "poison output");
        launch(stream);
        check(cudaStreamSynchronize(stream), "validate stream kernel");
        constexpr unsigned chunk = 1u << 20;
        static_assert(kElements % chunk == 0 && chunk % 4 == 0);
        std::vector<float> actual(chunk);
        for (unsigned base = 0; base < kElements; base += chunk) {
            check(cudaMemcpy(actual.data(), out_.get() + base / 4, chunk * sizeof(float),
                             cudaMemcpyDeviceToHost), "read stream output");
            for (unsigned i = 0; i < chunk; ++i) {
                const float x = sample(base + i, kSeedX);
                float expected = x;
                switch (id_) {
                    case 2: expected = kAlpha * x; break;
                    case 3: expected = std::fma(kAlpha, sample(base + i, kSeedY), x); break;
                    case 4: expected = x > 0.0f ? x : 0.0f; break;
                }
                if (std::memcmp(&expected, &actual[i], sizeof(float)) != 0) {
                    throw std::runtime_error("H" + std::to_string(id_) + " mismatch at " +
                                             std::to_string(base + i) + " expected " +
                                             std::to_string(expected) + " got " +
                                             std::to_string(actual[i]));
                }
            }
        }
    }

    std::string info() const override {
        static constexpr const char* names[] = {"", "copy", "scale", "triad", "relu"};
        return std::string(names[id_]) + "_kernel fp32 n=268435456 threads=256 blocks=262144"
            " lanes=4 seed_x=1729" + (id_ == 3 ? std::string(" seed_y=314159") : "") +
            ((id_ == 2 || id_ == 3) ? " alpha=1.25" : "");
    }

private:
    int id_;
    Buffer x_, y_, out_;
};

}  // namespace

std::unique_ptr<Workload> make_stream(int id, cudaStream_t stream) {
    if (id < 1 || id > 4) {
        throw std::runtime_error("stream workload ID must be 1 through 4");
    }
    return std::make_unique<StreamWorkload>(id, stream);
}
