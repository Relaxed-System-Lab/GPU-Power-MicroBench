#include "workloads.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using Bf16 = __nv_bfloat16;
constexpr unsigned samples = 256;
constexpr size_t workspace_limit = 32u << 20;

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* op) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
}
#define GEMM_CHECK(call) check((call), #call)

template <class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t count) { GEMM_CHECK(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// The host reference regenerates the same rounded BF16 elements by index.
__host__ __device__ Bf16 element(unsigned i, unsigned seed) {
    unsigned h = i ^ seed;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    h ^= h >> 16;
    float x = (static_cast<int>(h >> 8) - 8388608) * (1.0f / 8388608.0f);
    return __float2bfloat16_rn(x);
}

__global__ void initialize(Bf16* dst, unsigned count, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = element(i, seed);
}

__global__ void gather(const Bf16* output, const unsigned* positions, float* values) {
    unsigned i = threadIdx.x;
    values[i] = __bfloat162float(output[positions[i]]);
}

struct Inputs {
    const unsigned x_seed, w_seed;
    Buffer<Bf16> x, w;
    Inputs(unsigned m, unsigned n, unsigned k, unsigned seed, cudaStream_t stream)
        : x_seed(0x32ab8071u + seed), w_seed(0x6a0335b7u + seed), x(m*k), w(n*k) {
        initialize<<<(m*k+255)/256, 256, 0, stream>>>(x.ptr, m*k, x_seed);
        GEMM_CHECK(cudaGetLastError());
        initialize<<<(n*k+255)/256, 256, 0, stream>>>(w.ptr, n*k, w_seed);
        GEMM_CHECK(cudaGetLastError());
        GEMM_CHECK(cudaStreamSynchronize(stream));
    }
};

struct Shape { unsigned m, n, k; };
constexpr Shape shapes[] = {
    {1, 14336, 4096}, {32, 14336, 4096}, {256, 14336, 4096},
    {2048, 14336, 4096}, {4096, 4096, 4096}, {8192, 8192, 8192}
};

std::shared_ptr<Inputs> inputs_for(int id, cudaStream_t stream) {
    // The single GPU worker builds cases sequentially. G1-G4 keep the same
    // weight allocation and take prefixes of the G4 activations.
    static std::weak_ptr<Inputs> projections;
    if (id <= 4)
        if (auto shared = projections.lock()) return shared;
    const Shape s = shapes[std::max(id, 4) - 1];
    auto result = std::make_shared<Inputs>(s.m, s.n, s.k, std::max(id, 4), stream);
    if (id <= 4) projections = result;
    return result;
}

struct Gemm final : Workload {
    const Shape shape;
    const std::shared_ptr<Inputs> in;
    Buffer<Bf16> out;
    Buffer<unsigned char> workspace{workspace_limit};
    Buffer<unsigned> positions{samples};
    Buffer<float> gathered{samples};
    std::array<double, samples> reference{};
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatrixLayout_t w_desc = nullptr, x_desc = nullptr, out_desc = nullptr;
    cublasLtMatmulHeuristicResult_t selected{};
    cudaEvent_t start = nullptr, stop = nullptr;
    int candidates = 0, valid = 0;
    float best_ms = std::numeric_limits<float>::infinity();
    double max_error = 0.;

    Gemm(int id, cudaStream_t stream)
        : shape(shapes[id-1]), in(inputs_for(id, stream)), out(shape.m * shape.n) {}

    ~Gemm() override {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (out_desc) cublasLtMatrixLayoutDestroy(out_desc);
        if (x_desc) cublasLtMatrixLayoutDestroy(x_desc);
        if (w_desc) cublasLtMatrixLayoutDestroy(w_desc);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }

    void prepare_reference(cudaStream_t stream) {
        const auto [m,n,k] = shape;
        std::set<unsigned> indices{0, n-1, (m-1)*n, m*n-1};
        std::mt19937 rng(17429);
        while (indices.size() < samples) indices.insert(rng() % (m*n));
        std::array<unsigned, samples> host_indices;
        std::copy(indices.begin(), indices.end(), host_indices.begin());
        GEMM_CHECK(cudaMemcpyAsync(positions.ptr, host_indices.data(), sizeof(host_indices),
                                    cudaMemcpyHostToDevice, stream));
        for (unsigned i = 0; i < samples; ++i) {
            unsigned row = host_indices[i] / n, col = host_indices[i] % n;
            double sum = 0.;
            for (unsigned j = 0; j < k; ++j) {
                double x = __bfloat162float(element(row*k+j, in->x_seed));
                double w = __bfloat162float(element(col*k+j, in->w_seed));
                sum += x*w;
            }
            reference[i] = sum;
        }
        GEMM_CHECK(cudaStreamSynchronize(stream));
    }

    cublasStatus_t multiply(const cublasLtMatmulAlgo_t& algo, cudaStream_t stream) {
        const float alpha = 1.f, beta = 0.f;
        return cublasLtMatmul(handle, op, &alpha, in->w.ptr, w_desc, in->x.ptr, x_desc,
                              &beta, out.ptr, out_desc, out.ptr, out_desc,
                              &algo, workspace.ptr, workspace_limit, stream);
    }

    bool check_output(cudaStream_t stream, double& error) {
        std::array<float, samples> actual;
        gather<<<1, samples, 0, stream>>>(out.ptr, positions.ptr, gathered.ptr);
        GEMM_CHECK(cudaGetLastError());
        GEMM_CHECK(cudaMemcpyAsync(actual.data(), gathered.ptr, sizeof(actual),
                                    cudaMemcpyDeviceToHost, stream));
        GEMM_CHECK(cudaStreamSynchronize(stream));
        error = 0.;
        for (unsigned i = 0; i < samples; ++i) {
            double diff = std::abs(actual[i] - reference[i]);
            // Allow BF16 rounding and a small FP32 accumulation error near zero.
            if (!std::isfinite(actual[i]) || diff > 0.005 * std::abs(reference[i]) + 0.002)
                return false;
            error = std::max(error, diff);
        }
        return true;
    }

    float median_ms(const cublasLtMatmulAlgo_t& algo, cudaStream_t stream) {
        const int batch = shape.m <= 256 ? 32 : (shape.m <= 4096 ? 8 : 2);
        std::array<float, 5> timings;
        for (float& ms : timings) {
            GEMM_CHECK(cudaEventRecord(start, stream));
            for (int i = 0; i < batch; ++i) GEMM_CHECK(multiply(algo, stream));
            GEMM_CHECK(cudaEventRecord(stop, stream));
            GEMM_CHECK(cudaEventSynchronize(stop));
            GEMM_CHECK(cudaEventElapsedTime(&ms, start, stop));
        }
        std::sort(timings.begin(), timings.end());
        return timings[timings.size()/2] / batch;
    }

    void tune(cudaStream_t stream, const std::string& required) {
        prepare_reference(stream);
        GEMM_CHECK(cudaEventCreate(&start));
        GEMM_CHECK(cudaEventCreate(&stop));
        GEMM_CHECK(cublasLtCreate(&handle));
        GEMM_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        // Column-major views of row-major W[N,K], X[M,K], Y[M,N].
        // Compute Y^T = W * X^T. Even the one-row case has aligned strides.
        const auto [m,n,k] = shape;
        cublasOperation_t transpose = CUBLAS_OP_T;
        GEMM_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                                  &transpose, sizeof(transpose)));
        GEMM_CHECK(cublasLtMatrixLayoutCreate(&w_desc, CUDA_R_16BF, k, n, k));
        GEMM_CHECK(cublasLtMatrixLayoutCreate(&x_desc, CUDA_R_16BF, k, m, k));
        GEMM_CHECK(cublasLtMatrixLayoutCreate(&out_desc, CUDA_R_16BF, n, m, n));
        GEMM_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        const uint64_t limit = workspace_limit;
        GEMM_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)));
        cublasLtMatmulHeuristicResult_t results[8]{};
        GEMM_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, op, w_desc, x_desc, out_desc,
                                                   out_desc, pref, 8, results, &candidates));
        for (int i = 0; i < candidates; ++i) {
            const auto& r = results[i];
            if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > workspace_limit) continue;
            // Poison the destination so an unwritten sample cannot inherit a previous pass.
            GEMM_CHECK(cudaMemsetAsync(out.ptr, 0xff, m*n*sizeof(Bf16), stream));
            auto rc = multiply(r.algo, stream);
            if (rc == CUBLAS_STATUS_NOT_SUPPORTED) continue;
            GEMM_CHECK(rc);
            double error;
            if (!check_output(stream, error)) continue;
            // The separate counter pass must use the exact configuration
            // selected during the original sweep, even if timing ranks change.
            if (!required.empty()) {
                selected = r;
                auto description = info();
                if (description.substr(0, description.find(" valid=")) != required)
                    continue;
            }
            ++valid;
            float ms = median_ms(r.algo, stream);
            if (ms < best_ms) {
                selected = r;
                best_ms = ms;
                max_error = error;
                if (!required.empty()) break;
            }
        }
        if (!std::isfinite(best_ms))
            throw std::runtime_error("No validated BF16 cuBLASLt algorithm for M=" +
                                     std::to_string(m));
    }

    void launch(cudaStream_t stream) override {
        GEMM_CHECK(multiply(selected.algo, stream));
    }
    void validate(cudaStream_t stream) override {
        launch(stream);
        if (!check_output(stream, max_error))
            throw std::runtime_error("BF16 GEMM failed numerical validation");
    }

    template <typename T = uint32_t>
    int config(cublasLtMatmulAlgoConfigAttributes_t attr) const {
        T value{};
        size_t written = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&selected.algo, attr, &value, sizeof(value),
                                                  &written) != CUBLAS_STATUS_SUCCESS)
            return -1;
        return static_cast<int>(value);
    }
    std::string info() const override {
        std::ostringstream os;
        os << "bf16_f32_TN algo=" << config<int32_t>(CUBLASLT_ALGO_CONFIG_ID)
           << " tile=" << config(CUBLASLT_ALGO_CONFIG_TILE_ID)
           << " stages=" << config(CUBLASLT_ALGO_CONFIG_STAGES_ID)
           << " splitk=" << config(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
           << " reduction=" << config(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)
           << " swizzle=" << config(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING)
           << " custom=" << config(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION)
           << " inner=" << config<uint16_t>(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID)
           << " cluster=" << config<uint16_t>(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)
           << " workspace_bytes=" << selected.workspaceSize
           << " valid=" << valid << "/" << candidates << " tune_ms=" << best_ms
           << " samples=" << samples << " max_abs_error=" << max_error;
        return os.str();
    }
};
#undef GEMM_CHECK
} // namespace

std::unique_ptr<Workload> make_gemm(int id, cudaStream_t stream, const std::string& required) {
    if (id < 1 || id > 6) throw std::runtime_error("GEMM id must be 1..6");
    auto gemm = std::make_unique<Gemm>(id, stream);
    gemm->tune(stream, required);
    return gemm;
}
