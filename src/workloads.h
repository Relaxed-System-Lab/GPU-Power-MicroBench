#pragma once
#include <cuda_runtime.h>
#include <memory>
#include <string>

struct Workload {
    virtual ~Workload() = default;
    virtual void launch(cudaStream_t) = 0;
    virtual void validate(cudaStream_t) = 0;
    virtual std::string info() const = 0;
};
std::unique_ptr<Workload> make_gemm(int id, cudaStream_t stream, const std::string& required = "");
std::unique_ptr<Workload> make_stream(int id, cudaStream_t stream);
