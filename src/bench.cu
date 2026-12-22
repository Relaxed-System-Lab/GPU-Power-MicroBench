#include "workloads.h"
#include <cuda_profiler_api.h>
#include <nvml.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
static void cu(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static void nv(nvmlReturn_t rc) {
    if (rc != NVML_SUCCESS) throw std::runtime_error(nvmlErrorString(rc));
}
static double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
static nvmlDevice_t gpu;
static unsigned long long energy() {
    unsigned long long e;
    nv(nvmlDeviceGetTotalEnergyConsumption(gpu, &e));
    return e;
}
static void exclusive() {
    unsigned n=32;
    nvmlProcessInfo_t procs[32];
    nv(nvmlDeviceGetComputeRunningProcesses(gpu, &n, procs));
    for (unsigned i=0;i<n;i++) {
        if (procs[i].pid!=static_cast<unsigned>(getpid()))
            throw std::runtime_error("Other GPU process detected: "+std::to_string(procs[i].pid));
    }
}
struct Sample {
    double t;
    unsigned sm, mem, temp, power_mw, util, memutil, limit_mw;
    unsigned long long reasons;
    Sample(Clock::time_point start):t(since(start)) {
        nvmlUtilization_t u;
        nv(nvmlDeviceGetClockInfo(gpu,NVML_CLOCK_SM,&sm));
        nv(nvmlDeviceGetClockInfo(gpu,NVML_CLOCK_MEM,&mem));
        nv(nvmlDeviceGetTemperature(gpu,NVML_TEMPERATURE_GPU,&temp));
        nv(nvmlDeviceGetPowerUsage(gpu,&power_mw));
        nv(nvmlDeviceGetEnforcedPowerLimit(gpu,&limit_mw));
        nv(nvmlDeviceGetUtilizationRates(gpu,&u));
        util=u.gpu; memutil=u.memory;
        nv(nvmlDeviceGetCurrentClocksEventReasons(gpu,&reasons));
    }
};
struct Graph {
    cudaStream_t stream;
    std::unique_ptr<Workload> work;
    cudaGraphExec_t exec=nullptr;
    int count;
    Graph(cudaStream_t s,std::unique_ptr<Workload> w):stream(s),work(std::move(w)) {
        work->validate(s);
        for(int i=0;i<4;i++) work->launch(s);
        cu(cudaStreamSynchronize(s));
        auto t=Clock::now();
        for(int i=0;i<12;i++) work->launch(s);
        cu(cudaStreamSynchronize(s));
        // Each graph targets 4 ms at the baseline. Synchronize every two replays.
        count=std::clamp(int(std::ceil(0.004*12/since(t))),1,256);
        cudaGraph_t g;
        cu(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<count;i++) work->launch(s);
        cu(cudaStreamEndCapture(s,&g));
        cu(cudaGraphInstantiate(&exec,g,0));
        cu(cudaGraphDestroy(g));
        batch();
    }
    ~Graph() { if(exec) cudaGraphExecDestroy(exec); }
    void batch() {
        cu(cudaGraphLaunch(exec,stream));
        cu(cudaGraphLaunch(exec,stream));
        cu(cudaStreamSynchronize(stream));
    }
    void run(double warmup,double duration) {
        exclusive();
        auto warm=Clock::now();
        do { batch(); } while(since(warm)<warmup);
        exclusive();
        auto warm_elapsed=since(warm);
        cudaEvent_t a,b;
        cu(cudaEventCreate(&a)); cu(cudaEventCreate(&b));
        std::vector<Sample> samples;
        std::exception_ptr fail;
        std::mutex m;
        std::condition_variable cv;
        std::atomic<bool> done(false);
        const auto e0=energy();
        const auto start=Clock::now();
        cu(cudaEventRecord(a,stream));
        std::thread monitor([&](){
            try {
                auto next=start;
                while(!done) {
                    samples.emplace_back(start);
                    if(samples.size()%5==1) exclusive();
                    next+=100ms;
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait_until(lk,next,[&](){return done.load();});
                }
            } catch(...) { fail=std::current_exception(); done=true; }
        });
        long long calls=0;
        unsigned long long e1;
        double elapsed;
        auto finish=[&](){ done=true; cv.notify_one(); monitor.join(); };
        try {
            do { batch(); calls+=2*count; } while(!done && since(start)<duration);
            cu(cudaEventRecord(b,stream));
            cu(cudaEventSynchronize(b));
            e1=energy();
            elapsed=since(start);
        } catch(...) { finish(); throw; }
        finish();
        if(fail) std::rethrow_exception(fail);
        exclusive();
        if(samples.empty() || e1<=e0) throw std::runtime_error("invalid telemetry");
        float gpu_ms;
        cu(cudaEventElapsedTime(&gpu_ms,a,b));
        cu(cudaEventDestroy(a)); cu(cudaEventDestroy(b));
        for(const auto& p:samples) {
            std::cout<<"S "<<p.t<<" "<<p.sm<<" "<<p.mem<<" "<<p.temp<<" "<<p.power_mw
                     <<" "<<p.util<<" "<<p.memutil<<" "<<p.limit_mw<<" "<<p.reasons<<"\n";
        }
        std::cout<<"R "<<calls<<" "<<elapsed<<" "<<gpu_ms<<" "<<e0<<" "<<e1<<" "<<warm_elapsed<<std::endl;
    }
};
static std::unique_ptr<Workload> create(const std::string &id,cudaStream_t s,const std::string& required="") {
    if(id.size()!=2 || (id[0]!='G' && id[0]!='H')) throw std::runtime_error("bad id");
    int n=id[1]-'0';
    return id[0]=='G'?make_gemm(n,s,required):make_stream(n,s);
}
int main(int argc,char**argv) try {
    std::cout<<std::setprecision(12);
    cu(cudaSetDevice(0));
    cudaStream_t stream;
    cu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    nv(nvmlInit_v2());
    nv(nvmlDeviceGetHandleByIndex_v2(0,&gpu));
    char bus[64];
    cu(cudaDeviceGetPCIBusId(bus,64,0));
    nvmlDevice_t match;
    nv(nvmlDeviceGetHandleByPciBusId_v2(bus,&match));
    if(match!=gpu) throw std::runtime_error("CUDA/NVML device mismatch");
    exclusive();
    if((argc==3 || argc==4) && std::string(argv[1])=="--profile") {
        auto w=create(argv[2],stream,argc==4?argv[3]:"");
        w->validate(stream);
        std::cout<<"PROFILE "<<argv[2]<<" "<<w->info()<<std::endl;
        for(int i=0;i<5;i++) w->launch(stream);
        cu(cudaStreamSynchronize(stream));
        cu(cudaProfilerStart());
        w->launch(stream);
        cu(cudaStreamSynchronize(stream));
        cu(cudaProfilerStop());
        return 0;
    }
    if(argc<2) throw std::runtime_error("Specify cases G1 ... H4 or --profile CASE");
    std::map<std::string,std::unique_ptr<Graph>> graphs;
    auto initial=energy();
    for(int i=1;i<argc;i++) {
        std::string id=argv[i];
        exclusive();
        auto g=std::make_unique<Graph>(stream,create(id,stream));
        std::cout<<"OK "<<id<<" calls_per_graph="<<g->count<<" "<<g->work->info()<<std::endl;
        graphs[id]=std::move(g);
    }
    if(energy()<=initial) throw std::runtime_error("Energy counter did not advance");
    std::cout<<"READY"<<std::endl;
    std::string id;
    double w,d;
    while(std::cin>>id>>w>>d) {
        if(!(w>0 && d>0)) throw std::runtime_error("invalid duration");
        graphs.at(id)->run(w,d);
    }
    graphs.clear();
    cu(cudaStreamDestroy(stream));
    nv(nvmlShutdown());
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ERROR "<<e.what()<<std::endl;
    return 1;
}
