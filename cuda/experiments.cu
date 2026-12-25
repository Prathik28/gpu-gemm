// Two experiments on the tiled kernel.
//   1. Which change makes tiled_vec4 slower: the wider global loads or the transposed shared layout?
//   2. Does the GPU clock drop on large matrices?
// Build: nvcc -O3 -std=c++17 -Xcompiler -pthread experiments.cu -lcublas -lnvidia-ml -o experiments
#define main gemm_main   // reuse the kernels and helpers in gemm.cu
#include "gemm.cu"
#undef main
#include <nvml.h>

using Kernel = void (*)(const float*, const float*, float*, int);

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    nvmlDevice_t dev;
    if (nvmlInit() != NVML_SUCCESS || nvmlDeviceGetHandleByIndex(0, &dev) != NVML_SUCCESS) {
        std::fprintf(stderr, "NVML not available\n");
        return 1;
    }
    const struct { const char* name; Kernel k; } variants[] = {
        {"scalar_load+row_layout", gemm_variant<false, false>},
        {"vec4_load+row_layout", gemm_variant<true, false>},
        {"scalar_load+transposed", gemm_variant<false, true>},
        {"vec4_load+transposed", gemm_variant<true, true>},
    };
    std::printf("experiment,n,variant,ms,GFLOPS,max_rel_error,sm_clock_MHz,power_W,temp_C\n");
    bool ok = true;
    for (int n : {1024, 2048, 4096}) {
        const size_t len = (size_t)n * n, bytes = len * sizeof(float);
        std::vector<float> A(len), B(len), C(len);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        for (size_t i = 0; i < len; ++i) { A[i] = d(rng); B[i] = d(rng); }
        float *dA, *dB, *dC;
        CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes)); CHECK(cudaMalloc(&dC, bytes));
        CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));

        // Run for `seconds`, sampling the GPU while each kernel is still executing.
        auto run = [&](const char* experiment, const char* name, Kernel k, double seconds) {
            std::vector<double> ms, clock, power, temp;
            auto t0 = std::chrono::steady_clock::now();
            int runs = 0;
            while (runs < 6 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
                CHECK(cudaEventRecord(start));
                k<<<dim3(n / TILE, n / TILE), dim3(16, 16)>>>(dA, dB, dC, n);
                CHECK(cudaEventRecord(stop));
                unsigned v;
                if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &v) == NVML_SUCCESS) clock.push_back(v);
                if (nvmlDeviceGetPowerUsage(dev, &v) == NVML_SUCCESS) power.push_back(v / 1000.0);
                if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &v) == NVML_SUCCESS) temp.push_back(v);
                CHECK(cudaEventSynchronize(stop));
                float t; CHECK(cudaEventElapsedTime(&t, start, stop));
                if (runs++) ms.push_back(t);
            }
            CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
            const double err = verify(A, B, C, n), m = median(ms);
            ok = ok && err < 1e-3;
            std::printf("%s,%d,%s,%.3f,%.1f,%.2e,%.0f,%.1f,%.0f\n", experiment, n, name, m, 2.0 * n * n * n / (m * 1e6),
                        err, clock.empty() ? 0 : median(clock), power.empty() ? 0 : median(power),
                        temp.empty() ? 0 : median(temp));
            std::fflush(stdout);
        };

        // Three rounds, so drift over time shows up as spread rather than as a difference between variants.
        for (int round = 0; round < 3; ++round)
            for (const auto& v : variants) run("ablation", v.name, v.k, 0.5);
        run("sustained", "tiled_8s", gemm_tiled, 8.0);

        CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
        CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC));
    }
    nvmlShutdown();
    return ok ? 0 : 1;
}
