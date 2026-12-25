// Single-precision matrix multiply C = A*B (row-major, N x N): CPU baseline and three CUDA kernels.
// Build: nvcc -O3 -std=c++17 -Xcompiler -pthread gemm.cu -o gemm
// Run:   ./gemm [N ...]        (N must be a multiple of 64; default 512 1024 2048 4096)
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

// 1. One thread per output element. B is walked down a column, so almost every load misses.
__global__ void gemm_naive(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    float s = 0.f;
    for (int k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
    C[i * n + j] = s;
}

constexpr int TILE = 64;  // 2 tiles x 64 x 64 floats = 32 KB of shared memory

// 2. Threads cooperatively load a tile of A and of B into shared memory, then reuse each value 64 times.
__global__ void gemm_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;          // 16 x 16 threads
    const int row = blockIdx.y * TILE, col = blockIdx.x * TILE;
    float acc[4][4] = {};                                   // each thread owns a 4x4 patch of C
    for (int k0 = 0; k0 < n; k0 += TILE) {
        for (int i = ty; i < TILE; i += 16)
            for (int j = tx; j < TILE; j += 16) {
                As[i][j] = A[(row + i) * n + k0 + j];
                Bs[i][j] = B[(k0 + i) * n + col + j];
            }
        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] += As[ty * 4 + r][k] * Bs[k][tx * 4 + c];
        __syncthreads();
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) C[(row + ty * 4 + r) * n + col + tx * 4 + c] = acc[r][c];
}

// 3. Same tiling, but global loads are 128-bit (float4) and A is stored transposed in shared memory,
//    so the four A values a thread needs for one k are adjacent.
__global__ void gemm_tiled_vec(const float* A, const float* B, float* C, int n) {
    __shared__ float4 As[TILE][TILE / 4];                   // As[k][row/4]
    __shared__ float4 Bs[TILE][TILE / 4];                   // Bs[k][col/4]
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE, col = blockIdx.x * TILE;
    float* At = reinterpret_cast<float*>(As);               // At[k * TILE + row]
    float4 acc[4] = {};
    for (int k0 = 0; k0 < n; k0 += TILE) {
        for (int i = ty; i < TILE; i += 16) {
            float4 a = reinterpret_cast<const float4*>(A + (row + i) * n + k0)[tx];
            At[(tx * 4 + 0) * TILE + i] = a.x;
            At[(tx * 4 + 1) * TILE + i] = a.y;
            At[(tx * 4 + 2) * TILE + i] = a.z;
            At[(tx * 4 + 3) * TILE + i] = a.w;
            Bs[i][tx] = reinterpret_cast<const float4*>(B + (k0 + i) * n + col)[tx];
        }
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            const float4 a = As[k][ty], b = Bs[k][tx];
            const float av[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r].x = fmaf(av[r], b.x, acc[r].x);
                acc[r].y = fmaf(av[r], b.y, acc[r].y);
                acc[r].z = fmaf(av[r], b.z, acc[r].z);
                acc[r].w = fmaf(av[r], b.w, acc[r].w);
            }
        }
        __syncthreads();
    }
    for (int r = 0; r < 4; ++r)
        reinterpret_cast<float4*>(C + (row + ty * 4 + r) * n + col)[tx] = acc[r];
}

// Cache-friendly (i-k-j) multi-threaded CPU baseline.
static void gemm_cpu(const float* A, const float* B, float* C, int n) {
    unsigned t = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned w = 0; w < t; ++w)
        pool.emplace_back([=] {
            for (int i = w; i < n; i += t) {
                float* c = C + (size_t)i * n;
                std::fill(c, c + n, 0.f);
                for (int k = 0; k < n; ++k) {
                    const float a = A[(size_t)i * n + k];
                    for (int j = 0; j < n; ++j) c[j] += a * B[(size_t)k * n + j];
                }
            }
        });
    for (auto& th : pool) th.join();
}

// Recompute random elements in double precision and return the worst relative error.
static double verify(const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C, int n) {
    std::mt19937 rng(7);
    double worst = 0;
    for (int s = 0; s < 500; ++s) {
        int i = rng() % n, j = rng() % n;
        double ref = 0;
        for (int k = 0; k < n; ++k) ref += (double)A[(size_t)i * n + k] * B[(size_t)k * n + j];
        worst = std::max(worst, std::fabs(C[(size_t)i * n + j] - ref) / std::max(1.0, std::fabs(ref)));
    }
    return worst;
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(std::stoi(argv[i]));
    if (sizes.empty()) sizes = {512, 1024, 2048, 4096};

    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    std::printf("# GPU: %s\n# n,kernel,ms,GFLOPS,max_rel_error\n", p.name);
    bool ok = true;

    for (int n : sizes) {
        if (n % TILE) { std::fprintf(stderr, "N must be a multiple of %d\n", TILE); return 1; }
        const size_t len = (size_t)n * n, bytes = len * sizeof(float);
        std::vector<float> A(len), B(len), C(len);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        for (size_t i = 0; i < len; ++i) { A[i] = d(rng); B[i] = d(rng); }

        auto report = [&](const char* name, double ms) {
            double err = verify(A, B, C, n);
            ok = ok && err < 1e-3;
            std::printf("%d,%s,%.3f,%.1f,%.2e\n", n, name, ms, 2.0 * n * n * n / (ms * 1e6), err);
            std::fflush(stdout);
        };

        if (n <= 2048) {
            auto t0 = std::chrono::steady_clock::now();
            gemm_cpu(A.data(), B.data(), C.data(), n);
            report("cpu", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }

        float *dA, *dB, *dC;
        CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes)); CHECK(cudaMalloc(&dC, bytes));
        CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));

        auto run = [&](const char* name, void (*kernel)(const float*, const float*, float*, int), dim3 block, int per) {
            dim3 grid((n + per - 1) / per, (n + per - 1) / per);
            std::vector<float> times;
            for (int r = 0; r < 6; ++r) {
                CHECK(cudaMemset(dC, 0, bytes));
                CHECK(cudaEventRecord(start));
                kernel<<<grid, block>>>(dA, dB, dC, n);
                CHECK(cudaEventRecord(stop));
                CHECK(cudaEventSynchronize(stop));
                float ms; CHECK(cudaEventElapsedTime(&ms, start, stop));
                if (r) times.push_back(ms);                 // first run is warm-up
            }
            std::sort(times.begin(), times.end());
            CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
            report(name, times[times.size() / 2]);
        };
        run("naive", gemm_naive, dim3(16, 16), 16);
        run("tiled", gemm_tiled, dim3(16, 16), TILE);
        run("tiled_vec4", gemm_tiled_vec, dim3(16, 16), TILE);

        CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
        CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC));
    }
    return ok ? 0 : 1;
}
