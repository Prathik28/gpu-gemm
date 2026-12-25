# gpu-gemm: matrix multiply on the GPU, in CUDA, WebGPU and GLSL

Square matrix multiply `C = A * B`, optimised step by step in CUDA, WebGPU and GLSL, with every result checked against a CPU recomputation.

**[Run the WebGPU and GLSL benchmark in your browser](https://prathik28.github.io/gpu-gemm/)**

## Kernels
| Kernel | CUDA (C++) | WebGPU (WGSL) | GLSL (WebGL2) | Idea |
|---|---|---|---|---|
| naive | yes | yes | yes | one thread or pixel per output element; reads B down a column |
| block4x4 | - | yes | - | one thread computes a 4x4 patch and reads B as `vec4` |
| tiled | 64x64 tiles | 32x32 tiles | - | stage tiles in shared / workgroup memory and reuse them |
| tiled_vec4 | yes | - | - | 128-bit global loads, A transposed in shared memory |
| tiled_vload | yes | - | - | 128-bit global loads, row-major shared memory (best) |
| INT8 | tiled | naive and 4x4 | - | INT8 inputs, exact INT32 result |
| cuBLAS | reference | - | - | NVIDIA's library, to show how far the kernels are from it |

## Results: NVIDIA Tesla T4 (Google Colab), CUDA
![Tesla T4 results](results/cuda_t4.svg)

Median of 5 timed runs after one warm-up, CUDA events. Time in ms, GFLOPS (GOPS for INT8) in brackets.

| N | naive | tiled | tiled_vec4 | tiled_vload | INT8 tiled | cuBLAS |
|---|---|---|---|---|---|---|
| 512 | 1.15 (233) | 0.25 (1075) | 0.32 (845) | 0.22 (1203) | 0.30 (905) | 0.11 (2473) |
| 1024 | 7.19 (299) | 1.25 (1719) | 1.69 (1273) | 1.14 (1880) | 2.12 (1015) | 0.66 (3256) |
| 2048 | 39.0 (440) | 6.01 (2858) | 7.04 (2442) | 4.47 (3842) | 7.58 (2265) | 2.89 (5949) |
| 4096 | 307.2 (447) | 54.9 (2502) | 58.8 (2337) | 46.1 (2983) | 64.7 (2124) | 32.3 (4251) |

A multi-threaded CPU baseline on the Colab host reaches about 10 GFLOPS. Float results were within 5e-5 relative error on 500 sampled elements; INT8 results matched exactly.

`tiled_vload` is the best kernel here: 5x to 9x faster than naive, and 65% of cuBLAS at N = 2048 (70% at 4096). Timings move between runs, naive most of all (39 to 69 ms at N = 2048 across three runs), so treat ratios as approximate.

INT8 is no faster than float32: these kernels widen to INT32 one value at a time and use no packed dot-product instruction.

## Why the numbers look like this
Both questions were tested with [cuda/experiments.cu](cuda/experiments.cu) ([raw data](results/experiments_tesla_t4.csv)).

### 1. Why was `tiled_vec4` slower than `tiled`?
It changed two things at once, so each was tested separately. Time in ms (mean of three rounds):

| Global loads | Shared layout | N = 1024 | N = 2048 | N = 4096 |
|---|---|---|---|---|
| one float | row-major | 0.81 | 8.00 | 68.4 |
| **float4** | row-major | **0.55** | **5.75** | **51.5** |
| one float | transposed, float4 reads | 0.86 | 9.18 | 75.7 |
| float4 | transposed, float4 reads | 0.81 | 7.83 | 65.1 |

The wider global loads help. The transposed shared-memory layout is what costs speed. My first reading, that wide loads were not the bottleneck, was wrong. `tiled_vload` is the combination that keeps only the helpful change.

### 2. Why does speed drop on large matrices?
The T4 runs at its 70 W power limit and lowers its clock. Median SM clock and power while the kernels ran:

| N | 1024 | 2048 | 4096 |
|---|---|---|---|
| SM clock (MHz) | 1590 | about 1100 | about 1000 |
| Power (W) | 53 | 68 | 68 |

Over an 8-second run at N = 4096 the clock fell further, to 870 MHz. A first guess, cache conflicts from the power-of-two row stride, was tested and rejected: N = 3968, 4032 and 4160 run about as fast as 4096 ([data](results/cuda_tesla_t4_size_sweep.csv)). The clock explains much of the drop. It was not isolated from other large-matrix effects, since the clock cannot be fixed on Colab.

### 3. What limits the tiled kernel?
Hardware counters from Nsight Compute at N = 1024 ([output](results/ncu_gemm_tiled_1024.txt)): L1/shared-memory throughput is at 93% of peak, DRAM at 12% and arithmetic at 46%. The kernel is limited by reading shared memory, not by main memory. The next step would be to keep more values in registers per shared-memory read.

## Results: Apple M2 (8-core GPU), WebGPU and WebGL2
![Apple M2 results](results/webgpu_m2.svg)

GPU timestamp queries for WebGPU; wall-clock time for GLSL, so the GLSL figures include driver overhead. Time in ms.

| N | GLSL | naive | 4x4 block | tiled | INT8 naive | INT8 4x4 |
|---|---|---|---|---|---|---|
| 512 | 3.50 | 2.29 | 0.52 | 0.52 | 1.44 | 0.66 |
| 1024 | 24.8 | 16.91 | 4.39 | 4.06 | 11.40 | 5.11 |
| 2048 | - | 135.4 | 34.73 | 40.70 | 90.83 | 41.09 |

- The 4x4 patch gives about 4x over naive for float32 and 2.2x for INT8, mostly from reusing each loaded value.
- Workgroup-memory tiling adds little over the 4x4 patch on the M2. This has not been profiled.
- GLSL has no shared memory or compute stage here, so it can only do the naive algorithm.

## Tests
`node test/run.mjs` runs every WebGPU and GLSL shader in headless Chrome at N = 64, 128 and 256 and fails on any wrong element. CI runs it on a software GPU and also compiles the CUDA code. CUDA results are only checked when run on an NVIDIA GPU.

## Run it
WebGPU (Chrome, Edge or Brave):

    python3 -m http.server 8765 --directory web

then open http://localhost:8765 and press Run.

CUDA:

    cd cuda && nvcc -O3 -std=c++17 -Xcompiler -pthread gemm.cu -lcublas -o gemm && ./gemm

Or open `cuda/gemm_colab.ipynb` in Google Colab with a T4 runtime and run all cells.

## Limits
- Square matrices only, with N a multiple of 64 for CUDA.
- Hardware counters were collected for one CUDA kernel only; nothing was profiled on the M2.
