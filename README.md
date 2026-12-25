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
| INT8 | tiled | naive and 4x4 | - | INT8 inputs, exact INT32 result |
| cuBLAS | reference | - | - | NVIDIA's library, to show how far the kernels are from it |

## Results: NVIDIA Tesla T4 (Google Colab), CUDA
![Tesla T4 results](results/cuda_t4.svg)

Median of 5 timed runs after one warm-up, CUDA events. Time in ms, GFLOPS (GOPS for INT8) in brackets.

| N | naive | tiled | tiled_vec4 | INT8 tiled | cuBLAS |
|---|---|---|---|---|---|
| 512 | 0.94 (286) | 0.20 (1319) | 0.26 (1038) | 0.33 (807) | 0.12 (2302) |
| 1024 | 7.48 (287) | 1.29 (1661) | 1.76 (1222) | 2.20 (975) | 0.69 (3137) |
| 2048 | 69.0 (249) | 6.08 (2824) | 8.01 (2146) | 7.81 (2200) | 2.69 (6397) |
| 4096 | 344.1 (399) | 60.6 (2267) | 64.8 (2121) | 70.4 (1952) | 35.7 (3847) |

A multi-threaded CPU baseline on the Colab host reaches about 9 GFLOPS. Float results were within 5e-5 relative error on 500 sampled elements; INT8 results matched exactly. Run-to-run variation of 10-15% was seen between two runs.

### What the numbers say
- Shared-memory tiling is 5x to 11x faster than naive.
- At N = 2048 the tiled kernel reaches 44% of cuBLAS, and 59% at N = 4096.
- `tiled_vec4` is not faster than plain tiling, so wider global loads were not the bottleneck.
- INT8 is no faster than float32: these kernels widen to INT32 one value at a time and use no packed dot-product instruction.

### The drop at N = 4096
Tiled falls from 2.8 TFLOPS at 2048 to about 2.2 at 4096. I first suspected cache conflicts from the power-of-two row stride, and tested neighbouring sizes ([data](results/cuda_tesla_t4_size_sweep.csv)):

| N | 3968 | 4032 | 4096 | 4160 |
|---|---|---|---|---|
| tiled GFLOPS | 2171 | 2196 | 2196 | 2142 |

All four are alike, so the power-of-two stride is **not** the cause. cuBLAS also falls (6397 to about 3800), which points to something affecting large matrices generally, such as memory traffic or GPU clocks. That has not been profiled.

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

## Run it
WebGPU (Chrome, Edge or Brave):

    python3 -m http.server 8765 --directory web

then open http://localhost:8765 and press Run.

CUDA:

    cd cuda && nvcc -O3 -std=c++17 -Xcompiler -pthread gemm.cu -lcublas -o gemm && ./gemm

Or open `cuda/gemm_colab.ipynb` in Google Colab with a T4 runtime and run all cells.

## Limits
- Square matrices only, with N a multiple of 64 for CUDA.
- No hardware-counter profiling yet, so explanations of the timings are hypotheses unless a test is shown.
