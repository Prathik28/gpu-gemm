# gpu-gemm: matrix multiply on the GPU, in WebGPU and CUDA

Square matrix multiply `C = A * B`, optimised step by step, with every result checked against a CPU recomputation.

## Kernels
| Kernel | WebGPU (WGSL) | CUDA (C++) | Idea |
|---|---|---|---|
| naive | yes | yes | one thread per output element; reads B down a column |
| block4x4 | yes | - | one thread computes a 4x4 patch and reads B as `vec4` |
| tiled | 32x32 tiles | 64x64 tiles | stage tiles in workgroup / shared memory and reuse them |
| tiled_vec4 | - | yes | 128-bit global loads, A transposed in shared memory |
| int8 | yes | - | four INT8 values per `u32`, exact `i32` result |

## Results: Apple M2 (8-core GPU), WebGPU
Median of 5 timed runs after one warm-up, GPU timestamp queries. Time in ms; throughput in billions of operations per second.

| N | naive | block4x4 | tiled | int8 |
|---|---|---|---|---|
| 512 | 2.75 ms (98) | 0.59 ms (455) | 0.52 ms (512) | 1.44 ms (186) |
| 1024 | 16.97 ms (127) | 4.33 ms (497) | 4.19 ms (512) | 11.40 ms (188) |
| 2048 | 136.45 ms (126) | 34.87 ms (493) | 36.63 ms (469) | 91.42 ms (188) |

A single-threaded JavaScript baseline reaches 1.7 GFLOPS. Worst relative error over 300 sampled elements was about 1.4e-5 (float32); INT8 matched exactly.

### What the numbers say
- The 4x4 patch gives about 4x over naive: each B value loaded is reused four times, and loads are contiguous.
- Workgroup-memory tiling adds little or nothing over the 4x4 patch on the M2. A likely reason is that Apple's workgroup memory and cache behave similarly for this access pattern, but this has not been profiled.
- INT8 is slower than float32 here: the values are unpacked in the shader and each thread computes a single output, with no 4x4 patch.

## Results: NVIDIA Tesla T4 (Google Colab), CUDA
Median of 5 timed runs after one warm-up, CUDA events. Time in ms, GFLOPS in brackets. CPU is the multi-threaded baseline on the Colab host.

| N | CPU | naive | tiled | tiled_vec4 |
|---|---|---|---|---|
| 512 | 26.1 ms (10) | 0.84 ms (318) | 0.18 ms (1471) | 0.23 ms (1150) |
| 1024 | 209.7 ms (10) | 6.68 ms (322) | 1.18 ms (1816) | 1.56 ms (1374) |
| 2048 | 1714.9 ms (10) | 60.77 ms (283) | 6.29 ms (2732) | 8.45 ms (2034) |
| 4096 | - | 357.2 ms (385) | 70.5 ms (1950) | 66.5 ms (2066) |

Worst relative error over 500 sampled elements stayed below 5e-5.

### What the numbers say
- Shared-memory tiling gives 5x to 10x over naive on the T4, unlike on the M2.
- The float4 version is slower than plain tiling up to N = 2048 and only slightly faster at 4096, so wider loads were not the bottleneck. This has not been profiled.
- Tiled throughput falls from 2.7 TFLOPS at 2048 to 1.9 TFLOPS at 4096. The cause has not been profiled.

## Run it
WebGPU (Chrome, Edge or Brave):

    python3 -m http.server 8765 --directory web

then open http://localhost:8765 and press Run.

CUDA:

    cd cuda && nvcc -O3 -std=c++17 -Xcompiler -pthread gemm.cu -o gemm && ./gemm

## Next steps
4x4 patches for INT8, subgroup operations in WGSL, and CUDA profiling with Nsight Compute.
