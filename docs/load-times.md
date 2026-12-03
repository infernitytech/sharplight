# Model load times

Wall-clock time of `sharplight <model> -p hi -n 1` (GGUF) and `sharplight-onnxrun <model> --provider vulkan --runs 1` (ONNX),
including process start, on an RTX PRO 6000 (Vulkan), 32 logical CPUs, a GPU shared with other applications (so single numbers
carry +-20 % noise). Phase timings come from `SHARPLIGHT_LOAD_TIMING=1` (standard error) or `TaskLoadOptions.LoadTiming` (the load's `Log`;
since #1105 also the providers' per-segment lines: lowering, kernels / pipelines, upload, record, streamed weights; device-level lines
without compile options stay on standard error).

- **Cold**: kernel cache empty (a temporary `XDG_DATA_HOME`, so the user's kernel cache (since 2026-11-15 the artifact store `~/.local/share/sharplight/artifacts`) is untouched; the
  driver's own shader cache stays warm because the SPIR-V is byte-identical to earlier runs).
- **Warm**: kernel cache populated; best of three runs.

## Before and after (wall seconds)

| Model | Cold before | Cold after | Warm before | Warm after |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 10.5 | 2.4 | 0.94 | 0.65 |
| Gemma-3-1b Q8_0 | 10.4 | 2.5 | 0.89 | 0.77 |
| Qwen3.8-27B Q8_0 | 20.7 | 7.4 | 5.0 | 4.7 to 5.7 (upload bound, see below) |
| ResNet-50 (ONNX) | 25.2 | 4.3 | 0.85 | 0.53 |
| YOLOv8n (ONNX) | 56.4 | 8.1 | 0.70 | 0.43 |
| ViT-base (ONNX) | 8.8 | 2.2 | 1.01 | 1.0 (upload 0.45 s -> 0.16 s when idle) |
| ConvNeXt-tiny (ONNX) | 17.1 | 3.6 | 0.75 | 0.77 |
| DenseNet-9 (ONNX) | 79.9 | 11.9 | - | - |
| U2-Net-P (ONNX) | 64.7 | 11.5 | - | - |

## Phases (before -> after, ms)

| Model, cold | import | lowering | Slang (summed CPU) | waiting for kernels | upload | first run |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 377 -> 162 | 8998 -> 87 | 9300 -> 1760 (8 threads) | in lowering -> 378 | 194 -> 405 | 44 -> 8 |
| Gemma-3-1b | 146 -> 150 | 9456 -> 70 | 9900 -> 1920 | in lowering -> 398 | 345 -> 342 | 28 -> 10 |
| Qwen3.8-27B | 302 -> 194 | 13319 -> 171 | 19100 -> 5600 | in lowering -> 6 | 5569 -> 5165 | 54 -> 83 |
| ResNet-50 | 127 -> 135 | 24571 -> 55 | 24700 -> 3800 | in lowering -> 3621 | 105 -> 107 | 6.6 -> 1.8 |
| YOLOv8n | 38 -> 46 | 55604 -> 48 | 55600 -> 7700 | in lowering -> 7621 | 12 -> 10 | 3.4 -> 3.2 |

"Lowering" before includes the serial Slang compiles; after, lowering only emits kernel requests and Slang runs on worker
threads. For the 27B model the compilation is completely hidden behind the 28.6 GB weight upload.

Warm phases, e.g. Qwen3-0.6B: lowering 250 -> 70 ms (library sources and their hashes are computed once per process instead of
per launch), kernel/pipeline wait about 3 ms, pipelines are created in parallel before the first run (first run 20 -> 9 ms).

## What changed

- `SlangCompiler` no longer serializes compiles behind a process-wide lock. `Compile` returns a `CompiledKernel` immediately;
  its `Code` waits for a bounded pool of worker threads (`SlangWorkerPool`), each with its own Slang global session (a global
  session is not thread-safe). Identical requests are de-duplicated while in flight. Degree of parallelism: half the
  processors, 2 to 8 (`SHARPLIGHT_COMPILE_THREADS`); more threads slowed the weight upload that overlaps the compilation (27B:
  16 threads 11.3 s, 8 threads 7.0 s). Compile errors surface from `CompiledKernel.Code` (the Vulkan device rethrows them
  from `Compile`).
- Cache keys hash the kernel source plus the content of the library files it `#include`s (transitively), instead of the whole
  library, so editing one `.slang` file no longer invalidates unrelated kernels. The embedded files are read and hashed once per
  process.
- Vulkan: pipelines are created in parallel (no global creation lock) while the weights upload, so the first execution
  creates nothing. The driver `VkPipelineCache` is persisted next to the kernel cache
  (`pipelines-<vendor>-<device uuid>-<driver>.bin`), which matters when the driver's own shader cache is cold: with
  `__GL_SHADER_DISK_CACHE=0`, ViT pipeline creation drops from 1205 ms to about 50 ms.
- Weights that are computed on first read (ONNX transposes, GGUF/HF re-layouts) are produced on four threads ahead of the copy
  loop (`IWeightSource.Materialize`): ViT upload 500 -> 160 ms.

## Verification

SPIR-V is byte-identical: for Qwen3-0.6B, Gemma-3-1b and ConvNeXt-tiny every kernel dumped with `SHARPLIGHT_DUMP_KERNELS` was
compiled before and after and the (source+macros) -> SPIR-V mapping compared; DenseNet-9 and U2-Net-P request exactly the
same 221 / 127 kernel sources. Vulkan, Vision, Families, Package and Serving test suites pass.

## Precompiled stages and the artifact store (2026-11-15)

Qwen3-0.6B Q8_0 (`~/models/gguf/Qwen3-0.6B`), converted to `.slm` with `sharplight-convert convert`, then precompiled with
`sharplight-convert precompile --device vulkan:0` (`--tier code`: 128 SPIR-V kernels, 3.9 MiB, 19.9 s; `--tier all`: plus 128
kernel binaries (VK_KHR_pipeline_binary), 4.7 MiB, 1.6 s for the device stage). RTX PRO 4500 Blackwell (dedicated), `sharplight
<model> -p hi -n 1` with `SHARPLIGHT_LOAD_TIMING=1`, `__GL_SHADER_DISK_CACHE=0` (no NVIDIA shader cache) and every process at
`nice 15` on a machine other jobs kept busy (load average 10 to 13). That makes Slang and the driver slower than on an idle
machine. Cold = an empty artifact store (`SHARPLIGHT_COMPILATION_CACHE=<new dir>`), warm = the same store after the cold run.
Medians of 3 interleaved rounds. "Pipelines" is the summed creation time of the 101 decode pipelines, across threads.

| Variant | Stored with the model | Store | Wall (s) | `Compiled 'decode'` (ms) | Slang compiles | Pipelines (ms summed) |
|---|---|---|---:|---:|---:|---:|
| GGUF | - | cold | 18.2 | 15900 | 101 | 18400 |
| GGUF | - | warm | 3.0 | 1310 | 0 | 2650 |
| `.slm` | nothing | cold | 16.6 | 14480 | 101 | 15370 |
| `.slm` | nothing | warm | 3.1 | 1440 | 0 | 2740 |
| `.slm` | portable code (SPIR-V) | cold | 3.2 | 1510 | 0 | 17310 |
| `.slm` | portable code (SPIR-V) | warm | 2.1 | 600 | 0 | 2690 |
| `.slm` | portable + device code (kernel binaries) | cold | 2.2 | 620 | 0 | 1970 |
| `.slm` | portable + device code (kernel binaries) | warm | 2.1 | 560 | 0 | 1840 |

- Device code makes a cold load as fast as a warm one: all 101 pipelines come from kernel binaries (`101 from kernel binaries, 0
  stored device code rejected` in the load line), and the driver compiles nothing.
- Portable code alone saves the Slang compilations, but the driver still compiles every pipeline from SPIR-V (17 s summed over
  threads, 1.5 s on the critical path).
- The store makes the second load of a model without precompiled code (GGUF, or `.slm` without artifacts) almost as fast as a
  precompiled package. It holds the SPIR-V and the driver pipeline cache, which is not as fast as kernel binaries.
- The Vulkan test suite (1451 tests, Release, `SHARPLIGHT_COMPILATION_CACHE` pointed at a new directory, same busy machine):
  1640 s with an empty store and 1313 s with the store the first run filled (4 sets, 4871 entries, 289 MiB), with identical
  results. Most of the suite is GPU work and reference computation, and kernels were already shared between the tests of one
  process, so the store saves the roughly 330 s of kernel and pipeline compilation that is left.
- Wall time includes process start, import, the 0.63 GB weight upload from a network volume and one token. The first cold run
  of a file that is not in the page cache can be up to 3 s slower, which the medians smooth out.

## Vulkan device code on NVIDIA: pipeline cache instead of pipeline binaries (#1324, 2026-12-03)

On an RTX 4090 with driver 610.57.04 a precompiled Qwen3-0.6B Q8_0 package grew by 397 MiB (196 kernel binaries of ~2.1 MB each),
against 4.7 MiB for 128 kernels on the RTX PRO 4500 above. Two driver behaviours, both depending on the NVIDIA shader disk cache
(`~/.cache/nvidia/GLCache`, 1 GiB on this machine):

- **Size.** Once that cache is large, the driver adds the same 2 MiB binary (key `..._NVDICT_`, a compression dictionary) to every
  captured pipeline. The stored bytes were exactly what `vkGetPipelineBinaryDataKHR` returned; the entry format now stores each
  binary's data once per set under its SHA-256 (`vulkan/pipeline_binary/data/<sha-256>`, docs/model-format.md), so that set is
  6.4 MiB (196 kernel entries + 182 data entries). With an empty or disabled disk cache the driver adds no dictionary at all
  (the test package: 24 binaries, 0.7 MB) — which is why the C API prepare of #704 stored 5 MB.
- **Portability.** Binaries captured in that state are compressed against the dictionary of the capturing process's disk cache: a
  process whose disk cache lacks it rejects every one of them (`VK_PIPELINE_COMPILE_REQUIRED`, also when the dictionary binary is
  passed first), so the package is compiled from SPIR-V on every other machine — and, with the internal cache turned off, even on
  the capturing one. A pipeline cache captured in the same state loads everywhere. NVIDIA's proprietary driver therefore gets the
  driver workaround `nvidia-pipeline-binaries-not-portable` (`VulkanDriverWorkarounds`): its device code is the pipeline cache
  (`kind=pipeline-cache`, 5.9 MiB for this model). `SHARPLIGHT_VK_WORKAROUNDS=0` brings the binaries back for measurements.

Where the driver lets us (`pipelineBinaryInternalCacheControl`), the device now also turns its internal pipeline cache off whenever
our own device code persists the pipelines (kernel binaries, or the pipeline cache saved to the artifact store): with it on, pipeline
creation from a stored pipeline cache took 3.6 s summed instead of 0.15-0.25 s. The 2026-11-15 measurements above loaded the
packages on the machine that precompiled them, so they could not see the portability problem.

Qwen3-0.6B Q8_0 `.slm`, `sharplight <model> --provider vulkan -p hi -n 1`, `SHARPLIGHT_LOAD_TIMING=1`, every run with an empty
artifact store and a new `__GL_SHADER_DISK_CACHE_PATH` (a machine that has never run the model), 3 runs each (range); precompiled
on the same machine with its 1 GiB disk cache, except where noted. RTX 4090, Ryzen 9 7950X, other agents busy on the machine.
"Pipelines" is the summed creation time of the 137 pipelines of the load, across threads.

| Package device code | Build | Size | `Compiled 'decode'` (ms) | Pipelines (ms summed) | From binaries / rejected |
|---|---|---:|---:|---:|---:|
| none (SPIR-V only) | new | - | 1320-1380 | 15300-17800 | 0 / 0 |
| pipeline binaries, inline (format 1) | main | 397.3 MiB | 1525-1613 | 19700-23700 | 0 / 136 |
| same, loaded with the capturing machine's disk cache | main | 397.3 MiB | 945-1544 | 11100-19100 | 136 / 0 (1 of 3 runs: 0 / 136) |
| pipeline binaries, format 2 | new, workarounds off | 6.4 MiB | 1414-1571 | 20000-24600 | 0 / 136 |
| pipeline binaries, format 2, captured with an empty disk cache | new, workarounds off | 6.6 MiB | 710-893 | 440-540 | 137 / 0 |
| pipeline cache, internal cache on | main | 5.9 MiB | 828-840 | 3600-3850 | - |
| **pipeline cache (the default now)** | new | 5.9 MiB | 717-929 | 154-166 | - |

Second load of the GGUF with a warm artifact store (SPIR-V and the saved pipeline cache) and a new disk cache: main 738-788 ms,
7400-8800 ms summed; new 711-718 ms, 188-200 ms summed. The cold load is unchanged (4.9 s `Compiled 'decode'`, 7.6 s summed).

## Why some conv models are slow cold (DenseNet-9, U2-Net-P, and per the ONNX survey PP-OCRv5, ResNet101-DUC, Zipformer)

Conv kernels are specialised with per-layer macros (`C`, `H`, `W`, `O`, `HO`, `WO`, `XS_N`, `XS_C`, `ROW_BYTES`, `SPLITK`, `KPS`
...). DenseNet-9's channel count grows with every dense layer, so its 87 conv kernels are all distinct (67 `conv_gemm` + 20
split-K reduces), plus 129 distinct fused elementwise kernels: 221 Slang compilations of about 380 ms each (80 s serial). The
kernels cannot be de-duplicated by the cache because they genuinely differ. Parallel compilation brings DenseNet-9 to 11.9 s
and U2-Net-P to 11.5 s on this machine (about 1/6.7), and warm loads of such models stay below one second.
Further reduction needs the kernels themselves to change (spatial extents and strides as push constants instead of macros,
which would change the generated code and possibly runtime speed, and touches the Shaders lowering owned by other work), so
it is not done here.

## Not changed

Import and graph build take 30 to 300 ms and warm lowering is now about 70 ms, so there was no worthwhile per-load result to
cache. The 27B weight upload (28.6 GB, 3 to 5 s, bound by the repacking copy from the mapped file into BAR staging memory)
dominates its warm load; a plain host-memory staging buffer was tried and was not faster.
