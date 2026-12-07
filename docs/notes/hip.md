# HIP provider (AMD GPUs)

Agent notes for `src/Sharplight.Hip` (#2065, first part). User-facing state: docs/hip.md. Lowering shared with the other GPU providers: gpu-common.md.

## State

- What exists: HIP runtime / hiprtc interop (`Interop/`), device listing (`HipProvider.GetDevices`, `HipDeviceProperties.Query`: name, gfx arch
  from `hipDeviceProp_tR0600.gcnArchName` at byte offset 1160, CUs, wave size, LDS, PCI id, UUID), known models (`HipKnownGpus`: RDNA 3 / 4,
  `CreateKnownProfile`), and the code path **Slang → CUDA C++ → `HipPrelude` → hiprtc → AMD GPU code object** (`HiprtcTranslator`,
  `HipCodeGenerator`, compile-only `HipProfileDevice`). `CompilePortableAsync` compiles whole models for RDNA targets without a GPU.
- What does not: running anything. `CheckAvailability` is always unavailable (its reason lists runtime, hiprtc and GPUs), `OpenDevice` throws
  `NotSupportedException`, the project is not packable and no host registers it. Next steps: #2075 (HipDevice / HipSegment, execution),
  #2076 (WMMA matrix forms), #2077 (wave64 / CDNA), #2078 (hiprtc compile time).
- Targets: wave32 RDNA only (gfx10xx / gfx11xx / gfx12xx; code target `hsaco_<gfx>`, subgroup 32, 64 KiB LDS). The kernels' CUDA forms
  (`SL_TARGET_CUDA` in common.slang etc.) assume 32 lanes; wave64 GPUs are listed as unsupported (`HipDeviceProperties.Unsupported`).
- Lowering target `ShaderTarget.HipCode`: every `_opt.Target == ShaderTarget.Ptx` rule stays off, so no hand-written CUDA C++ kernel (`.cu`)
  or PTX-specific tile rule is chosen; the HIP profiles carry no `native_*` / `matrix_*` / `tensor_copies` features either. The Slang
  compile itself runs for `CudaSource` (`SL_TARGET_CUDA=1`), as for the CUDA provider. `SlangCompiler.CompilesCuda(HipCode)` is true (the
  translator takes CUDA C++), so a new `.cu` kernel must stay gated by a CUDA-only feature, or hiprtc rejects its PTX.

## The HIP prelude

`Prelude/hip_prelude.h` (embedded) replaces Slang's CUDA prelude (`#ifndef SLANG_CUDA_PRELUDE_H` to its matching `#endif`) in every kernel.
It is **generated**: `tools/hip/make-hip-prelude.py` takes Slang's prelude from one dumped kernel (`SHARPLIGHT_CUDA_DUMP_SOURCE`), puts
`hip_compat.h` in front, compiles with hiprtc and removes the top-level declarations hiprtc rejects (PTX inline asm: textures, surfaces,
`red.*` atomic reductions; `__half2` operators HIP already has) until it compiles, then appends `hip_epilogue.h`. Edit the two hand-written
parts, never the generated file; rerun after a Slang upgrade (the translator id carries the prelude's digest, so kernels recompile).

- `hip_compat.h`: fixed-width integer typedefs (Slang's non-RTC branch includes `<cstdint>`, which the translator serves empty), CUDA type
  names (`__nv_bfloat16` → `__hip_bfloat16`, fp8), wave32 `*_sync` intrinsics under `sl__*` names with macros for the CUDA names (HIP's own
  insist on 64-bit masks, `static_assert`; `-DHIP_DISABLE_WARP_SYNC_BUILTINS` would break hiprtc's built-in cooperative-groups header),
  `__dp4a` (→ `amd_mixed_dot`), vector shifts by a vector of the other signedness (HIP's mixed-type operators are ambiguous), and an
  `is_convertible` specialization: hiprtc's type-trait helpers are host functions, so the implicit copy constructor of
  `__shared__ FixedArray<float4, N>` failed to instantiate.
- `hip_epilogue.h`: `__slang_atomic_reduce_*` as HIP atomics; `threadIdx` / `blockIdx` / `blockDim` / `gridDim` as `uint3` values
  (HIP's are builtin objects without vector arithmetic; Slang writes `(blockIdx * blockDim + threadIdx).x`).
- hiprtc options (`HiprtcTranslator.Options`, mirrored in the generator): `--offload-arch=<gfx> -O3 -std=c++17 -w -mno-wavefrontsize64` and
  the three `SLANG_CUDA_ENABLE_*` defines. No `__CUDACC_RTC__`: Slang's RTC branch redefines `make_int2` etc., which hiprtc already has.

## Testing without AMD hardware

No agent machine has ROCm or an AMD GPU. AMD's ROCm SDK pip packages carry `libamdhip64` and hiprtc (no root, no GPU needed to compile):

    uv venv $SHARPLIGHT_SCRATCH/rocm && . $SHARPLIGHT_SCRATCH/rocm/bin/activate
    uv pip install --index-url https://repo.amd.com/rocm/whl/gfx110X-all/ "rocm[devel]"
    export SHARPLIGHT_HIP_RUNTIME_DIR=$(echo $SHARPLIGHT_SCRATCH/rocm/lib/python3.*/site-packages/_rocm_sdk_core/lib)
    dotnet run --project tests/Sharplight.Hip.Tests -c Release --no-build

Without hiprtc the hiprtc tests skip (no evidence). With the runtime but no GPU, `hipInit` returns `hipErrorNoDevice` (100) and the provider
reports "no AMD GPU". The whole suite with hiprtc took ~230 s (ROCm 7.13): hiprtc spends seconds per kernel on the big prelude (#2078).
