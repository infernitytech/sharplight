# HIP provider (AMD GPUs)

Agent notes for `src/Sharplight.Hip` (#2065, first part). User-facing state: docs/hip.md. Lowering shared with the other GPU providers: gpu-common.md.

## State

- What exists: HIP runtime / hiprtc interop (`Interop/`), device listing (`HipProvider.GetDevices`, `HipDeviceProperties.Query`: name, gfx arch
  from `hipDeviceProp_tR0600.gcnArchName` at byte offset 1160, CUs, wave size, LDS, PCI id, UUID), known models (`HipKnownGpus`: RDNA 3 / 4,
  `CreateKnownProfile`), and the code path **Slang → CUDA C++ → `HipPrelude` → hiprtc → AMD GPU code object** (`HiprtcTranslator`,
  `HipCodeGenerator`, compile-only `HipProfileDevice`). `CompilePortableAsync` compiles whole models for RDNA targets without a GPU.
- What does not: running anything. `CheckAvailability` is always unavailable (its reason lists runtime, hiprtc and GPUs), `OpenDevice` throws
  `NotSupportedException`, the project is not packable and no host registers it. Next steps: #2075 (HipDevice / HipSegment, execution),
  #2077 (wave64 / CDNA), hiprtc in worker processes (#2399), per-kernel prelude (#2078); matrix cores: WMMA forms done (#2076, below), native WMMA layout #2391, CDNA MFMA forms done (#2392, below).
- Targets: RDNA (wave32: gfx10xx / gfx11xx / gfx12xx) and CDNA (AMD Instinct, wave64: gfx908 / gfx90a / gfx942 / gfx950, #2034); code
  target `hsaco_<gfx>`, subgroup 32, 64 KiB LDS. The kernels' CUDA forms (`SL_TARGET_CUDA` in common.slang etc.) assume 32-lane warps;
  on wave64 they run as **two logical 32-lane warps per wavefront** (see "Wave64" below). Older GCN (gfx906 and before) is unsupported
  (`HipDeviceProperties.Unsupported`).
- Lowering target `ShaderTarget.HipCode`: every `_opt.Target == ShaderTarget.Ptx` rule stays off, so no hand-written CUDA C++ kernel (`.cu`)
  or PTX-specific tile rule is chosen; the HIP profiles carry no `native_*` / `tensor_copies` features, and `matrix_*` on RDNA 3 / 4
  (WMMA, below) and CDNA (MFMA, below; 32-lane subgroups only). The Slang compile itself runs for `CudaSource` (`SL_TARGET_CUDA=1`, plus `SL_TARGET_HIP=1` for `HipCode`:
  `SlangCompiler.TargetMacros` of the kernel's own target), as for the CUDA provider. `SlangCompiler.CompilesCuda(HipCode)` is true (the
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
- hiprtc options (`HiprtcTranslator.Options`, mirrored in the generator): `--offload-arch=<gfx> -O3 -std=c++17 -w`, `-mno-wavefrontsize64`
  (RDNA) or `-mwavefrontsize64` (CDNA), and the three `SLANG_CUDA_ENABLE_*` defines. No `__CUDACC_RTC__`: Slang's RTC branch redefines `make_int2` etc., which hiprtc already has.

### Per-kernel selection and compile time (#2078)

hiprtc parsed the whole ~8,700-line prelude in every kernel: ~0.13 s of ~0.3 s for a small kernel (an empty kernel costs ~0.17 s:
hiprtc's own runtime header). The generator also writes `Prelude/hip_prelude.index` (embedded; `--index-only` rewrites it from the
checked-in prelude): per top-level declaration of Slang's part, the names it defines and refers to. `HipPreludeIndex.Select` keeps
what the kernel reaches — declarations defining a name the kernel (every identifier of its text), the epilogue or a kept declaration
uses; operator overloads when all prelude names they mention are kept; every preprocessor conditional — and blanks the rest (line
numbers stay those of the whole prelude). Rules the analysis needs: a function-like macro invocation (`SLANG_MAKE_VECTOR_FROM_SCALAR(int)`)
defines what its expansion defines, `##` pasted (`make_int4`), nested invocations expanded too (`GET_VECTOR_TYPE_IMPL_N(float)`); a member defined outside its class (`WaveOpMax<T>::getInitial`) belongs
to the class. Kernels get ~1,000 of the 8,774 lines. When hiprtc rejects a selection, `HiprtcTranslator` compiles the kernel again
with the whole prelude and counts it in `Statistics.WholePrelude` (HipCodeTests asserts 0), so a miss costs time, never a kernel;
`SHARPLIGHT_HIP_FULL_PRELUDE=1` turns selection off (A/B). After regenerating, check the index with
`SHARPLIGHT_HIP_PRELUDE_CHECK_DIR=<dir of .cu kernels with Slang's prelude> HipPreludeSelectionTests.SelectionCompilesToTheCodeOfTheWholePrelude`:
each kernel's `.text` / `.rodata` must equal the whole prelude's (the code objects differ elsewhere by a source hash); 166 kernels
(HIP workload with the WMMA forms of #2076, the #402 Parakeet Vulkan dump through census.sh, a CUDA dump) are equal on gfx1100 and gfx942 (239 / 261 of 448 files compile there). Numbers: docs/benchmarks/2078.md.

- hiprtc compiles **one program at a time per process** (comgr's lock): 8 threads take as long as one, 8 processes 6.7x less.
  The in-process path (`HiprtcTranslator.CompileInProcess`) locks around `hiprtcCompileProgram` (so `Statistics.Time` is compile time,
  not waiting); parallel compiles run in worker processes (#2399, below).
### Worker processes (#2399)

`HiprtcTranslator.Compile` sends each kernel to `HiprtcWorkerPool.Shared`: up to `HipProviderOptions.CompileProcesses` (else
`SHARPLIGHT_HIP_COMPILE_PROCESSES`, else logical processors / 2; 0 = in process) processes of `sharplight-hiprtc`, one compile per
worker at a time. Kernel compilation itself runs on `SHARPLIGHT_COMPILE_THREADS` threads (≤ 8 by default), which bounds the busy workers.

- The worker is C (`native/sharplight_hiprtc/src/sharplight_hiprtc.c`, protocol in its header comment): `sharplight-hiprtc <libhiprtc path>`
  dlopens the file this process loaded (`HipLibraries.RtcPath`), so `SHARPLIGHT_HIP_RUNTIME_DIR` / `RuntimeDirectory` apply unchanged;
  environment (`AMD_COMGR_CACHE`, ...) is inherited. Not .NET: the engine also runs as NativeAOT / C API without `dotnet`.
- Build: Sharplight.Hip.csproj runs `native/sharplight_hiprtc/build.sh` on Linux x64 / arm64 hosts (cc, no ROCm needed) into
  `native/sharplight_hiprtc/out/<rid>/` and copies it to `runtimes/<rid>/native/` of the output (flat with a runtime identifier);
  `HiprtcWorkerPool.FindWorker` looks in `AppContext.BaseDirectory` and there. `SharplightHiprtcWorkerBuild=false` skips the build.
  Windows has no worker yet (in-process compiles).
- Lifetime: workers start when a compile finds none idle, end after `SHARPLIGHT_COMPILE_IDLE_MS` (5 s) idle, on `TrimCompilers` and at
  process exit, and on stdin EOF (parent gone). No worker program / hiprtc path / a worker that fails to start → the pool turns itself off
  for the process (`Statistics.Disabled`) and kernels compile in process. A worker that dies mid-compile is replaced and the kernel retried
  once; a second death fails the kernel (`KernelCompilationException`) rather than retrying a crashing source inside the host.
- Rejections come back with hiprtc's whole log and are filtered as in process, so `KernelCompilationException` messages are unchanged.
  `HiprtcTranslator.Statistics.Time` adds the workers' round trips (≈ compile time), `HiprtcWorkerPool.Statistics` counts workers and
  their compiles; `HiprtcWorkerPoolTests` covers equality with the in-process code object, logs, concurrency and a killed worker.

- `-O2` / `-O1` instead of `-O3` change nothing measurable in compile time; hiprtc does not link device code (`-fgpu-rdc` is off).
- comgr caches code objects in `~/.cache/comgr` (on by default, keyed by the LLVM input): set `AMD_COMGR_CACHE=0` when timing.

## Wave64 (CDNA)

The CUDA forms of the kernels hard-code 32-lane warps: `WaveGetLaneCount()` is `32u` (common.slang), Slang's `_getLaneId()` is
`thread index & 31`, masks are 32-bit, shuffles walk offsets 16..1. On a 64-lane wavefront the same code is correct when each half
wavefront behaves as one warp, which hip_compat.h provides: `__shfl*_sync` pass width 32 to HIP's `__shfl*` (they stay within the
lane's 32-lane segment), `__ballot_sync` / `__activemask` take the 64-bit ballot and return the 32 bits of the lane's half
(`sl__warp_bits`: `>> (__lane_id() & 32)` when `__builtin_amdgcn_wavefrontsize() == 64`, folded at compile time, so RDNA code is
unchanged), `__syncwarp` is a wavefront barrier. Code that reads the hardware lane id must mask it with 31 (common.slang's
`sl_wave_first` on HIP). The lowering keeps `SubgroupSize = 32` on every HIP target (`HipCodeGenerator.WarpSize`); profiles report
`subgroup_size` 32 and the hardware `wavefront_size`.

### Native 64-lane subgroups (#2077)

CDNA can also lower for its whole wavefront: `HipCodeGenerator(subgroupSize: 64)` (`SupportsSubgroupSize`: 32 everywhere, 64 on CDNA),
chosen by `DeviceOptions.SubgroupSize` over the profile's `SubgroupSize` (`HipProfileDevice`; the artifact descriptor's `subgroup` tells
the code sets apart). The default stays 32 until an Instinct GPU measures both (the SG-32-only forms - flash / MQA attention, mmq, rope
warp rows, split copies, ... - are off at 64, as on RADV's Vulkan default). The lowering passes `SG=64`; under `SL_TARGET_CUDA && SG == 64`
common.slang includes `Kernels/wave64_hip.slang`, which redefines every wave operation the kernels use (`WaveActive*`, `WavePrefix*`,
`WaveReadLane*`, `WaveGetLaneIndex` / `Count`, `WaveIsFirstLane`, `WaveActiveBallot`, `wave_sum_f` / `wave_max_f` / `wave_first_lane`)
as C++ over the 64-lane wavefront: 64-bit ballots, `ds_bpermute` for lane reads and the xor 32..1 butterfly (a Hillis-Steele scan for
prefix sums) when the whole wavefront is active, otherwise the active lanes one by one in lane order (`v_readlane` over the uniform
64-bit mask, never an inactive lane). Values move as 32-bit words (any type). Slang's 32-lane `WarpMask` helpers and hip_compat.h's
`*_sync` shims are not reached (checked on the dumped sources of `HipWave64Tests`' workload); `QuadReadAcross*` keep Slang's form (a
quad stays inside a 32-lane half). The C++ `#error`s without `SL_HIP`, so a CUDA compile can never take it. New wave intrinsics in a
kernel need a 64-lane form there, or SG-64 HIP kernels silently get Slang's 32-lane one. `HipWave64Tests`: every operation on
scalars / vectors / half in uniform and divergent flow (gfx90a / gfx942 / gfx950), the HipCodeTests workload at SG 64 on MI210 /
MI300X / MI355X profiles, option validation. ISA of the test kernel: ds_bpermute_b32, v_readlane_b32, s_ff1_i32_b64; no run yet.

## Matrix cores: WMMA (RDNA 3 / 4, #2076)

`HipDeviceProperties.Features(arch)` lists `matrix_f16` / `matrix_bf16` / `matrix_int8` / `matrix_mma_layout` for gfx11xx / gfx12xx
(`HasWmma`); RDNA 2 lists none, CDNA gets them through MFMA (#2392, next section). The lowering then picks the same cooperative-matrix kernels as on CUDA (gemm_cm2,
gemm_sk, fe / fes, conv_cl, moe_gemm, mmq, ...), compiled from their CUDA forms:

- `cuda_mma.slang` keeps its fragment structs and the **mma.sync register layout** on HIP (so every kernel and lowering rule that assumes
  `MatrixMmaLayout` or `CompilesCuda(target)` stays correct). Its C++ prelude has `SL_HIP` branches: lane id `__lane_id() & 31`, no
  ldmatrix / movmatrix / `__cvta_generic_to_shared` (loads take the element path), no PTX MMAs.
- `hip_wmma.slang` (included under `SL_TARGET_HIP`) does each `coopMatMulAdd` as one WMMA 16x16x16 (two for int8 / E4M3, K = 32):
  operands and the accumulator are exchanged between the mma.sync and the WMMA layouts with `ds_bpermute` rounds in which all readers of
  one source want the same value (the source picks it from its own lane id). gfx11 and gfx12 differ in the WMMA layouts
  (`__GFX11__`; the `_gfx12` builtins). E4M3 compiles on gfx12 (not listed as a feature), traps on gfx11.
- `tools/hip/wmma_exchange_check.py` mirrors the exchange formulas on 32 simulated lanes and checks A·B + C for both layouts; run it after
  changing them. It checks the index algebra, not the hardware layouts (taken from AMD's RDNA 3 / 4 WMMA documentation): numbers need an
  AMD GPU and #2075.
- Cost: ~24-32 bpermutes and ~300 selects per product; most gfx12 matrix kernels spill a few SGPRs (lane masks) to scratch. Native
  WMMA-layout fragments are #2391. `HipWmmaTests` compiles every product for gfx1100 / gfx1151 / gfx1201; check the instructions with
  `SHARPLIGHT_HIP_DUMP_SOURCE` and the wheel's `llvm-objdump -d --mcpu=<gfx>` (`_rocm_sdk_core/lib/llvm/bin`).

## Matrix cores: MFMA (CDNA, #2392)

`HasMfma` (every CDNA architecture: gfx908 / gfx90a / gfx942 / gfx950) lists the same four matrix features as WMMA. The kernels keep
running as two logical 32-lane warps per wavefront, each owning its fragments in the mma.sync registers; `hip_mfma.slang` (its C++ under
`__GFX9__`; hip_wmma.slang's under `!__GFX9__`, both define `sl_hip_mma`, which the `hip_wmma_*` functions call) multiplies them:

- Decision (of the three options in the issue): **one MFMA pair serves both warps.** When the whole wavefront is active
  (`__builtin_amdgcn_read_exec() == ~0`, a uniform branch), two 16x16x16 MFMAs (MFMA h = the product of half h) run on fragments exchanged across the 64
  lanes with ds_bpermute: 4 rounds per operand (each round serves both MFMAs), 8 per accumulator direction = 24 per pair of products,
  conflict-free (every reader of a source wants the register the source picks from its own lane id). The 32x32x8 shapes would waste
  half their output on the off-diagonal blocks; native 64-lane fragments need a fragment design for #2077's SG-64 lowering (follow-up).
- Otherwise (one warp of the pair skips the product, a 32-thread workgroup, a tail) the product runs **half-locally** on the vector ALU
  (48 bpermutes inside the half and 8 x 16 multiply-adds per lane): ds_bpermute reads 0 from inactive lanes and the MFMA operands
  of a half span all 64 lanes, so the MFMA path needs every lane. Kernels with one warp per workgroup always take this slow path on CDNA.
- Instructions: f16 `mfma_f32_16x16x16f16`; bf16 `mfma_f32_16x16x16bf16_1k` (gfx908: two `16x16x8bf16`); int8 `mfma_i32_16x16x32_i8`
  on gfx94x / gfx950, two `16x16x16i8` on gfx908 / gfx90a; E4M3 `mfma_f32_16x16x32_fp8_fp8` on gfx950 (OCP; not a listed feature;
  the half-local path decodes E4M3 in software), a trap on gfx908 / gfx90a / gfx942 (whose fp8 MFMAs take FNUZ).
- 64-lane subgroups (#2077) drop the matrix features (`HipCodeGenerator.FeaturesFor`, applied by `HipProfileDevice` and the generator's
  artifact descriptor): the fragments are 32-lane ones.
- `tools/hip/mfma_exchange_check.py` mirrors the exchange and the half-local gather on 64 simulated lanes with two independent products and
  checks A·B + C per half; run it after changing the formulas. The MFMA register layouts themselves (A/B lane L: line L % 16, K quarter
  L / 16; D lane L: column L % 16, rows 4 (L / 16) ..) are from AMD's matrix instruction calculator: numbers need an Instinct GPU (#2075).
- ISA of `HipWmmaTests`' kernel (gfx908 / gfx90a / gfx942 / gfx950): the expected `v_mfma_*`, no scratch, SGPR spills into VGPR lanes
  (`v_writelane`, lane masks, as on gfx12's WMMA forms); the half-local path roughly doubles each product's code.

## Kernel census

`tools/hip/census.sh <dump dir>` compiles every Slang kernel of a `SHARPLIGHT_DUMP_KERNELS` dump (any provider's run; library kernels
against today's library with the dumped macros, generated sources as dumped) for the HIP targets and counts failures by first error
(`HipKernelCensusTests.CompilesTheKernelsOfADumpDirectory`, opt-in through `SHARPLIGHT_HIP_CENSUS_*`). hiprtc compiles one kernel at a time
per process (#2078, #2399), so the script runs shards as parallel processes. The dump includes kernels only the
CUDA lowering chooses (cooperative-matrix forms on mma.sync / ldmatrix PTX, `cuda_mma.slang`): the HIP profiles have no `matrix_*`
features, so the HIP lowering never selected them before #2076 (WMMA) / #2392 (MFMA on CDNA); the 2026-12-07 census below predates both,
so count those apart from real failures there.

Census of 2026-12-07 (#2034; ROCm 7.13 pip hiprtc, Slang of main at 95d3c3169): the 7,771 Slang kernels (45 file / entry pairs) of the
#1322 CUDA test-suite dump (`SHARPLIGHT_DUMP_KERNELS` over Cuda.Tests on an RTX 5090, so CUDA's lowering choices); raw results:
artifact `reports/issue-2034-hip-census.tar.gz`.

| Target | Compile | Fail | Cause of every failure |
| --- | ---: | ---: | --- |
| gfx1100 (RDNA 3, wave32) | 3,033 | 4,738 | `__cvta_generic_to_shared` (cuda_mma.slang): `gemm_cm2`, `gemm_sk`, `gemm_mmq`, `gemm_fp8`, `fe`, `fa_mqa` |
| gfx942 (MI300, wave64), before the fp8 fix | 0 | 7,771 | `__hip_fp8_e4m3` unknown: HIP has only the FNUZ fp8 types on gfx942 |
| gfx942 (MI300, wave64) | 3,033 | 4,738 | the same cooperative-matrix forms as on gfx1100 |

All 11 failing entries need `matrix_*` / `MatrixMmaLayout` features, so no kernel the HIP lowering can choose today fails; the 34 others
(attention `main` / decode / combine, matvec / mmvq / skinny / split-K, elementwise, data copies, norms, MoE routing / gather) compile on
both. The dump had no `layernorm_wg`, whose `sl_wave_first` read the lane id with PTX asm (hiprtc: "invalid instruction"); fixed in
common.slang and covered by `HipCodeTests` (wide LayerNorm in the workload). gfx942 fp8: hip_compat.h defines `__nv_fp8_e4m3` /
`__nv_fp8_e5m2` as software OCP formats when `HIP_FP8_TYPE_OCP` is 0 (FNUZ hardware conversions and FNUZ weights are phase 2).

## Testing without AMD hardware

No agent machine has ROCm or an AMD GPU. AMD's ROCm SDK pip packages carry `libamdhip64` and hiprtc (no root, no GPU needed to compile):

    uv venv $SHARPLIGHT_SCRATCH/rocm && . $SHARPLIGHT_SCRATCH/rocm/bin/activate
    uv pip install --index-url https://repo.amd.com/rocm/whl/gfx110X-all/ "rocm[devel]"
    export SHARPLIGHT_HIP_RUNTIME_DIR=$(echo $SHARPLIGHT_SCRATCH/rocm/lib/python3.*/site-packages/_rocm_sdk_core/lib)
    dotnet run --project tests/Sharplight.Hip.Tests -c Release --no-build

Without hiprtc the hiprtc tests skip (no evidence). With the runtime but no GPU, `hipInit` returns `hipErrorNoDevice` (100) and the provider
reports "no AMD GPU". The whole suite with hiprtc takes ~5 min on fedora-ws (ROCm 7.13); HipCodeTests ~4-5 min since the WMMA forms (307 → 243 s with the per-kernel prelude, #2078).
