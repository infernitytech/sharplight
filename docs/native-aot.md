# NativeAOT and trimming

Every library under `src/` is trimming and NativeAOT compatible (`IsAotCompatible`, set for all non-executable projects in
`Directory.Build.props`), including `Sharplight.AspNetCore` since #628. An application can publish with `PublishAot=true`
and host models over the OpenAI and Anthropic endpoints without reflection-based JSON or runtime code generation.

## The check

`tools/aot-check` is an executable that references every project under `src/` and roots each assembly
(`TrimmerRootAssembly`), so ILC's whole-program analysis covers all of their code, not only what the app calls.

```bash
tools/aot-check/run.sh                          # publish, fail on any IL2xxx / IL3xxx warning, HTTP smoke test without models
tools/aot-check/run.sh model.gguf [cpu|cuda:0]  # also load a chat model and query it through the server
tools/aot-check/run.sh model.gguf metal cpu     # one publish, the model checks once per device
CPP_LINKER=gcc tools/aot-check/run.sh           # hosts without clang (NativeAOT links with clang by default)
RID=osx-arm64 tools/aot-check/run.sh ...        # another target (default linux-x64)
```

The executable starts `Sharplight.AspNetCore` on Kestrel (`WebApplication.CreateSlimBuilder`, `AddSharplight`,
`AddCudaProvider`, `AddSharplightHosting`, `AddSharplightServer`) and checks `/health`, `/health/ready`, `/v1/models`,
`/admin/status`, `/metrics` and an invalid request. With a model it also checks `/v1/models/model`, posts chat completions (with
logprobs, streamed, with a `json_schema` and a `json_object` response format, whose answers must parse and match), completions with
logprobs and Anthropic messages (plain and streamed), and checks that `/metrics` counts the requests. Constrained decoding makes even a
tiny model's structured answers valid, so the check needs no capable model.

CI runs both checks with SmolLM2-135M-Instruct Q8_0 (145 MB, `AOT_MODEL_URL` / `AOT_MODEL_SHA256` in the workflows, kept in the
Actions cache) on the CPU: `ci.yml` steps "NativeAOT check" and "NativeAOT CLI" (linux-x64, about 2.5 minutes each on a 112-core
host, mostly ILC), and the `aot` job of `macos.yml` (osx-arm64, the model on Metal and on the CPU, signed with the hardened runtime,
see below).

## The `sharplight` CLI

`samples/Sharplight.Cli` publishes with NativeAOT on request (the default publish stays JIT):

```bash
dotnet publish samples/Sharplight.Cli -c Release -r linux-x64 -p:PublishAot=true -o out   # no clang: -p:CppCompilerAndLinker=gcc
out/sharplight serve model.gguf
```

The executable is called `sharplight` (46 MB), next to the native libraries (Slang, the CUDA runtime compiler). The `.dbg` and
`.pdb` files are debug information and need not be shipped. `tools/aot-check/cli.sh [model.gguf [serve arguments]]` publishes it,
fails on any IL2xxx / IL3xxx warning and starts it; with a model it also runs `--trace` on the CPU, then `serve` (further arguments go
to it, e.g. `--cpu` or `--provider metal`) with `/health`, `/metrics` and a plain, a streamed and a `json_schema` chat completion.
The `--trace` step uses `--chat`, so the model needs a chat template: a base model (SmolLM2-135M without `-Instruct`) stops the
script with "The model has no chat template".

### On a GPU: CUDA and Vulkan, AOT vs JIT (#634; prefill medians of small CUDA prefills: #1316)

RTX 4090 (Ada, driver CUDA 13.3, NVRTC 13.0), Ryzen 9 7950X, .NET 11.0.100, linker gcc (`CPP_LINKER=gcc`, no clang on the host),
Vulkan pinned to the CUDA device with `SHARPLIGHT_VK_DEVICES=0` (Vulkan lists both GPUs of the host). Qwen3-0.6B Q8_0:

- `tools/aot-check/cli.sh Qwen3-0.6B-Q8_0.gguf --provider cuda` and `... --provider vulkan` pass: `serve` loads on the GPU (CUDA:
  189 kernels compiled in 15.1 s with a new kernel cache, Vulkan: 137 in 4.4 s), and the plain, streamed and `json_schema` completions
  (`{"city": "New York"}`), `/health` and `/metrics` answer. No IL2xxx / IL3xxx warning. The first publish with the AVX-512
  companion took 108 s (the x86-64-v4 ILC run 40 s of it), an incremental one 6 s.

`bench/results/s634/aot_vs_jit.sh` runs `sharplight MODEL --provider P --bench 512` with the AOT publish
(`-p:PublishAot=true`) and the JIT publish (framework-dependent, same commit), interleaved, first with an empty
`SHARPLIGHT_COMPILATION_CACHE` (cold) and then twice with the filled one (warm; the two warm runs agree within 1 %, warm2 shown).
"Compile" is the CLI's `Compiled 'decode' in` time (kernel cache lookup or NVRTC / Slang compile, plus building the
segments), "wall" the whole process. Prefill is the median of 5 at 512 tokens, decode the median tok/s:

| Model | Provider | Build | Compile cold | Compile warm | Wall warm | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | CUDA | AOT | 12.9 s | 0.58 s | 1.4 s | 84,582 | 790.9 |
| | | JIT | 13.2 s | 1.07 s | 2.2 s | 78,807 | 785.9 |
| | Vulkan | AOT | 4.4 s | 0.25 s | 2.0 s | 60,918 | 687.4 |
| | | JIT | 4.6 s | 0.68 s | 2.8 s | 60,367 | 694.4 |
| Qwen3-8B Q4_K_M | CUDA | AOT | 17.9 s | 1.55 s | 3.1 s | 14,457 | 166.7 |
| | | JIT | 18.2 s | 2.15 s | 4.2 s | 14,284 | 166.7 |
| | Vulkan | AOT | 7.2 s | 0.83 s | 3.5 s | 8,208 | 160.9 |
| | | JIT | 7.4 s | 1.27 s | 4.4 s | 8,220 | 160.3 |

(Qwen3-8B CUDA cold: the medians of two more cold pairs; the first pair measured 21.7 s AOT and 18.4 s JIT with other agents
compiling on the host, and the two repeats gave 17.9 / 17.9 s AOT, 18.1 / 18.2 s JIT.)

- **GPU speed is the same.** Decode and prefill run the same kernels (the two builds' kernel caches have the same 189 entries
  and keys), GPU ms per decode step 1.17 for both warm. The 7 % prefill lead of AOT on Qwen3-0.6B CUDA is not an AOT effect: that
  prefill takes 6.0 or 6.5 ms per pass, and the median of 5 lands on either. The cold AOT run measured 78,956 tok/s too. With
  `SHARPLIGHT_BENCH_PREFILL_REPEATS=40` both builds have the same best (85,111 / 85,084 tok/s) and medians of 79,316 (AOT) and
  81,242 (JIT). `DOTNET_TieredCompilation=0`, `DOTNET_TieredPGO=0`, AVX-512 off in the JIT and GC settings changed nothing.
- **Cold compiles are the same**: NVRTC and Slang compile the kernels in native code either way (CUDA 13-18 s, Vulkan 4.4-7.4 s).
- **AOT saves the managed warm-up**: a warm load compiles 0.4-0.6 s faster (graph lowering and segment building run as native code
  instead of being JIT-compiled first; the graph optimization alone takes 5 ms instead of 20). The whole warm `--bench` process ends
  0.8-1.1 s sooner (1.4 instead of 2.2 s for Qwen3-0.6B on CUDA).

## The C API library

`src/Sharplight.Native` publishes a shared library with a C header ([c-api.md](c-api.md)); `tools/c-api-check/run.sh` publishes it, fails
on any IL2xxx / IL3xxx warning and runs a C program against it. `.github/workflows/c-api.yml` does that for linux-x64, osx-arm64 (signed
with the hardened runtime, no `allow-jit`) and win-x64 on their own runners, against the release package of each (c-api.md "Distribution").

## macOS: hardened runtime

Notarization requires the hardened runtime (`codesign --options runtime`). A JIT app needs the entitlement
`com.apple.security.cs.allow-jit` under it; a NativeAOT build does not, since it generates no code at run time (Metal shaders are compiled
by the Metal driver, which is not executable memory of the process). The `aot` job of `macos.yml` checks this: `tools/aot-check/codesign.sh`
(`AOT_CODESIGN` in `publish.sh`) signs every Mach-O of the published check and CLI ad hoc with `--options runtime` and
`tools/aot-check/hardened-runtime.entitlements`, verifies the signature, the runtime flag and the absence of `allow-jit` /
`allow-unsigned-executable-memory`, and then runs the model checks on Metal and the CPU.

The entitlements file holds only `com.apple.security.cs.disable-library-validation`. It stands in for the Developer ID: library
validation refuses to map a library with no Team ID into a hardened process, and ad hoc signatures have none. With a Developer ID
every library of the app carries its Team ID, so a notarized NativeAOT app needs no entitlement. Notarization itself needs an Apple
Developer account and is not part of CI ([macos.md](macos.md#signing-and-notarization-to-do)).

The ad hoc check does need `disable-library-validation` (measured on the Mac mini, #687): without any entitlement (`AOT_CODESIGN=none`)
and with a new kernel cache, the first Metal kernel compile loads Slang and `dlopen` refuses it: "code signature in <…>
'…/libslang-compiler.dylib' not valid for use in process: mapping process and mapped file (non-platform) have different Team IDs"
(`DllNotFoundException` from `SlangGlobalSession.Create`, the check aborts). The executable is ad hoc too, so "different Team IDs" means
"none on either side". With a warm kernel cache the same build passes on Metal and the CPU, since no kernel is compiled, but
`libMoltenVK.dylib` is refused just as quietly (no Vulkan device is listed). So an ad hoc hardened build works only while
nothing needs Slang or MoltenVK. The job's step "NativeAOT check with library validation (diagnostics)" (`continue-on-error`) keeps
measuring this on the runner's macOS; it is expected to fail with that message.

Every step of the job reports itself as a check-run annotation (`tools/aot-check/ci-step.sh`: title `aot-step <name>`, the time it took,
or on failure its exit code, trim/AOT warnings, `aot-check:` lines, exceptions and last lines), since the mirror's job logs are not
readable without a token: `bench/arm64/read_ci_results.py --aot [--run RUN_ID]`.

Outcome of the first runs (#685):

- No run had executed the job by the time #685 was done: main's macos.yml runs share one concurrency group, and each new push
  replaced the pending run (46778531903 with #657, 46778722508, ... cancelled before starting). Reading the scripts showed that
  the signing step could not pass: `codesign.sh` refused the entitlements file because it searched the whole file for
  `allow-jit`, and the plist's comment names it. It now looks at `<key>` elements only.
- First annotated run on main, 46820010803 (#687): steps "check" and "library-validation" failed after 0 s with
  `publish.sh: line 17: extra[@]: unbound variable`. macOS's bash 3.2 treats an empty array as unset under `set -u`, and `run.sh`
  passes no extra `dotnet publish` arguments. On the runner the scripts then went on: `codesign.sh` reported "signed 0 Mach-O
  file(s)" for a folder that did not exist, and the missing executable ended the step. "cli" passed (4 min 45 s): `cli.sh` passes
  `-p:PublishAot=true`, so its array is not empty. The model came from the actions cache, so no model step ran. Fixed in #687:
  `${extra[@]+"${extra[@]}"}` (and in `tools/c-api-check/run.sh`'s `entitlements`); `publish_aot` fails when `dotnet publish`
  wrote nothing, and `codesign.sh` fails on a missing folder or when it signed no Mach-O file.
- Mac mini (Apple M6, macOS 27.2, .NET 11.0.100, bash 3.2; #687), SmolLM2-135M-Instruct Q8_0 (`shasum -a 256 -c` OK):
  - `RID=osx-arm64 AOT_CODESIGN=…/hardened-runtime.entitlements tools/aot-check/run.sh model.gguf metal cpu`: passes, no IL2xxx /
    IL3xxx warning (ILC prints only `xcodebuild requires Xcode` from `xcode-select` and linker debug-map warnings, both harmless).
    `codesign.sh` signs `libslang-glslang.dylib`, `libslang-compiler.dylib`, `libMoltenVK.dylib` and `Sharplight.AotCheck` (4 files;
    the CLI: the two Slang libraries and `sharplight`, 3 files; since #1112 publishes have no `libslang-glslang.dylib`, one file less). `find -perm -u+x` picks exactly these: `.pdb` / `.xml` / `include/` /
    `licenses/` are not executable, and `Sharplight.AotCheck.dSYM/Contents/Resources/DWARF/…` is skipped by its path. The
    `codesign --verify --strict` and runtime-flag checks pass. Every HTTP check passes on Metal (MoltenVK lists the GPU too) and on the CPU.
  - `AOT_CODESIGN=none` with a new `SHARPLIGHT_COMPILATION_CACHE` on Metal: fails, library validation refuses Slang (above). The
    entitlement stays.
  - `tools/aot-check/cli.sh model.gguf --provider metal` with the entitlements: passes (trace on the CPU, serve on Metal, plain,
    streamed and json_schema completions).
  - Times (host shared with other agents, load average ~7.5, build outputs already up to date): publish + sign 53-58 s for the check
    and for the CLI. The check alone takes 4 s on Metal with a cold kernel cache, under 1 s warm, and 1 s on the CPU. `run.sh … metal cpu`
    takes 35-63 s end to end, `cli.sh` 90 s. The runner's "cli" step took 4 min 45 s, about 3x the M6 (3-core VM, cold NuGet and build).

## CPU instruction set

ILC compiles for a fixed baseline (`IlcInstructionSet`; x86-64-v2 on x64 when it is not set), and only some instruction sets above it
are checked at run time. Measured with ILC 11.0.0 on a Ryzen 9 9950X, which has all of them (`IsSupported` in the native binary):

| `IlcInstructionSet` | Avx2 / Fma | AvxVnni | `Vector256` accelerated | Avx512 F/BW/VL | Avx512Vbmi, AVX-512 VNNI | CPU kernel tier |
| --- | --- | --- | --- | --- | --- | --- |
| not set (x86-64-v2) | no | no | no | no | no | v128 |
| `avx` (don't use) | run time | run time | no | no | no | avxvnni |
| `x86-64-v3` | yes | run time | yes | no | no | avxvnni |
| `x86-64-v4` | yes | run time | yes | yes | run time | avx512vnni |
| `native` (this host) | yes | yes | yes | yes | yes | avx512vnni |

"Run time" sets are ILC's optimistic ones: a check is a test of a flag read at startup, and the code behind it is compiled. `no` is a
compile-time false: the code behind it is not in the binary, so the kernels can't select it, however they write the check. ILC
(`InstructionSetHelpers.cs`) only makes VEX sets (AVX2, FMA, AVX-VNNI) optimistic when the baseline has AVX, and AVX-512 VNNI / VBMI
only when it has AVX-512; AVX-512 itself is never optimistic. So one binary can't both run on a CPU without AVX-512 and use it where
it exists: an application that wants both ships two builds. A binary whose baseline the CPU lacks exits with an error at startup (the
runtime's own check, not tried here). `--devices` shows which sets a build uses.

An `avx` baseline looks like the answer for AVX2 but isn't: prefill drops to 53 tok/s, 10x slower than ILC's default, most likely
(not profiled) because `Vector256` is not accelerated there and its operations in the AVX2 kernels become software fallbacks.

On Arm64 nothing needs to be set (#707). ILC 11.0.0's code for each check, read from its own disassembly (`--codegenopt:JitDisasm`, the
`IsSupported` checks the CPU kernels use, compiled for each RID without `IlcInstructionSet` and with some baselines):

| Target (`IlcInstructionSet`) | `AdvSimd.Arm64` | `Dp` (`sdot`, `neondot` tier) | `Rdm` | `Sve` |
| --- | --- | --- | --- | --- |
| linux-arm64, win-arm64 (not set: armv8.0) | yes | run time | run time | no |
| osx-arm64 (not set: `apple-m1`) | yes | yes | yes | no |
| `armv8.2-a` | yes | run time | yes | no |
| `armv8.2-a,dotprod`, `armv8.4-a`, `apple-m1` | yes | yes | yes | no |

`dotprod` and `rdma` are in ILC's optimistic sets on Arm64, so at the default baseline `Dp.IsSupported` is a test of the flag read at
startup and the `sdot` code behind it is compiled (also in the CLI's own linux-arm64 publish: `CpuIsa.IsSupported(NeonDot)` is the
`neon` constant and a test of that flag): the `neondot` kernels run wherever the CPU has dot products, and the library still
loads on armv8.0 cores without them (Cortex-A53 / A72, e.g. a Raspberry Pi 4), which then run the `neon` tier. The kernels test
`Dp.IsSupported` once per matmul dispatch next to a static field (`CpuIsa.UseNeonDot`), so a compile-time true would save nothing
measurable; a higher baseline would only cost those CPUs. `Sharplight.Cpu.targets` therefore sets nothing for `*-arm64` (osx-arm64 is
`apple-m1` anyway). The CPU kernels use no SVE (it is not optimistic either). macos.yml's `linux-arm64` job checks this on the Neoverse N2
runner: it publishes the CLI with the default and with `armv8.2-a,dotprod`, fails when the default build does not run `neondot`, and times
`--cpu --bench 128` of both against the JIT (`bench/arm64/aot_isa_bench.sh`, "aot-isa <model>" notices). The first main run
(46820010803, f9296083) stopped at the second publish: MSBuild splits `-p:` values at commas (MSB1006 "Property is not valid.
Switch: dotprod"), so the script passes `-p:IlcInstructionSet=armv8.2-a%2Cdotprod`.

The fixed step's first notices are in main run 46835523539 (4165c332, 2026-12-02). Of the 16 main runs from there to 46934558699
(3e930db), 9 have "aot-isa" notices (the others have none). All 9 report the `neondot` tier for all three builds, and the default
build's prefill is within noise of `armv8.2-a,dotprod` and of the JIT (#828). This is the Neoverse N2 runner (`ubuntu-24.04-arm`),
`--cpu --bench 128` with the default threads, 2 rounds per run. Prefill is the median of 5 per round. The table gives the median
over the 18 rounds and the range without the outliers described below:

| Model | Build | prefill tok/s, median (range) | decode median tok/s |
| --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | JIT | 433 (418-446) | 57.2 |
| | AOT, default (armv8.0 + run-time `Dp`) | 433 (419-443) | 57.2 |
| | AOT, `armv8.2-a,dotprod` | 435 (427-441) | 57.3 |
| Qwen2.5-0.5B Q4_K_M (the notice says `smoke`) | JIT | 480 (473-497) | 59.7 |
| | AOT, default | 490 (485-501) | 60.1 |
| | AOT, `armv8.2-a,dotprod` | 489 (477-498) | 60.4 |

A compile-time `Dp` gains nothing measurable: the default build's prefill is -0.5 % (Q8_0) and +0.2 % (Q4_K_M) against it. Both
AOT builds are 0-2 % ahead of the JIT (x64 #633: AOT within ~5 % of the JIT). The ranges leave out 7 single rounds of the AOT builds
at 60-75 % of the median (prefill 370 and 345 tok/s, decode 35-39 tok/s). All of them are in round 1, they hit the default and the
`armv8.2-a,dotprod` build alike, and round 2 of the same build is back at the median, so they are noise of the shared runner. Arm64
keeps ILC's default baseline.

`read_ci_results.py` fetches the notices anonymously through the API (60 requests an hour per IP; it sends `GITHUB_TOKEN` when that is set). When that limit is used up, the
run's page `https://github.com/infernitytech/sharplight/actions/runs/<id>` lists the same annotations.

The Sharplight.Cpu package (`buildTransitive/Sharplight.Cpu.targets`; `Directory.Build.targets` imports it for the projects of this
repository) therefore sets `IlcInstructionSet=x86-64-v3` for NativeAOT applications on linux and windows x64 that don't set it, the
CLI included. Android x64 (`linux-bionic-x64`) is left at x86-64-v2, its ABI's baseline (#797, [android.md](android.md) "Build"). Such an application needs a CPU with AVX2. Set `-p:IlcInstructionSet=x86-64-v2` for older CPUs, `x86-64-v4` for AVX-512
hosts or `native` for the build host. The CLI can also ship both builds (below).

Qwen3-0.6B Q8_0 on a Ryzen 9 9950X, `--cpu --threads 8 --bench 256`, range over 2 rounds on a host with other load (#633):

| Build | prefill best tok/s | decode median tok/s |
| --- | --- | --- |
| JIT | 2620-2753 | 69-70 |
| JIT, `SHARPLIGHT_CPU_ISA=avxvnni` | 1830-1859 | 68 |
| AOT, `x86-64-v2` (ILC default) | 515-518 | 44-45 |
| AOT, `x86-64-v3` (the targets' default) | 1745-1798 | 64-67 |
| AOT, `x86-64-v4` | 2676-2708 | 68-69 |

AOT code is as fast as JIT code on the same tier (within about 5 %); the rest of the difference is the tier. `OptimizationPreference=Speed`
changed nothing (#631).

### AVX-512 companion

A download that should run on every AVX2 CPU and still use AVX-512 where it exists ships two executables (#636): the CLI publishes the
x86-64-v4 build next to the x86-64-v3 one when asked.

```bash
dotnet publish samples/Sharplight.Cli -c Release -r linux-x64 -p:PublishAot=true -p:SharplightAvx512Companion=true -o out
# out/sharplight (x86-64-v3) and out/sharplight-avx512 (x86-64-v4), one set of native libraries
```

`sharplight` checks at startup (`Avx512Companion.cs`, before anything else runs) whether an x86-64-v4 image starts on this host and, if
so, hands over to `sharplight-avx512` next to it:

- Host check: CPUID leaf 7 has AVX-512 F, BW, CD, DQ and VL, and the OS saves their register state: on Linux the `/proc/cpuinfo` flags
  (the kernel drops the avx512 flags when it doesn't enable that state), on Windows `IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE)`.
  `DOTNET_EnableAVX512F=0` (and the other `DOTNET_Enable*` switches that would make the v4 image refuse to start) keep the v3 build.
- Linux: `execv`, so the v4 build is the same process (pid, arguments, environment, open terminal and signals); `ps` shows
  `sharplight-avx512`. Windows: a child process on the same console. The parent ignores Ctrl+C, which the child gets too, waits and
  returns the child's exit code. If the companion can't be started, `sharplight` prints why and carries on as the v3 build.
- Only NativeAOT x64 builds without AVX-512 hand over; JIT builds and the companion itself never do. A missing `sharplight-avx512` changes
  nothing, so a distribution can leave it out. `SHARPLIGHT_AOT_COMPANION=0` stays in the v3 build (A/B runs); `=force` skips the host
  check.
- `--devices` shows the tier in use (`isa=avx512vnni` from the companion, `avxvnni` / `avx2` from the v3 build).

The companion is a second ILC run (about as long as the first, own `obj/.../avx512/` folders) and adds ~46 MB. `tools/aot-check/cli.sh`
publishes it on linux-x64 / win-x64 (`AOT_AVX512_COMPANION=0` skips it) and checks that `sharplight` runs the AVX-512 kernels exactly when
`/proc/cpuinfo` lists the five sets, and never in the v3 build. A separate v4 kernel library behind a C ABI (one executable) would save
the second copy of everything else, but it would split the CPU provider across two runtimes, so it is not built.

Measured on a Ryzen 9 9950X (Zen 5, AVX-512, Fedora, #734), Qwen3-0.6B Q8_0, `sharplight MODEL --cpu --threads 8 --bench 256`, with
other jobs on the machine (load ~12), best of 5 prefill runs (median in brackets):

| Run | Kernels | Prefill 256 tok/s |
|---|---|---|
| `sharplight` (hands over to `sharplight-avx512`) | avx512vnni | 2733 (2658) |
| `SHARPLIGHT_AOT_COMPANION=0 sharplight` | avxvnni | 1735 (1682) |
| `DOTNET_EnableAVX512F=0 sharplight` (stays v3, starts cleanly) | avxvnni | 1739 (1707) |

That is the v4 vs v3 gap of #633 (~2690 vs ~1770). `serve` started as `sharplight` runs as pid N with `/proc/N/exe` =
`sharplight-avx512`, and SIGINT to that pid shuts it down with exit code 0. The second ILC run made a clean native publish 68 s
instead of 36 s on that machine.

CI (#750): `cli.sh` prints `aot-check: CPU kernels x86-64-v3 build …, x86-64-v4 build …, sharplight runs … (N/5 AVX-512 sets in
/proc/cpuinfo)` and `aot-check: publish with the AVX-512 companion took … s, of which the x86-64-v4 publish … s` (the csproj target
times its second publish). Both steps that run it report those lines as `aot-step` annotations, readable without a token:

- ci.yml "NativeAOT CLI" (linux-x64, ubuntu-latest): `bench/arm64/read_ci_results.py --workflow ci.yml --aot`.
- c-api.yml win-x64 (windows-latest, Git Bash), step "sharplight CLI with the AVX-512 companion" (`aot-step win-x64 cli`): the only
  run of the Windows hand-over (child process). Without a model it publishes both executables and checks the kernels of `sharplight
  --devices`. Under MSYS `"$out/bin/sharplight"` starts `sharplight.exe` (Cygwin adds the extension), and Cygwin builds
  `/proc/cpuinfo` from CPUID, so the same check as on Linux applies. The step comes after the package upload and may fail
  (`continue-on-error`) without holding back the C API's NuGet / release jobs. `read_ci_results.py --workflow c-api.yml --aot`.

No ci.yml run on main had reached "NativeAOT CLI" since #636 when #750 was done. ci.yml cancelled the running main run on every
push (`cancel-in-progress: true`), and with a run taking 30-45 min and merges every few minutes, all 369 main runs from
46749950620 (742f81f4, 2026-12-01 21:32 UTC, before #734) to 46821204726 were cancelled, none of them past `build-test`'s first
steps. Main pushes no longer cancel a running run, as in c-api.yml (pull requests still do).

First results (#812):

- win-x64, c-api.yml 46823731248 (9fabb1b9, 2026-12-02), the first main run with #750: `aot-check: CPU kernels x86-64-v3 build
  avx2, x86-64-v4 build avx512vnni, sharplight runs avx512vnni (5/5 AVX-512 sets in /proc/cpuinfo)`. The windows-latest runner has
  AVX-512 (VNNI), Cygwin's /proc/cpuinfo lists all five sets, `SHARPLIGHT_AOT_COMPANION=0 sharplight` stays on avx2, and plain
  `sharplight` hands over to `sharplight-avx512.exe` (the child process of `Avx512Companion.RunChild`) and reports its kernels. The
  publish with the companion took 203 s, of which the x86-64-v4 publish 73 s (36 %; 9950X: 32 of 68 s, 47 %: the hosted runner's
  first publish also restores and builds). The step was green in all ten win-x64 runs up to 7f7217bc (2.5-4.3 min), so the MSYS
  path handling of cli.sh needs no fix. It keeps `continue-on-error`: it is the only check of the Windows hand-over, but a CLI
  failure there should not hold back the C API's NuGet / release jobs (it still shows as a failed step and an error annotation).
- linux-x64 (ci.yml): main runs are no longer cancelled while running. The run of 89365d95 (46821506895, created 06:02 UTC, before
  #750's workflow change, which governs the runs after it) completed after 61 min. Its "NativeAOT CLI" step passed, but it predates
  #750 and has no annotation; its Test step failed (#829, #868). The first run with #750 (46828620969, 58c3b6bd, created 06:56 UTC)
  waited 1 h for a macOS runner for its osx-arm64 smoke job, which `build-test` needs (44 queued Packages runs: packages.yml had no
  concurrency group, so every merge queued native.yml's macOS jobs and held the account's macOS runners), and then failed in
  `build-test`'s "Verified catalog" step (#856, fixed after that commit) before "NativeAOT CLI". The next one (46841657898, 13ae2767)
  had its macOS `native` jobs still queued after 2 h. packages.yml now groups main runs like ci.yml. The ci.yml queue itself is
  bounded: one running run and one pending run, which each push replaces (48 of 51 main runs since #750 ended as "cancelled" that
  way, none of them while running). The linux-x64 kernels and publish times are still to be read.
- linux-x64, second look (#895, 2026-12-02 ~10:45 UTC): still no `aot-step cli` annotation. 46841657898 (13ae2767) was the first
  ci.yml main run with #750 to reach `build-test`, and it failed there after 21 s in "Style checks"
  (`tools/check-one-type-per-file.py`: three files from #810 and #21 with more than one type, #899). "Style checks" is
  `build-test`'s first step, so Build, NativeAOT check, NativeAOT CLI and Test were all skipped. Every main run fails the same
  way until #899 is merged. The run took 2 h 4 min from creation (08:28:54) to completion (10:32:23 UTC): the macOS `native`
  jobs waited 82 min for a runner (created 08:40:51, started 10:02:45) and its osx-arm64 smoke job another 21 min (10:07:46 to
  10:29:17); the Linux and Windows jobs started within seconds. The Packages queue had drained by 10:35 UTC (35 runs queued at
  09:53, 1 at 10:35, with packages.yml grouped since #812). The macOS waits are not gone, though: the next run, 46857317863
  (e6a1a84f, after #812), still had its macOS jobs queued 19 min after they were created (10:32:24 to 10:51 UTC), with one
  Packages run queued; the C API, macOS and ARM64 and Studio workflows share the account's macOS runners. The kernels and
  publish times are read by #901 once #899 is merged.
- linux-x64, first annotation (#901): ci.yml 46870338833 (1338dc88, the first main run with #899 to complete, all jobs green):
  `aot-check: CPU kernels x86-64-v3 build avx2, x86-64-v4 build (does not start here), sharplight runs avx2 (0/5 AVX-512 sets in
  /proc/cpuinfo)`. That ubuntu-latest runner had no AVX-512, unlike windows-latest in #812, so `sharplight` correctly stayed on the
  v3 build. With 0/5 sets, the run checks only the "no AVX-512" half of the rule (v4 exactly when 5/5). The hand-over itself still
  runs only on win-x64 in CI (and on the 9950X locally). The publish with the companion took 221 s, of which the x86-64-v4 publish
  79 s (36 %, the same share as win-x64's 73 of 203 s; 9950X 32 of 68 s). The whole "NativeAOT CLI" step took 3 min 44 s. The run
  took 40 min 41 s from creation (11:21:08) to completion (12:01:49 UTC), with no runner waits: the macOS `native` jobs and the
  osx-arm64 smoke job each started 3 s after they were created (11:25:01 and 11:32:11), and `build-test` ran from 11:34:35 to
  12:01:49. The run before it (46857317863, e6a1a84f, without #899) waited 21-22 min for macOS runners (created 10:32:24,
  started 10:53:24 / 10:54:08) and failed in "Style checks" at 11:01:12, so the macOS wait had dropped from 82 to ~21 to 0 min.

## WebAssembly

The engine runs in WebAssembly (#2092): `Sharplight.Core`, the CPU provider and the GGUF importer, unchanged, in a `browser-wasm` app
on .NET's Mono WebAssembly runtime (the `wasm-tools` workload; NativeAOT itself has no WebAssembly target outside the experimental
NativeAOT-LLVM branch, and `wasi-wasm` is experimental). The libraries' trimming cleanliness carries over: the trimmed publish has no
IL warnings. The app registers only what exists there — `AddSharplightTasks()`, `AddGgufImporter()`, `AddSharplightArchitectures()`,
`AddCpuProvider()` — not `AddSharplight()`, whose Vulkan, Metal, audio and video registrations load native libraries.

```bash
dotnet workload install wasm-tools
tools/wasm-check/run.sh model.gguf [MAX_TOKENS]          # Mono interpreter: ~45 s publish, 17 MB of _framework
WASM_AOT=1 tools/wasm-check/run.sh model.gguf             # Mono AOT to WebAssembly: ~5.5 min publish, 56 MB, ~10x faster
```

`tools/wasm-check/Sharplight.WasmCheck` (SDK `Microsoft.NET.Sdk.WebAssembly`, not in `Sharplight.slnx` because it needs the
workload) loads the model on the CPU and generates greedily; `main.mjs` runs it under Node and copies the model into the runtime's
in-memory file system (Emscripten MEMFS). `run.sh` fails on trim warnings, then runs the same program on the host
(`Sharplight.WasmCheck.Host`, `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT=1 SHARPLIGHT_CPU_INT_DOT_MAX_ROWS=4`: the
kernels WebAssembly gets, bit for bit) and fails when the token
ids differ. CI (`ci.yml`, step "WebAssembly check") runs the interpreter build with SmolLM2-135M-Instruct Q8_0.

What WebAssembly gets: one thread in the default build (`Environment.ProcessorCount` is 1, the CPU device reports `threads=1`; several
threads: below), SIMD128 only
(`Vector128.IsHardwareAccelerated`, no `Vector256`, no fused multiply-add), so the CPU provider runs its `v128` tier (`isa=v128`)
with integer dot products (#2124): decode-sized matmuls (1-4 rows) quantize the activations to 8 bits and run the fused integer dots
of the Arm64 `sdot` kernels on `IntDotSdotV128` (bytes sign-extended in place by `i16x8` shifts, `i32x4.dot_i16x8_s`, the same int32
lanes as `sdot`; float FMAs through f64x2, `Vec128.FusedMultiplyAdd`, bit for bit the FMA hosts'); from 5 rows they take the f32 row /
GEMM paths, which dequantize a weight row once for all rows (`MatMulOp.IntDotMaxRows`). #2092 added generic `Vector128`
forms of the row decoders' stores (`Simd.StoreI8x16` / `StoreU8x16`, rounding exactly as the scalar loop) and of `Simd.Dot4` /
`Dot4x2` (unfused, `Simd.V128.cs`); before, that tier fell to scalar loops outside NEON. Mono's WebAssembly AOT compiler leaves some
generic `Vector128` operations as out-of-line software calls — int16 `ShiftLeft` / `ShiftRightArithmetic` and `FusedMultiplyAdd`
(four calls of `fmaf`) at least — so hot WebAssembly loops use `PackedSimd` explicitly; check a profile for `corlib_System_Runtime_Intrinsics_Vector128_*`
frames.

SmolLM2-135M Q8_0, "The capital of France is", 16 greedy tokens, Node 24 (V8) on an EPYC 7543 (9031898e6dc8), all with the same
token ids:

| build | prefill (5 tokens) | decode |
|---|---|---|
| browser-wasm, Mono interpreter, before the `Vector128` kernels | 1.0 tok/s | 0.5 tok/s |
| browser-wasm, Mono interpreter (8 tokens) | 2.9 tok/s | 0.8 tok/s |
| browser-wasm, Mono AOT, before the `Vector128` kernels | 6.2 tok/s | 3.1 tok/s |
| browser-wasm, Mono AOT | 24.0 tok/s | 6.0 tok/s |
| browser-wasm, Mono AOT, int8 dot products (#2124; Ryzen 9 7950X, Node 22, before on that host: 49 / 15 tok/s) | 48 tok/s | 27 tok/s |
| host JIT, 1 thread, `scalar` tier | 5.2 tok/s | 3.3 tok/s |
| host JIT, 1 thread, `v128` without SSSE3 (before the `Vector128` kernels) | 17.5 tok/s | 23.8 tok/s |
| host JIT, 1 thread, AVX2 | 27.5 tok/s | 38.8 tok/s |

Profile a build with `-p:RunAOTCompilation=true -p:WasmNativeStrip=false` (function names stay in the binary) and
`node --cpu-prof main.mjs model.gguf` (`-p:WasmEmitSymbolMap=true` writes `dotnet.native.*.js.symbols`, which maps the profile's
`wasm-function[N]` frames to names when they lack them). After #2092 a decode step spent ~41 % in `Quant.Q8_0` (dequantizing weight rows)
and ~28 % in `Dot4` / `Dot4x2`; after #2124 ~62 % in the fused Q8_0 dot (benchmarks/2124.md). Open work: a WebGPU provider (#2093). Native code is reachable from the browser build through
`DllImport` into C linked into `dotnet.native.wasm` (`NativeFileReference`, Emscripten) or through `[JSImport]`.

### Several threads (web workers)

`-p:WasmEnableThreads=true` (#2125) builds the multithreaded runtime: every .NET thread is a web worker, `Environment.ProcessorCount`
is `navigator.hardwareConcurrency`, and the CPU provider's workers (`CpuParallel`, one per processor less one, or
`DeviceOptions.Threads`) run on their own workers. SmolLM2-135M Q8_0 in Chrome, AOT, 9950X: decode 17 / 32 / 52 / 71 tok/s and
prefill (341 tokens) 112 / 209 / 378 / 590 tok/s with 1 / 2 / 4 / 8 threads, the same token ids as the host
([benchmarks/2125.md](benchmarks/2125.md)).

```bash
WASM_THREADS=4 tools/wasm-check/run.sh model.gguf               # interpreter, threaded, in headless Chrome
WASM_AOT=1 WASM_THREADS=4 tools/wasm-check/run.sh model.gguf    # AOT
tools/wasm-check/bench-threads.sh model.gguf [MAX_TOKENS]       # 1 / 2 / 4 / 8 threads, decode and prefill, AOT
```

What a threaded app needs:

- **A browser, not Node.** The threaded runtime refuses shell environments ("This build of dotnet is multi-threaded, it doesn't
  support shell environments like V8 or NodeJS"). The page must be cross-origin isolated (`crossOriginIsolated`, for
  `SharedArrayBuffer`): serve it with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (or
  `credentialless`). `tools/wasm-check/browser-run.mjs` serves the published `wwwroot` with those headers and drives headless Chrome over
  the DevTools protocol (no packages); `browser.html` / `browser.mjs` are the page.
- **The engine is off the main thread by itself.** The runtime starts Main on its "deputy" web worker (`Managed Main Deputy`); the
  page's thread only runs JavaScript and calls into .NET asynchronously (`jsThreadBlockingMode` `PreventSynchronousJSExport`: a
  synchronous `[JSExport]` call from the page throws). Call the engine through async `[JSExport]` methods or `dotnet.run()`, never
  through synchronous exports. The check's page runs a 10 ms ticker: no stall over 50 ms while generating; the one stall (~70 ms for the
  145 MB model) is the model load, because Emscripten runs every file-system call on the page's thread and the GGUF reader maps the
  file (MEMFS copies a mapped file). It grows with the model; the browser sample (below) places the model in linear memory so the mapping is in place, without a second copy, but the file-system calls still run on the page's thread.
- **Enough pre-started workers.** A thread starts only on a web worker the runtime started in advance
  (`pthreadPoolInitialSize`, default 7); a thread beyond that pool waits forever ("Failed to find unused WebWorker, this may deadlock",
  with diagnostic tracing). The pool must cover the runtime's own threads (deputy, I/O, finalizer, thread pool gate, ...), the thread
  pool, the engine's session thread and the CPU provider's `ProcessorCount - 1` workers: the check bounds the thread pool
  (`ThreadPool.SetMaxThreads(Environment.ProcessorCount, ...)` when `OperatingSystem.IsBrowser()`) and starts
  `2 × hardwareConcurrency + 8` workers (`dotnet.withConfig({ pthreadPoolInitialSize })`).
- The single-threaded build stays the default (Node, CI's "WebAssembly check"); the threaded build's intermediates go to `obj/mt`.
  CI's "WebAssembly check (threads)" runs the threaded interpreter build with 2 threads in Chrome.

### In a web page

`samples/Sharplight.WebSample` (#2126, [web.md](web.md)) chats in the browser: the runtime in a web worker, a `[JSExport]` /
`[JSImport]` API (`WebChat.cs`), the GGUF downloaded with `fetch` into the origin private file system and streamed tokens. Memory: a model
lives in linear memory, at most 4 GiB on wasm32 — the prebuilt runtime declares 2 GiB, so the sample relinks it with
`EmccMaximumHeapSize=4294967296` (`WasmBuildNative=true`); model, KV cache and runtime together must fit, about 3 GB of GGUF. There is no
mmap: `MappedFile` / `MappedWeightSource` go through Emscripten's emulation, which copies the file into fresh linear memory unless the
in-memory file's contents already are linear memory; the sample places the model there so it exists once (web.md, "Memory"). On WebAssembly
`BackgroundCompute.StreamAsync` returns to the event loop (a 1 ms timer) after each streamed item, or a single-threaded runtime runs the
whole generation before the consumer or the host's events get a turn.

## Rules for library code

The analyzers (IL2026 / IL3050 and friends) report most problems at build time. In the libraries under `src/` they are errors
(#657): `Directory.Build.props` adds `trimming.globalconfig`, which raises the analyzer categories Trimming (IL2xxx), AOT and
SingleFile (IL3xxx) to errors, so a violation fails `dotnet build`, not only the NativeAOT publish. The analyzers also run on the
samples and tools as warnings: `Directory.Build.props` is read before a project sets `OutputType`, and the CLI depends on it (#631);
the publish of `tools/aot-check` fails on them there.

- JSON: no `JsonSerializer` calls with `JsonSerializerOptions` alone. Use a source-generated `JsonSerializerContext`
  (`ModelDescriptionJsonContext`, `ComponentConfigJsonContext`, ...) and pass its `JsonTypeInfo`, or write JSON with
  `JsonNode` / `Utf8JsonWriter`. Component configuration values in architecture adapters go through
  `ComponentConfig.Element(...)` (Core) or the project's own context.
- `JsonArray.Add(x)` with an argument whose static type is not `JsonNode` (a `JsonObject`, a string, a number) binds to
  the generic `Add<T>`, which needs reflection: cast the argument, `array.Add((JsonNode)new JsonObject { ... })`.
- Anonymous types are not serializable under AOT: build a `JsonObject` instead.
- Arrays of a runtime element type: `Array.CreateInstanceFromArrayType(typeof(T[]), n)` when the array type is a type
  argument, or a `switch` over the known element types; not `Array.CreateInstance(Type, ...)`.
- ASP.NET Core endpoints are `RequestDelegate` lambdas (`routes.MapPost(path, http => ...)`) that read the body with
  `HttpJson.ReadBodyAsync` and write `JsonNode`s, so no request delegate generator is needed. Don't map `Delegate` handlers
  with parameter binding.

## Globalization (ICU)

Hosts often publish with `InvariantGlobalization=true` (the C API library does, #649): on Linux a .NET program without libicu stops
at its first culture lookup otherwise. Sharplight is meant to give the same results with and without ICU (#646):

- Unicode normalization goes through `Sharplight.Text.UnicodeNormalizer` (Core, internal), never `string.Normalize` /
  `IsNormalized`. In invariant mode those return their input unchanged without an error, so NFC / NFKC tokenizers (Unigram,
  WordPiece's accent stripping, BPE presets with NFC, `TokenOffsets`, Kokoro, DeepSeek V4.1 Engram) produced other token ids:
  14 of 24 multilingual lines on deberta-v3-base and Raon-1-mini, 6 of 24 on a multilingual BERT. The normalizer implements UAX #15
  from tables generated out of the Unicode 15.1 UCD (`tools/unicode/gen-normalization-data.py`, the version of ICU 74), passes
  the full NormalizationTest.txt, and gives the same ids as ICU on those tokenizers at about the same speed.
- Casing (`ToLowerInvariant` / `ToUpperInvariant`), parsing and formatting with `CultureInfo.InvariantCulture`, ordinal
  comparisons (`StringComparison.Ordinal`, `StringComparer.Ordinal`) behave the same in both modes; culture-dependent calls
  (`ToLower()`, `IndexOf(string)` / `StartsWith(string)` / `EndsWith(string)` without a comparison, `Comparer<string>.Default`,
  `RegexOptions.IgnoreCase` without `CultureInvariant`) do not, so don't use them on model input, names or metadata.
- CI runs the tokenizer and normalization tests of Sharplight.Core.Tests a second time with
  `DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1` (step "Tokenizers without ICU"); the runtime then does not load ICU at all.
