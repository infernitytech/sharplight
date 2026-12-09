# macOS and Apple Silicon

Status of the macOS track. Rounds 1 and 2 (MoltenVK, NEON CPU kernels, Studio `.app`) and Metal rounds 1-4 are all merged
into `main`; the `macos/*` branches were deleted after the branch audit of 2026-11-26 (#36). Sharplight runs on Apple
Silicon Macs with the CPU provider (NEON kernels), with the native Metal provider ([`Sharplight.Metal`](#native-metal-provider))
and, opt-in, with the Vulkan provider through MoltenVK (the `Sharplight.Vulkan.MoltenVK` package; since #661 the CLI, Studio and
samples ship Metal + CPU only, see [Vulkan through MoltenVK](#vulkan-through-moltenvk)). The `macos/round-N` / `macos/metal-rN` branch names below are
historical.

Nothing here changes Linux or Windows: the MoltenVK loading, the portability-subset handling and the Arm64 kernels are
only active on macOS or Arm64 hosts. The x64 kernels, their greedy outputs and the x64 test suites are unchanged.

## Status

| Area | macOS arm64 (CI: `macos-15`, Apple M1 VM) | Linux arm64 (CI: `ubuntu-24.04-arm`, Neoverse N2) |
| --- | --- | --- |
| Build (`osx-arm64` / `linux-arm64`) | ✓ | ✓ |
| CPU provider, `Sharplight.Cpu.Tests` | ✓ (1287 tests: 1251 pass, 36 skip) | ✓ (same counts; kernel tests also at the `neon` tier) |
| Vulkan provider via MoltenVK, `Sharplight.Vulkan.Tests` | ✓ (all 1454 tests in four parts: 1425 pass, 29 skip: benchmarks, opt-in large tests, the workgroup-matrix GEMM) | — (no GPU) |
| LLM smoke test, Qwen2.5-0.5B-Instruct Q4_K_M, CPU | ✓ | ✓ |
| LLM smoke test, Vulkan via MoltenVK | ✓ (same text as the CPU) | — |
| `Sharplight Studio.app` (unsigned, ad-hoc signed zip artifact) | ✓ | — |
| Studio Velopack package (`studio.yml`, `osx-arm64`), Metal + CPU | ✓ (`pack-studio.sh` and the CI check refuse MoltenVK, #661) | — |

The workflow is [`.github/workflows/macos.yml`](../.github/workflows/macos.yml). Since the macOS branches are merged
(#31) it runs on the GitHub mirror's `main` for pushes that touch `src/Sharplight.Metal`, `src/Sharplight.Vulkan.MoltenVK`,
`src/Sharplight.Cpu`, `Directory.Build.targets` or the workflow itself, every Sunday (kernel library and lowering changes reach Metal and MoltenVK
through that run), and on manual dispatch. Runs of one ref queue instead of cancelling each other (they take hours). Round 1's last full run: 43736304439 (all three jobs green). The MoltenVK LLM benchmark
runs in its own job (`macos-bench`, in parallel with the suites): the defaults and a set of switches at 128 and 512 prompt
tokens, then the prefill's kernel list.

The CPU micro benchmarks (kernel tiers, int-gemm-sweep, int-tile, silu, int-pack, int-dot, attention notices) run first in
`macos-bench` (#549, "Job layout" below).

Two jobs run the Vulkan suite in four time-boxed parts (`-class` filters in the workflow's `env`): `macos-arm64` the Cpu suite,
the smoke tests and core (in three processes since #594, green since #596's read: row invariance, the GEMM classes, the rest); `macos-vulkan` the other three:

| Part | Classes | Tests (pass / skip) | Time on `macos-15` (earlier rounds; run 46233111362) |
| --- | --- | --- | --- |
| core | elementwise, norms, RoPE, row ops, reductions, gathers, views, data ops, casts, matmuls, fusion, SIMT / skinny / split-half GEMMs, row invariance, stateful | 813 / 1 | 31 min; 60 min (time box hit) |
| MMQ GEMMs | `MmqTests` | 93 / 0 | 6 min; 27 min |
| quantized formats and data kernels | quant formats, Bonsai, IQ4, FP8 GEMM, MoE, top-k, pad, resize | 524 / 1 | 10 min; 17 min |
| remaining classes | everything else (attention, SSM, convolutions, vision and audio kernels, memory limits, precompilation...) | 624 / 40 | 7 min; 29 min |

Counts of main run [46233111362](https://github.com/infernitytech/sharplight/actions/runs/46233111362) (commit 8ac1e3aa, the first with
#323; no failed test in any part, #336). That run took 2.5-4x the earlier times, so the core part, which reported all 814 tests,
still hit its 60-minute box and failed the job; the box was 90 minutes after that and is 120 since #549.

Compiled kernels persist between runs: the workflow points `SHARPLIGHT_COMPILATION_CACHE` (the per-user artifact store,
`FileCompilationCache`) at `.kernel-cache` in the workspace and restores / saves it with `actions/cache`, keyed by the kernel
sources (`macos-kernels-core-` / `macos-kernels-rest-`, one per job). Stale entries never hit, so an older cache is only a
partial speed-up.

### Job layout and the 240-minute timeouts (#549)

Main runs 46355779625, 46391135587 and 46412148426 were cancelled at the job timeout of the single job that then held everything.
A job cancelled this way can lose every `::notice` / `::error` of its steps: 46412148426 kept only GitHub's own two annotations, while
46391135587 and 46445244697 (the last run of the old layout) kept theirs, the M1 micro benchmarks included (#551).

| Run | core | MMQ | quantized | remaining | Kernel cache saved |
| --- | --- | --- | --- | --- | --- |
| 46317118261 (9f5d78a7) | 67 min | 3 min | 9 min | 46 min | yes |
| 46328547718 (77165114) | 90 min (box) | 17 min | 17 min | 60 min (box) | yes |
| 46355779625, 46391135587, 46412148426 | 90 min (box) | 45 min (box) | 60 min (box) | cancelled after 35-38 min | no (skipped) |
| 46445244697 (6fdc16aa) | 90 min (box) | 45 min (box) | 60 min (box) | cancelled after 34 min | no (skipped) |
| 46478640295 (d94df97c, first with #549) | 120 min (box) | 22 min | 26 min | 75 min (box) | rest: yes; core: no (`gtar` failed) |
| 46533017556 (853f431f, first with #552) | 96 min (red) | 11 min | 10 min | 35 min (red) | core: yes; rest: no ("Cache save failed.") |
| 46554620458 (08fb7c97, first with #551's `--timeout`) | 95 min (red) | 19 min | 19 min | 45 min | yes |
| 46562521952 (fd0565ef, with #581) | 48 min (red) | 1.9 min | 2.5 min | 19 min (red) | yes |

- **Cold kernel caches.** 77165114 changed `cuda_mma.slang`, which `matmul`, `mmq`, `attention`, `moe`, `chunked` and other kernels
  include, dddcba32 changed `common.slang`: a kernel's cache key hashes every file it includes, so almost every kernel compiled again.
- **Nothing saved.** The save step had `if: success() || failure()` and GitHub skips that in a cancelled job, so all three timed-out
  runs restored the cache of 46328547718 and compiled everything again (the caches API shows no newer entry). It is `always()` now.
- **Not explained by that alone:** MMQ took 17 min in 46328547718, whose kernels were cold too, and more than 45 min afterwards,
  while the Metal job's quantized part (which includes MMQ) stayed at 11 min through the same runs. That points at MoltenVK's
  pipelines and not at Slang. Candidate: `VulkanDevice.SavePipelineCache` before #552 wrote the whole driver blob (up to 256 MB, stale MSL
  included) after every compile that created a pipeline. With the batched saves MMQ is at 11 min, half of 46478640295 but not at the
  3 min of 46317118261, and caches and commits changed as well: not separated, see "First run with #552" below.
  Reading that blob back was the rest: seeding MoltenVK's cache with it took 553-615 s of MMQ's time, and without it MMQ takes
  1.9 min (#582, "MoltenVK's pipeline cache blob (#581)" below). The `kernel-cache` notices show the cache's size and its largest entries.

The step boxes of `macos-arm64`, `macos-vulkan` and `macos-bench` now add up to less than their job timeouts, so a suite that
hangs ends at its own box and the rest of the job is kept.

#### First run with this layout: [46478640295](https://github.com/infernitytech/sharplight/actions/runs/46478640295) (#551)

d94df97c, started 21:52 UTC on 2026-11-30, 130 minutes, red. It contains #350 and not #552 (batched pipeline cache saves). Raw annotations
and step times: artifact `logs/macos-ci-551-run46478640295.tar.gz`; the last run of the old layout: `logs/macos-ci-551-run46445244697.tar.gz`.

- **M1 micro benchmarks:** `macos-bench` took 17 minutes, all steps green, with every notice: int-dot `neon` / `neondot`, int-tile (2),
  int-pack (2), int-gemm-sweep, silu, attention (4), cpu-vs-llama.cpp and cpu-profile.
- **Counts:** Cpu 2560 tests (2450 pass, 110 skip) on macOS and Linux (`neon` tier 358: 357 / 1), MMQ 93 / 0, quantized 538 / 1. Core and
  remaining wrote no result file. The Metal job had 9 failed tests, the same ones as in 46445244697 (fixed in #569, read back in #570).
- **Boxes hit:** core (120 min) and remaining (75 min), both on caches restored from 46328547718, so mostly cold. One test of MMQ,
  `MmqTests.NormThenGemms`, ran for at least 10 of the part's 22 minutes, and `Fp8GemmTests.ShortTilesBelowMaxTokensOptIn` for at least
  8 of the quantized part's 26.
- **Kernel cache save:** the step is green in both jobs, but only `rest` exists (caches API, 183 MiB). In `core` actions/cache warned
  "Failed to save: gtar ... exit code 1", which does not fail the step. `read_ci_results.py --tests` lists such warnings as `cache-warning`.
- **No `xunit-exit` for a timed-out step:** neither suite left one. The step timeout signals the step's shell; a local reproduction of
  SIGINT + SIGTERM to that shell leaves `xunit-run.py` and the test process running, unannotated. A test process still writing to
  `.kernel-cache` would explain `gtar`'s exit code in core; that part is not established (the same timeout did not break `rest`'s save).
  The time-boxed suites now pass `--timeout` (3-5 minutes below the step's box): `xunit-run.py` stops the suite itself, annotates it
  and exits with 124. No suite has hit its limit on a macOS runner since (#572).
- **Driver pipeline blob:** `kernel-cache rest` is 1135 MB in 21866 files with a largest entry of 223 MB, `core` 945 MB in 23625 files with
  none over 304 KB. Before #552 a blob over 256 MB was removed from the store but still read from the driver after every compile that
  created a pipeline, which fits core's missing entry and its time; it is an inference from the sizes, not a measurement.

#### First run with #552: [46533017556](https://github.com/infernitytech/sharplight/actions/runs/46533017556), MoltenVK jobs (#554)

| Part | 46478640295 (before #552) | 46533017556 (with #552) | Slang cache, before -> after |
| --- | --- | --- | --- |
| MMQ (93 tests, 0 failed) | 21.8 min | 10.9 min | from 46328547718 (mostly cold) -> from 46478640295 (warm) |
| quantized (539, 0 failed) | 25.5 min | 9.7 min | same |
| remaining | 75.3 min (box) | 35.2 min, finished (962, 0 failed; exit 1 is #576) | same; `conv`, `conv_cl`, `conv_epilogue`, `general.slang` changed, so kernels of these are cold |
| core | 120.2 min (box) | 95.8 min, finished (1107, 247 failed) | from 46328547718 (mostly cold) -> no core cache; the `macos-kernels-` fallback's newest match is 46478640295's `rest` cache (inferred) |

- **What it says about #552:** every part is faster, but the Slang cache went from mostly cold to warm and the commits differ, so the share
  of the batched saves is not measured. Core is no clean comparison either: 247 of its tests failed.
- **MMQ is still slow:** 10.9 min against 3 min in 46317118261, with the same test class (`MmqTests` unchanged since 9f5d78a7).
  Saves are not the whole cause. `MmqTests.NormThenGemms` was reported at 5:00 (one `xunit-slow` line, so 5-10 min if it
  repeats every 5; 10:01 before). Cause, read in MoltenVK's source and measured by #582: loading
  the blob compiles every library in it, 553-615 s for the 238 MB blob ("MoltenVK's pipeline cache blob (#581)" below).
- **Driver pipeline blob:** `kernel-cache rest` 1171 MB in 22631 files, largest entry 229 MB (223 MB before; taken to be the blob), close to
  the 256 MB cap. `core` 1127 MB in 28571 files, largest 304 KB, so no blob in the store there, as
  before. If it started from `rest`'s 223 MB blob, growing past the cap would have removed it (inferred).
- **Core failures:** the visible annotations (truncated, 80 of 247) are pipeline creations failing with `ErrorInitializationFailed`
  (47 in `DataOpTests`: `gen.slang` 32, `elementwise.slang` 11, `topk.slang` 4; 1 in `RowInvarianceTests`, `moe.slang`) and `ErrorDeviceLost` (`RowInvarianceTests` 21, `StatefulTests` 9, `DataOpTests` 2).
  The cause is not known, and core wrote no result file in the runs before, so it is not known when it started either (#580, read below).

#### First run with #569: [46533017556](https://github.com/infernitytech/sharplight/actions/runs/46533017556) (#570)

853f431f, started 00:03 UTC on 2026-12-01. **The Metal job is green** (43 min) for the first time since the convolution and TopK work:

| Part | Total | Passed | Failed | Skipped | 46478640295 (before #569) |
| --- | --- | --- | --- | --- | --- |
| metal-unit-tests | 17 | 15 | 0 | 2 | 11 / 9 / 0 / 2 |
| metal-core-tests | 1107 | 1106 | 0 | 1 | same |
| metal-attention-tests | 135 | 135 | 0 | 0 | same |
| metal-quant-tests | 632 | 631 | 0 | 1 | 632 / 626 / 5 / 1 |
| metal-other-tests | 827 | 738 | 0 | 89 | 801 / 708 / 4 / 89 |

- The skip counts are unchanged, so the nine tests #569 fixed now run and pass, not skip: `TopKTests.LongRowTies` / `Rows` at n ≥ 24000
  (`topk_rows_sg` at 256 threads, k = 513 on `topk_rows`), `SegmentIoTests.SharedValuesMatchTheCpu` (no memory bound without shared segment
  I/O) and `InputStatisticsTests.GpuSumsMatchTheCpu(q8_0 / q4_k)`, i.e. `input_stats.slang` and the collecting lowering work on Metal.
- `[mtl] fallback` lines: a green suite leaves no console tail in the annotations (job logs need a token), so whether a topk kernel still
  falls back cannot be read. In 46478640295 the only fallback in the tail was `topk_rows_sg` at 1024 threads ("compiling it again without
  matrix_f16_8x8, int_dot"), which then failed the same way; at 256 threads the pipeline is below the M1's 448-576 limit.
- MoltenVK "other suites" (`macos-vulkan`) wrote a result file this time (962 tests, 900 / 0 / 62 in 34 min, no box hit) but exited 1:
  "[FATAL ERROR] Foreground threads were left running, forcing process exit" after the summary line (see `xunit-exit vulkan-other-tests`),
  next to `[mvk-error] VK_INCOMPLETE: Error writing pipeline cache data` (#576). Raw annotations of both jobs: artifact
  `logs/macos-ci-570-run46533017556-metal-vulkanrest.json`.
- #576 disposes the shared test device after the last test (`DeviceTeardown`) instead of in `ProcessExit`. Its merge touched none of
  macos.yml's paths, so no run had it by 2026-12-01 (46533017556 and 46543620067 predate it); #578 touched the workflow so its own merge
  starts one, and `xunit-run.py` repeats the console's "Device teardown after the last test: N s" as a `device-teardown <name>` notice,
  which `read_ci_results.py --tests` prints, so the real teardown time on MoltenVK is readable without a token.

#### First runs with `--timeout`: [46554620458](https://github.com/infernitytech/sharplight/actions/runs/46554620458), [46562521952](https://github.com/infernitytech/sharplight/actions/runs/46562521952) (#572)

- **No suite hit its limit**, in either run, so no `xunit-exit` "stopped after N minutes" exists yet: `--timeout` is still untested on a
  macOS runner. 46554620458 was mostly cold (`common.slang` changed since 46533017556), 46562521952 warm (no kernel source changed in
  between) and with #581. Core's red steps are failed tests (246 in both, #580 / #588), remaining's in 46562521952 two (#590).
- **No further split.** Core needs 48 of its 120 minutes with warm caches, remaining 19 of 75. Cold caches without MoltenVK's blob have
  not been seen. The core time may move once its failing tests run through.
- **Long tests:** `MmqTests.NormThenGemms` and `Fp8GemmTests.ShortTilesBelowMaxTokensOptIn` are gone from `xunit-slow` with #581 (5:00 and
  6:34 in 46554620458). The first one paid for seeding the driver cache (#582); the second starts a test process of its own, which
  would have seeded it again (inferred; only MMQ's seed time was measured).
- **Cache saves:** both jobs saved in both runs, without a `cache-warning`; the caches API lists `core` (269 MiB) and `rest` (222 MiB).
- **The two failed saves had different causes** (messages looked up in the source of actions/cache v4.3.0). 46478640295's `core`: `gtar`
  itself exited 1. GNU tar does that when a file changes while it is read, which a still running writer would explain; no suite has
  timed out since, so that stays open. 46533017556's `rest`: "Cache save failed." without a "Failed to save" warning is the one silent path, a
  `ReserveCacheError` (the service refused the new entry without a message, or the request failed); no tar problem, so the writer does
  not explain that one. Both jobs now look the saved entry up and save a second time (key suffix `-retry`) when it is missing.
- **`--timeout` left grandchildren running:** it stopped only the test process. A child test process (`ShortTilesBelowMaxTokensOptIn`) kept
  the pipe open, so `xunit-run.py` would have waited for it past the limit and into the step's box (reproduced locally). It now kills the
  whole process group.

Raw annotations of the first run: artifact `logs/macos-ci-572-run46554620458.tar.gz`; the second: `logs/macos-ci-572-run46562521952.tar.gz`.

#### First run with #576 + #578: [46554620458](https://github.com/infernitytech/sharplight/actions/runs/46554620458) (#579)

08fb7c97 (#578's merge), queued 01:36 UTC on 2026-12-01, jobs 01:46-03:28; it predates #581 (driver pipeline cache still `store` on
MoltenVK). **No suite printed "Foreground threads were left running"**, and the MoltenVK "other suites" job is green for the first time
since #549 (mmq 93 / 93, quantized 539 / 538 / 0 / 1, remaining 978 / 916 / 0 / 62). The device teardown that `DeviceTeardown` now runs
inside the test run:

| Suite | Device teardown | Exit | 46562521952 (with #581: no driver cache save) |
| --- | --- | --- | --- |
| vulkan-core-tests | 67.3 s | 1: 246 failed tests (#580) | 74.4 s, exit 1 (246 failed) |
| vulkan-other-tests | 43.2 s | 0 | 4.8 s, exit 1 (2 failed, #590) |
| vulkan-quant-tests | 5.2 s | 0 | under 1 s (no notice), 0 |
| vulkan-mmq-tests | under 1 s (no notice) | 0 | under 1 s (no notice), 0 |

- Teardowns this long explain the old exits: xUnit waits 10 s after the runner returns, so 43-67 s in `ProcessExit` always ended in the
  "Foreground threads" exit. In 46533017556 core printed it too, after its 247 failures ("Waiting 10 seconds for foreground threads to
  exit..." then the fatal line, then MoltenVK's device destruction); #395's "exit 1 with 0 failed tests" in core fits the same cause.
- Core still exits 1, now only for its failed tests: 1107 / 860 / 246 / 1, the same pipeline-creation `ErrorInitializationFailed` and
  `ErrorDeviceLost` set as 46533017556 (#580; one GPU hang in `SharedInputBiasMatMul` and its cascade, #588). Its `kernel-cache core` is 1513 MB in 35646 files with a 155 MB largest
  entry (the driver blob, which core's cache did not hold before #552), `rest` 1338 MB with a 232 MB one.
- The teardown includes the last driver cache save (size, size, data, write) of a blob of that size; since #581 MoltenVK keeps the
  cache in memory and saves nothing. In 46562521952 (#582) that took other from 43.2 to 4.8 s and quant from 5.2 s to under 1 s, so
  those were the save. Core's 74.4 s is not: its cache saved nothing either ("0 save steps"), so it is the destruction of what core
  leaves after its `ErrorDeviceLost` failures (#580/#588), not measured further.
- Metal: 0 failed in every part (unit 17 / 15 / 0 / 2, core 1107 / 1106 / 0 / 1, attention 135 / 135, quantized 632 / 631 / 0 / 1,
  remaining 843 / 754 / 0 / 89). Linux arm64: Cpu 2560 / 2450 / 0 / 110, `neon` tier 358 / 357 / 0 / 1. `read_ci_results.py --tests`
  output: artifact `logs/macos-ci-579-run46554620458-tests.txt`.

#### MoltenVK's pipeline cache blob (#581)

Where the MoltenVK suites' time can go, read in the source of the bundled v1.4.2 and measured in 46562521952 (#582, table below):

- **Seeding compiles everything.** The blob holds MSL source. `vkCreatePipelineCache` with initial data (`MVKPipelineCache::readData`,
  `addShaderLibrary`, the `MVKShaderLibrary` constructor) calls `newLibraryWithSource` for every stored library and waits for each, one
  after the other, whether the process needs the kernel or not. The first test that compiles pays for it, which fits
  `MmqTests.NormThenGemms` (5-10 min). One library that does not compile makes the call fail
  (`ErrorInitializationFailed`); the provider then starts empty and drops the stored blob.
- **What it saves** is SPIRV-Cross' translation: 3.1 ms per kernel on average (median 2.1, process start included; 400 of the 2854 cached
  Vulkan kernels of a development machine with the pinned SPIRV-Cross on a 9950X), 27 KB of MSL each (median 17). At that size the
  229 MB blob would be about 8500 libraries; 46533017556's 5-10 minutes would be 35-70 ms each. The GPU code is not in it: the pipeline state
  (`newComputePipelineState`) is compiled again in each process, as far as Metal's own per-user cache does not have it.
- **The lock.** With a pipeline cache, `getShaderLibrary` holds the cache's lock over the translation and `newLibraryWithSource`, so
  the loader's threads take turns; without one, only the pipeline's shader module is locked. Pipeline states compile outside the lock either way.
- **Size query, size query, data query** (`PipelineCacheSaver.Save`): the first size query walks the whole cache, the result is kept until
  a library is added, so the second one costs nothing unless that happened; the data query serializes once. A library added between the
  size and the data query resets the size to 0: the write into a 0-byte buffer throws in cereal, which is `[mvk-error] VK_INCOMPLETE:
  Error writing pipeline cache data`. The provider retries twice. All three take the lock and so stall pipeline creation.
- **9f5d78a7 to 77165114 changed no kernel MMQ runs on Vulkan.** In that range only `cuda_mma.slang` (included by `mmq`; NVRTC code),
  `chunked`, `wkv`, `wkv7_chunked` and `input_stats` changed; the lowering changes apply to collected input statistics. The kernels'
  keys changed (cold Slang cache), not the code. That the blob grew in between is an inference: no run before #549
  printed its size.

So `VulkanDevice` keeps the driver cache in memory on MoltenVK (`PipelineCacheMode.Memory`): no seed from the package or the artifact store and
no saves. `SHARPLIGHT_VK_PIPELINE_CACHE=store|memory|off` overrides it on every driver (`off` creates pipelines without a cache).
The Vulkan suite ends with "Vulkan pipelines: N created in W s wall, S s summed, ... cache seeds ... save steps ...", which `xunit-run.py` repeats as a
`vulkan-pipelines <name>` notice (`read_ci_results.py --tests`).

**Measured (#582):** the one-off job `macos-vulkan-pipelines` of [46562521952](https://github.com/infernitytech/sharplight/actions/runs/46562521952)
(fd0565ef, the first main run with #581) ran the MMQ suite (93 tests, 1079 pipelines, all green) five times in a row on one runner, Metal's
per-user compiler cache deleted before each variant except `memory-warm`:

| Variant | Step | Cache seed | Pipelines: wall / summed / longest | `NormThenGemms` |
| --- | --- | --- | --- | --- |
| `store-restored` (blob of the `rest` kernel cache) | 11.3 min | 238 MB in 614.5 s | 55.9 s / 163.0 s / 0.4 s | 10:01 (`xunit-slow`) |
| `store-own` (blob the previous step saved) | 10.3 min | 238 MB in 552.9 s | 57.8 s / 168.6 s / 0.4 s | 5:00 |
| `memory` (default) | 2.0 min | none | 110.8 s / 317.1 s / 1.0 s | - |
| `off` | 2.1 min | none | 113.7 s / 318.2 s / 1.4 s | - |
| `memory-warm` (Metal's cache kept) | 1.4 min | none | 74.1 s / 216.9 s / 0.5 s | - |

- **The hypothesis holds.** Seeding is 9-10 minutes of the suite, and MSL translation from the blob saves about 55 s of pipeline
  wall time (1079 pipelines, ~50 ms each), so a stored blob never pays on MoltenVK. `Store` stays off there: the blob is not cheap.
- **`off` does not beat `memory`** (113.7 against 110.8 s wall): the cache's lock is not what limits the loader, so `memory` stays the
  default. Metal's own per-user cache is worth ~35 s here (`memory-warm`); it is not kept between CI runs.
- **The suites with #581** (same run, against 46533017556 with #552): MMQ 10.9 -> 1.9 min (1079 pipelines, 101.9 s wall), quantized
  9.7 -> 2.5 min (1109, 104.0 s), remaining 35.2 -> 18.5 min (4207, 400.9 s), core 95.8 -> 47.7 min (6696, 1203.4 s wall, longest
  82.3 s in `matmul.slang`). MMQ is below 46317118261's 3 min again. Core's failures are unchanged (1107 / 860 / 246 / 1, the #580
  set); remaining had 2 failures, top-k selections of `CompressedKvTests` / `SparseAttentionTests` (#590).
- **After the read:** the A/B job is removed, and the core and rest jobs delete the stale blob (`8d51d8fa...slc`, the
  `vulkan/pipeline_cache` entry of the artifact store) after restoring their kernel cache, so their saved caches stop carrying
  155-232 MB nothing reads. Raw notices: artifact `logs/macos-ci-582-run46562521952-tests.txt`.

#### Two IndexerTopK failures in the first run with #581: a one-off (#590)

[46562521952](https://github.com/infernitytech/sharplight/actions/runs/46562521952) (fd0565ef, the first main run with the in-memory
driver cache) had remaining 978 / 914 / **2** / 62 on MoltenVK. Both failed tests are the second `IndexerTopK` of a chain, which selects
among the first one's candidate groups (`index_select` with `CAND_GROUP`), and both have -1 (an unfilled selection entry) where the CPU
has a low position:

- `CompressedKvTests.CompressedAttentionMatchesCpu("f32", 2, false, true, "multi", true)`: "multi step 4 output selection[36]: vulkan -1 != cpu 2"
  (step 4 is the step where slot 0 starts over);
- `SparseAttentionTests.IndexerTopKPoolAndForcedAcrossSteps("f16", 4, 32, 4, 16, 12, 3, 5, true)`: "step 6 output selection[72]: vulkan -1 != cpu 0"
  (position 0 is a sink, which `CAND_FORCED` always picks).

The next main run, [46571315969](https://github.com/infernitytech/sharplight/actions/runs/46571315969) (d3d6cdf8), has remaining at
985 / 923 / 0 / 62. Its configuration is the same: in-memory cache, "4207 created in 396.7 s wall, 0 cache seeds", against 4207 / 400.9 s
in 46562521952. Metal was green in both runs. So this is not a deterministic result of #581, and no commit between 08fb7c97 and fd0565ef
touches `indexer.slang`, `radix_select.slang` or their lowering. On a read of `index_select` / `radix_select.slang`, every shared-memory
handoff has a barrier. A reproduction would be needed to say more.

Repetition (#591 / #592): not reproduced. [46580809122](https://github.com/infernitytech/sharplight/actions/runs/46580809122) (c4462f13) ran
two temporary steps after the remaining suite in `macos-vulkan`: the 4 candidate cases of `CompressedAttentionMatchesCpu` and the 3 of
`IndexerTopKPoolAndForcedAcrossSteps`, 20 rounds in one process and one round in each of 5 fresh processes.

| xunit file | total / passed / failed / skipped |
|---|---|
| vulkan-topk-repeat (20 rounds, one process) | 140 / 140 / 0 / 0 |
| vulkan-topk-fresh-1 to -5 (one round each) | 7 / 7 / 0 / 0 each |
| vulkan-other-tests, the suite with the original failures (remaining) | 1005 / 936 / 0 / 62 (and 7 not run: the explicit repeat cases) |

That is 0 failures in 175 cases plus a green remaining suite. The repeats ran on their own (49 pipelines per fresh process), not amid the rest
of the remaining suite as the two failures did, so this does not rule out a cause that needs that load; the cause stays unknown. The
steps and `IndexerTopKRepeatTests.cs` are removed. What stays from #591: an int32 mismatch in `Diff.Check` reports how many entries and rows
differ, the whole failing row on both devices and the same row of every other int32 output (here the first `IndexerTopK`'s candidates, with
"(= cpu)" when they match). So if it recurs, a stale candidates row, a row left unwritten (whole row differs) and a wrong L look different;
the next step then is an A/B of `SHARPLIGHT_VK_PIPELINE_CACHE=store` against `memory`.
`read_ci_results.py --tests` output: artifacts `logs/macos-ci-582-run46562521952-tests.txt`,
`logs/macos-ci-590-run46571315969-tests.txt` and `logs/macos-ci-592-run46580809122-tests.txt`.

#### MoltenVK core: about 247 failed tests, every run since #549 (#580)

- **When it started:** 46317118261 (9f5d78a7) had core at 814 / 813 / 0 failed / 1 skipped. The runs between hit core's box and wrote no
  result file. 46533017556 (853f431f): 1107 / 859 / 247 / 1. [46554620458](https://github.com/infernitytech/sharplight/actions/runs/46554620458)
  (08fb7c97, warm caches, a 155 MB driver blob in core's store): 1107 / 860 / 246 / 1, 94 min, the same tests with the same errors
  and a 67 s device teardown. So the failures are reproducible, not a one-off.
- **What fails:** almost only `DataOpTests` (pipeline creation `ErrorInitializationFailed` on `gen.slang`, `elementwise.slang`,
  `topk.slang`; two `ErrorDeviceLost`), all 21 cases of `RowInvarianceTests.SharedInputBiasMatMul` (new since 9f5d78a7, `ErrorDeviceLost`,
  also at k = 1024), `RowInvarianceTests.ExpertMatMul` (`moe.slang`), `StatefulTests.CachedAttentionLongPrefill` /
  `CachedAttentionFewLongRows` (`ErrorDeviceLost`) and `RopeTests.AttentionFactor`. Each of these kernels passes on Metal (metal-core
  1106 / 0) and the `gen.slang` / `topk.slang` kinds pass in `macos-vulkan` (other suites 900 / 0, quantized 538 / 1). In the console,
  MoltenVK prints `[mvk-error] VK_ERROR_INITIALIZATION_FAILED: Compute pipeline compile failed (Error code 2):` for each one. If that is
  Metal's `MTLLibraryErrorInternal` (2), the compiler failed rather than rejecting the MSL.
- **Reading:** one device loss followed by failures for every later test of those classes that creates a pipeline (compile error) or
  submits (device lost) fits these results. An invalid MSL per kernel does not fit them. Which test lost the device first is not known: xUnit lists failures by
  class, and `xunit-exit` keeps the last 25 suspicious lines only. This is an inference from the results, not established.
- **Changes (#580):** `xunit-run.py` prints an `xunit-trace <name>` notice for every suite: the first 12 failed tests in console order with
  m:ss and their first message line, the first line of each driver-error kind with the 8 lines after it (where MoltenVK puts the
  Metal compiler's text) and the minute of it, and the test process's RSS (peak, every 10 minutes with the runner's used swap, at
  the first failure and the first driver error). `Gpu` in Sharplight.Vulkan.Tests opens a new shared device after any
  `VkException` with `ErrorDeviceLost` or, since #649 / #668, `DeviceLostException` (first-chance handler), so one loss no longer fails every test after it. It prints
  `VK_ERROR_DEVICE_LOST: the device under test was lost; later tests open a new one (N so far)`, which the trace counts. The lost
  device stays open until `DeviceTeardown`. #581's in-memory pipeline cache arrives in the same run.
- **Next run (#588):** 46571315969 (d3d6cdf8, the first with #580) was cancelled at 05:38 UTC while core ran (no core notices; what
  it has: artifact `logs/macos-ci-588-run46571315969-tests.txt`). 46562521952 (fd0565ef, #581's in-memory driver cache, no #580) had
  core at 1107 / 860 / 246 / 1 again, so a third run with the same count; its "vulkan-pipelines" notice: 6696 pipelines in 1203 s wall,
  the longest 82.3 s (`matmul.slang`).
- **First loss (#588), [46580809122](https://github.com/infernitytech/sharplight/actions/runs/46580809122)** (c4462f13, with #580):
  - `RowInvarianceTests.SharedInputBiasMatMul` ran past 5 and 10 minutes (`[Long Running Test]` at 5:04 and 10:16), then at 23:48
    MoltenVK printed `VK_TIMEOUT: Lost VkDevice after MTLCommandBuffer "vkQueueSubmit MTLCommandBuffer on Queue 0-0" execution
    failed (code 2): Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`. The first failed test (23:52) was its
    case `(fmt: "bf16", k: 1024, widths: "1024,512,256")`. That is a small case, so a kernel hangs; the command buffer is not merely
    slow. It is not memory either: RSS was 1.73 GB at the first driver error (peak 2.74 GB) with 0 MB of swap.
  - **The reopened device does not recover.** After the first reopen every pipeline compile failed (`Compute pipeline compile failed
    (Error code 2): Compilation failed.`, 6 times). Two more cases of the method hung (`(bf16, 5120, "10240,6144")` at 26:10,
    then `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`, "Ignored (for causing prior/excessive GPU errors)"), and after three
    reopens the process crashed at 26:34 (SIGSEGV, no result file). So the 246 failures were one hang and its cascade: a GPU hang
    leaves Metal's compiler broken for the rest of the process, and the "Error code 2" compiles of `DataOpTests` etc. come from that.
    The earlier runs, without the reopen, kept the lost device: every later test that compiled or submitted failed, and the run still
    finished (246-247 failed).
  - The same kernels pass on Metal (metal-core 1106 / 0), and `SharedInputMatMul` (the same shapes without biases) passes on MoltenVK.
    The bias form adds the fused-bias single-row matvec (`matvec_sk` with `BIAS`), its `MULTI_BIAS` `matvec_sk_multi` and the
    separate bias Adds of the 2-4-row buckets. Which of them hangs is not known yet.
- **Changes (#588):** `SharedInputBiasMatMul` skipped on portability-subset devices, and a temporary core-job step ran its first hanging
  case in fresh processes under switches that drop one launch form each (removed again in #594, see below). `Gpu` no longer opens a new
  device after a loss on a portability-subset device: `Gpu.Require` fails every later test at once with the name of the test that lost
  the device (printed once as `VK_ERROR_DEVICE_LOST: the device under test was lost in <test> (...)`, which `xunit-trace` shows). Other
  drivers still get a new device.
- **Read (#594), [46590760831](https://github.com/infernitytech/sharplight/actions/runs/46590760831)** (6992a727, the first with #588;
  artifact `logs/macos-ci-594-run46590760831-tests.txt`):
  - **No kernel of the bias form hangs.** In fresh processes, the case that hung (`bf16`, k 1024, widths 1024,512,256) passed with the
    defaults (`hang-default`: exit 0, 3 s, 38 pipelines) and with `SHARPLIGHT_MULTI_MATVEC=0`, `SHARPLIGHT_NO_MATMUL_EPILOGUE=1` and
    `SHARPLIGHT_NO_LAUNCH_BATCH=1`. `SHARPLIGHT_VK_SPIRV_PORTABILITY=0` failed to compile, as expected (`*_107.x = entryPointParams.p.x`,
    the `OpCopyLogical` translation the rewrite exists for), not with a hang.
  - **Core hung anyway, in another test.** With the method skipped, core lost the device in `DataOpTests.GatherElements(axis: 1)` at
    14:14 (`kIOGPUCommandBufferCallbackErrorHang`; 1107 / 884 / 198 failed / 25 skipped). The RSS was 1.73 GB at the first driver error,
    the same as at the hang of 46580809122. The process had created 6222 pipelines by its end (46562521952: 6696). The tests failed
    after the loss create no pipelines, so most of those 6222 came before it.
  - **Reading:** the hang comes from what one process has done before the test, not from one kernel. The trigger is not age:
    `vulkan-other-tests` ran 21 min to 2.45 GB in one process and passed with 4234 pipelines. A count of live pipelines fits the
    numbers: `VulkanDevice` keeps every pipeline until the device is disposed, and the shared test device holds all of them. Core passed
    with 814 tests (46317118261) and has failed since it grew to 1107. This is an inference from four runs, not established.
- **Changes (#594):** `SharedInputBiasMatMul` runs on MoltenVK again, and the bisection step and `SHARPLIGHT_TEST_HANG_CASES` are
  removed. Core runs in three processes within the same step and box: `vulkan-core-rowinv-tests` (`RowInvarianceTests`, 396 cases),
  `vulkan-core-gemm-tests` (`MatMulTests`, `FusionTests`, the SIMT / skinny / split-half GEMMs, 384) and `vulkan-core-ops-tests`
  (`VULKAN_CORE` without those, 327). A device loss now prints the pipelines the device held and the process had created then
  (`... lost in <test> (N pipelines on the device, M created by the process)`), so the next hang tests the pipeline-count reading. The
  next main run tells: three green parts confirm the per-process cause. A part that still hangs gives its count at the loss.
- **Last run in one process, [46594782161](https://github.com/infernitytech/sharplight/actions/runs/46594782161)** (901ca96c, before #594;
  artifact `logs/macos-ci-596-run46594782161-tests.txt`): core 1107 / 884 / 198 / 25 again, 6245 pipelines by its end. The first failure was
  the same test, `DataOpTests.GatherElements(axis: 1)` at 16:19, but as a failed pipeline compile ("Error code 2") instead of a GPU hang;
  the device loss came later, in `StatefulTests.CachedAttentionFewLongRows`. So a hang is not always the first symptom. The RSS at the
  first error was 1.43 GB (1.73 GB in the two runs before).
- **Confirmed per process (#596), [46597367975](https://github.com/infernitytech/sharplight/actions/runs/46597367975)** (d56c3bf4, the first
  with #594; artifact `logs/macos-ci-596-run46597367975-tests.txt`; its Metal job was still running when read): the core job is green, for
  the first time since #549. No failed test, no driver error, no device loss:

  | Part | Total / passed / failed / skipped | Time (`--timeout`) | Pipelines (wall) | RSS peak |
  | --- | --- | --- | --- | --- |
  | `vulkan-core-rowinv-tests` | 396 / 396 / 0 / 0 | 7:37 (45 min) | 4800 (342 s) | 1.79 GB |
  | `vulkan-core-gemm-tests` | 384 / 383 / 0 / 1 | 4:07 (40 min) | 1848 (150 s) | 2.40 GB |
  | `vulkan-core-ops-tests` | 327 / 327 / 0 / 0 | 1:11 (30 min) | 563 (26 s) | 1.61 GB |
  | together | 1107 / 1106 / 0 / 1 | 12:58 (step, box 120) | 7211 | |

  - Every test that failed in one process passes here, so the cause is what one process accumulates. The memory of the test process is
    not it: the GEMM part passed at 2.40 GB, above the 1.43-1.73 GB at the earlier first errors.
  - **Not separated:** live pipelines, all pipelines the process created, and other things that grow with them. The counts fit a limit
    between 4800 (passes) and about 6000 (an upper bound: 6222 and 6245 are the counts at process end), but no run lost a device since
    the loss line prints its counts. One green run, against failures in every complete run since #549.
  - `VulkanDevice` keeps its unbounded pipeline map: real models use a few hundred pipelines.
  - The timeouts fit on a warm cache (restored, 1.36 GB): the longest part used a sixth of its box, so they stay for a cold cache and
    for slow runners (2.5-4x, run 46233111362). No cold-cache time of the split parts exists yet.
  - **Headroom:** the row-invariance part is the one near the limit (4800). Before it grows past about 5500 pipelines ("vulkan-pipelines"
    notice), split it by test method.
- **Past the limit (#1385), run [47224133760](https://github.com/infernitytech/sharplight/actions/runs/47224133760)** (e93426c2): every
  complete macos.yml run on 2026-12-03 was red. `vulkan-core-rowinv-tests` (now 7 methods, `DualMatMul` alone 15-18 min) ran into its
  45-minute box, and in one run the GPU hung in `SharedInputMatMul(f32, 5120, "4096,1024,1024")` with 5301 pipelines on the device,
  in the 4800-6000 band read above. `vulkan-other-tests` ran past its 70-minute box (`AndroidProfileTests.KernelsLowerWithinTheClassLimits`
  10-17 min) or lost the device after ~40 min (`CompressedKvTests`, `KQuantDecodeGemmTests`).
- **Changes (#1385):** `RowInvarianceTests` moved out of the core job into a job of their own, `macos-vulkan-rowinv` (three processes by
  method: `DualMatMul`; `MatMul` + `IntDotMatMul`; the rest; own kernel cache `macos-kernels-rowinv-`, seeded from core's). The remaining
  classes of `macos-vulkan` run in three processes, every third class of the sorted `-list classes` output each (`vulkan-other-tests-1..3`,
  40 min each), so a new class lands in one of them. The MMQ / quantized boxes shrank to 25 / 30 min (8 / 10 min used) to keep the job
  under 240. If a part still hangs, its "xunit-trace" loss line gives the pipeline count; split that part further.

## Disk space on the fleet Mac (#1048)

The fleet's Mac mini has a 228 GB data volume shared by every workspace slot, and it filled up twice in one day: once with
117 GB of Metal `com.apple.gpuarchiver` work dirs (fixed for the CLI in #683), once with 28 GB of them left by test processes
(each written archive leaked one; the provider deletes them since #1072),
plus ~10 GB of issue scratch in `/tmp` and 11 GB of `.slm` copies in `~/scratch`. `tools/infra/disk-guard.sh` keeps it in check:

| When | What it deletes (only entries no process holds open, owned by the user) |
|---|---|
| every run (20 min) | `$(getconf DARWIN_USER_CACHE_DIR)[<bundle id>/]com.apple.gpuarchiver/*`, `archive-*.metallib` in the Sharplight cache, test temp entries in `$TMPDIR` and `/tmp` (`sl-*`, `sharplight-*`, `studio-*`, `*-tests`, `*.slm`, `*.gguf`, GUID names, ...), all older than 2 h; issue scratch (`i123`, `rv123-x`, `*-issue-N.tar.gz` in `~/scratch` and `/tmp`) older than 24 h |
| below 40 GB free | bin/obj (beside a project file) older than a day in workspace slots without a running process; issue scratch older than 6 h; then whole model entries of `~/models/<category>/` and `~/.cache/huggingface/hub/models--*`, least recently accessed first, never idle less than 3 days, never in the keep list |
| below 15 GB free | nothing more: a warning on stderr, in `~/Library/Logs/sharplight-disk-guard/warning` and through `DISK_GUARD_NOTIFY_CMD` |

Install or update it with `tools/infra/disk-guard-install.sh` (a LaunchAgent in `~/Library/LaunchAgents`, no sudo; `--uninstall`
removes it). `disk-guard.sh --dry-run` only logs what it would delete. Thresholds and paths are environment variables listed
in the script's header. Every deletion is logged with its size in `~/Library/Logs/sharplight-disk-guard/deleted.log`, and
`status` there holds the last run's free space. The keep list `~/.config/sharplight/disk-guard-keep.txt` holds one path or
glob per line; keeping a file keeps its model folder. On Linux the script runs from cron.

## Vulkan through MoltenVK

macOS has no system Vulkan driver. MoltenVK is a Vulkan implementation layered on Metal (it translates SPIR-V to the Metal
Shading Language with SPIRV-Cross). Sharplight ships it in a separate NuGet package, so `Sharplight.Vulkan` stays small:

- **`Sharplight.Vulkan.MoltenVK`** (`src/Sharplight.Vulkan.MoltenVK`): `runtimes/osx-arm64/native/libMoltenVK.dylib` from the
  pinned KhronosGroup/MoltenVK release **v1.4.2** (`MoltenVK-macos.tar`, SHA-256
  `f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e`), plus its Apache 2.0 license and a notice. The binary is
  not committed: the project downloads the release and checks the checksum the first time it builds on macOS (or with
  `-p:SharplightBundleMoltenVK=true`) or packs. To update it, change `MoltenVKVersion` and `MoltenVKSha256` together.
- **MoltenVK is an explicit opt-in (#661).** Neither the `Sharplight.Vulkan` package nor the project brings it along (before
  #661 every in-repo build on a Mac copied the 11 MB dylib next to every executable, also the AOT CLI, although Metal is the
  provider there). Mac applications that want the Vulkan provider add the `Sharplight.Vulkan.MoltenVK` package. In this
  repository an executable opts in with the MSBuild property `SharplightBundleMoltenVK=true` (`Directory.Build.targets` adds
  the project reference to every `Exe` / `WinExe` project then): as a project property (`Sharplight.Vulkan.Tests` sets it on
  macOS for the MoltenVK suites), or as `-p:SharplightBundleMoltenVK=true` for a whole build (the CLI builds in `macos.yml`, or
  a cross-publish for `osx-arm64`). The CLI, Studio (`build-app.sh`, `pack-studio.sh`) and the samples ship without it and run
  Metal + CPU; `AddSharplightProviders()` still registers Vulkan.
- **Without MoltenVK** the Vulkan provider reports itself unavailable with the reason (`sharplight --devices`: `vulkan:
  unavailable — Vulkan loader/driver not available: no Vulkan library on macOS. ... add the Sharplight.Vulkan.MoltenVK package
  ...`, `VulkanLibrary.MissingOnMacOS`), and calls that need the instance throw `InvalidOperationException` with that text; it
  does not crash. A Vulkan SDK install that Vortice.Vulkan's default probing finds still works.
- Loading (`VulkanLibrary`): on macOS the provider tries, in order, `VulkanProviderOptions.LibraryPath` (else `SHARPLIGHT_VULKAN_LIBRARY`; e.g. the Vulkan SDK's
  `libvulkan.1.dylib` to use the loader and validation layers), `libMoltenVK.dylib` next to the app, in
  `runtimes/osx-arm64/native/`, in `../Frameworks` (app bundles) and in the host's native search directories, and then
  Vortice.Vulkan's default probing (`libvulkan.dylib`, `libMoltenVK.dylib`, the frameworks). Other platforms always use the
  system loader as before.
- The instance enables `VK_KHR_portability_enumeration`. Devices that report **`VK_KHR_portability_subset`** get the extension
  enabled at device creation, as the specification requires. `VkPhysicalDevicePortabilitySubsetFeaturesKHR` is queried and its
  unsupported members are listed in the device capabilities (`portability_restrictions`). The compute kernels use none of the
  restricted features (events, image views, samplers, tessellation, triangle fans, vertex input...); barriers and timeline
  semaphores are all the provider synchronizes with.
- **SPIR-V rewrite for SPIRV-Cross** (`SpirvPortability`). MoltenVK's SPIRV-Cross mistranslates constructs the Slang
  kernels use, so the MSL fails to compile (the first CI run failed about 780 Vulkan tests this way) or computes wrong
  results:
  - `OpCopyLogical` of the push-constant parameter struct to its logical twin is emitted as a dereference of every pointer
    member (`*_41.x = entryPointParams.p.x;`, "assigning to 'float' from 'device float *'"). It is rewritten into an
    `OpCompositeExtract` per member and one `OpCompositeConstruct`.
  - An `OpPtrAccessChain` whose result is used as a pointer value (cast, passed, returned, stored, selected) is emitted as the
    element value (`reinterpret_cast<device float4*>(_70.o[i])`). It is rewritten into address arithmetic,
    `ConvertUToPtr(ConvertPtrToU(base) + index * ArrayStride)`.

  - A subgroup operation whose only use is in a later, divergent block is moved into that block
    (`if (lane == 0) y[row] = simd_sum(acc);`), where only the active lanes take part: every subgroup reduction of the
    matvecs and attention came out wrong (the smoke test produced garbage tokens). Each `OpGroupNonUniform*` result gets a
    second, unused `OpCopyObject` use, which makes SPIRV-Cross evaluate it into a temporary where the kernel computes it.
  - A load of workgroup (`groupshared`) memory is forwarded past a later `OpControlBarrier` into its use: at a barrier
    SPIRV-Cross invalidates forwarded loads of function variables, not of workgroup variables (#967). Attention's `main`
    reduces through `sRed` (write, barrier, read, barrier) and came out as `barrier; barrier; return max(sRed[0], ...)`, so
    fast threads overwrote `sRed` in the next reduction before slow ones read it: on the M6 the windowed / position-bias /
    few-row cross attention tests of `FullAttentionTests` failed at changing rows (the CI's M1 VM happened to pass). In
    modules with a control barrier every workgroup load gets a fresh result id and an `OpCopyObject` of it takes the old
    id, so all its uses read a temporary evaluated where the load is (a second use of the load alone does not help: only the
    copy becomes a temporary). `SpirvPortabilityTests` checks the form on the compiled kernel, without a device.

  The rewrite runs in `PipelineBuilder.CreateModule`, so every path that creates a shader module (pipelines on demand,
  stored pipeline binaries, precompilation captures for `VK_KHR_pipeline_binary` and the pipeline cache) gets the rewritten
  kernels; only on devices that report `VK_KHR_portability_subset`.
  `SHARPLIGHT_VK_SPIRV_PORTABILITY=0` turns it off; `=all` applies it on every device, which is how it is checked on a native
  driver: the full Vulkan suite (1454 tests) passes with it on an x64 GPU, and all 600 cached kernels still pass `spirv-val` and translate
  to MSL without any of the patterns. All four are upstream SPIRV-Cross bugs (the access-chain and subgroup ones are still
  in its current main); once a MoltenVK release fixes them, the rewrite can go.
- **Metal fast math off.** MoltenVK compiles its MSL with Metal fast math by default, which may reassociate sums (the
  row-invariant kernels then differ between batch sizes) and assume finite values (masked softmax scores are `-inf`). On
  macOS the instance sets `MVK_CONFIG_FAST_MATH_ENABLED` to *never* through `VK_EXT_layer_settings`;
  `SHARPLIGHT_VK_PORTABILITY_FAST_MATH=1` keeps MoltenVK's default.
- The Vulkan 1.3 features (`subgroupSizeControl`, `computeFullSubgroups`, `shaderIntegerDotProduct`) only count when the
  device reports Vulkan 1.3, since a 1.2 device (an older MoltenVK) could not enable them.
- **32 KiB of shared memory.** A kernel declaring more makes MoltenVK fail pipeline creation (`ErrorInitializationFailed`)
  or, at times, run without writing. Every tile choice must check `LoweringOptions.MaxSharedMemory`; the SIMT conv's
  128x128 tile (33 024 bytes) did not until #323. A failed pipeline creation names the kernel (file, entry point, cache key).
- **Unified memory.** The paravirtual device has one device-local heap whose host-visible types are not a BAR window: the
  allocator only treats device-local host-visible memory as a window when the device also has host-visible system memory
  (#323), so `DeviceMemoryLimits.HostVisibleDeviceMemory = 0` does not hide all staging memory there. It has no
  `sparseBinding` either, so no buffer exceeds the largest allocation.

On the CI runner (paravirtual GPU of an M1 VM; numbers are indicative only), Qwen2.5-0.5B-Instruct Q4_K_M with
`--bench 128` runs 610 tok/s prefill and 57 tok/s decode through MoltenVK (round 2; round 1: 544 / 53.6) (485 dispatches and 340 barriers per decode
step), against 158 / 13.7 tok/s on the VM's 3 CPU cores. After the merge of `develop` the prefill fell to about 100 tok/s;
round 2 found and fixed the cause ([below](#moltenvk-prefill-regression-round-2)). Creating the 104 pipelines of the decode graph takes about 50 s
the first time (SPIR-V to MSL, then Metal compilation). That is also why CI runs the Vulkan suite in four time-boxed parts (see
[Status](#status)).

### MoltenVK prefill regression (round 2)

**Symptom.** The `--bench 128` prefill of Qwen2.5-0.5B-Instruct Q4_K_M on the CI's Apple GPU fell from 557 tok/s (run
43659665611, `c1b3c706`) to 101 tok/s (run 43680525445, `d3b6fa00`, the first merge of `develop` into round 1) and stayed
there (87.8 in run 43736304439, a noisier runner); decode did not move. The suspects named at the time (the causal `fe`
attention kernel, SM-sized GEMM K splits, the two-row split-K matvec, pipeline binaries) all came later than `d3b6fa00`, and
switching each off changes nothing (run 43762256231, about 99-101 tok/s each).

**Cause.** ONNX performance round 6 (in that merge) gave `DeviceInfo.ConcurrentWorkgroups` a value of 64 for integrated GPUs
and CPU implementations. MoltenVK reports the Apple GPU as `IntegratedGpu`, so the SIMT GEMM (the prefill path of every
device without matrix units; the int8 MMQ GEMM needs `matrix_int8`) started to choose the 128 x 128 `gemm_wide` tile from
128 rows instead of 512, which helped the AMD iGPU it was tuned on. `gemm_wide` stages 2 x 16 x 128 f32 values of
activations and weights, double-buffered: 32 KB of workgroup memory, which is the whole `maxComputeSharedMemorySize` of the
Apple GPU, plus 64 accumulators per thread. Each core then runs one workgroup with nothing to hide its loads behind. Run
43762256231 isolates it:

| `--bench 128`, MoltenVK, CI Apple GPU | prefill tok/s | prefill kernels of the large matmuls |
| --- | --- | --- |
| defaults of `develop` | 99.8 | `gemm_wide` (split-K) |
| `SHARPLIGHT_CONCURRENT_WORKGROUPS=0` (sized as a large GPU) | 552.3 | `gemm`, deep K splits |
| `SHARPLIGHT_CONCURRENT_WORKGROUPS=256` | 101.3 | `gemm_wide` |
| `SHARPLIGHT_GEMM_WIDE=0` (64 x 64 tile, small-device K splits) | 629.0 | `gemm`, small-device K splits |
| `SHARPLIGHT_ATTN_FE_CAUSAL=0` / `SHARPLIGHT_GEMM_WAVE=fixed` / `SHARPLIGHT_MV_ROWS=1` / `SHARPLIGHT_DISABLE_FEATURES=kernel_binaries` | 99.2 / 99.9 / 100.6 / 98.5 | `gemm_wide` |

**Fix.** The SIMT lowering uses `gemm_wide` only on devices whose workgroup memory limit is larger than the tile's 32 KB
(`GraphLowerer.SimtWideFits`), a device property every provider reports (`LoweringOptions.MaxSharedMemory`). NVIDIA (48 KB) and
AMD (64 KB) keep their selection and outputs unchanged; on 32 KB devices (Apple GPUs through MoltenVK) large SIMT
matmuls take the 64 x 64 `gemm` tile, which keeps the small-device K splits. `SHARPLIGHT_GEMM_WIDE=force` restores the old
choice for comparison. `ConcurrentWorkgroups` itself stays 64 for the Apple GPU: with the 64 x 64 tile the small-device K
splits are faster than the large-GPU ones (629 against 552 tok/s).

**Result** (run 43763669799, `macos-bench` job; prefill best of the runs, tok/s):

| MoltenVK, CI Apple GPU | `--bench 128` | `--bench 512` |
| --- | --- | --- |
| round 2 defaults (64 x 64 `gemm`, small-device K splits) | **610.5** (decode 57.1) | **554.7** |
| `SHARPLIGHT_GEMM_WIDE=force` (the selection of `develop`) | 101.0 | 101.1 |
| `SHARPLIGHT_CONCURRENT_WORKGROUPS=0` | 560.7 | 533.0 |
| `SHARPLIGHT_CONCURRENT_WORKGROUPS=0 SHARPLIGHT_GEMM_WIDE=force` (`gemm_wide` from 512 rows, as large GPUs) | 557.1 | 101.2 |

Prefill is back above round 1's 544-557 tok/s, and `gemm_wide` is about 5.5x slower than the 64 x 64 tile on this GPU at 512
rows too, so it is off for every row count there, not only for the small-device threshold. The other perf defaults of
`develop` stay on: switching them off gives 612.7 (`SHARPLIGHT_ATTN_FE_CAUSAL=0`), 618.3 (`SHARPLIGHT_GEMM_WAVE=fixed`),
627.3 (`SHARPLIGHT_MV_ROWS=1`) and 630.5 (`SHARPLIGHT_DISABLE_FEATURES=kernel_binaries`), all within the runner's
noise. Decode is unchanged (about 52-58 tok/s best).

**Diagnostics added.** `SHARPLIGHT_CONCURRENT_WORKGROUPS=n` (or `DeviceOptions.ConcurrentWorkgroups`) overrides the
sizing hint per device, like `SHARPLIGHT_SUBMISSION_BUDGET_MS`; `sharplight --devices` prints `concurrent_workgroups` and
`submission_budget_ms`. `SHARPLIGHT_VK_PROFILE=1` lists the kernels on MoltenVK, but its per-dispatch times read 0 there:
Metal samples GPU timestamps only at encoder boundaries, so per-kernel timing needs Xcode's Metal tools.

### Device features MoltenVK exposes

From the CI runner (`sharplight --devices`, MoltenVK 1.4.2 on the `macos-15` paravirtual Apple GPU, Metal 3):

```
vulkan:0 Apple Paravirtual device (IntegratedGpu, 7168 MiB)
  features: fp16 int_dot subgroup_ops subgroup_size_control
  api_version=1.3.357, subgroup_size=32, subgroup_size_range=4-32, fp16=True, bf16=False, fp8=False,
  cooperative_matrix=False, integer_dot_product=True, max_shared_memory=32768, max_push_constants=4096,
  memory_budget=True, portability_subset=True,
  portability_restrictions=pointPolygons samplerMipLodBias tessellationIsolines tessellationPointMode
```

`int_dot` is reported because MoltenVK advertises `shaderIntegerDotProduct`; Metal has no packed int8 dot instruction, so
these are emulated. No `matrix_*` feature (no `VK_KHR_cooperative_matrix`), no `bf16`, no `fp8`.

Every feature without support takes its existing fallback, the same paths that run on the AMD iGPU and llvmpipe locally:
no cooperative matrices (no `matrix_*` features, so the SIMT / subgroup GEMMs), and the kernels without int8 dot products
when `int_dot` is absent. `SHARPLIGHT_DISABLE_FEATURES` and `DeviceOptions.DisabledFeatures` work as everywhere else.

### Gaps versus native Metal

MoltenVK runs the same SPIR-V kernels as every other Vulkan device, so it is correct but leaves Apple-specific performance
on the table:

- **Matrix units.** Apple GPUs have `simdgroup_matrix` (8x8 f16/f32/bf16 tiles, M1 and later) and the M5 adds Metal 4 tensor
  operations, but MoltenVK does not expose `VK_KHR_cooperative_matrix`, so every matmul runs on the SIMT kernels.
- **Integer dot products.** Metal has no packed int8 dot instruction; MoltenVK emulates `shaderIntegerDotProduct` (when
  reported) with scalar code, which is no faster than the fallback.
- **Memory.** Unified memory is exposed as a device-local, host-visible heap, but weights are still copied into Vulkan
  buffers. Metal can wrap page-aligned mmapped weights without a copy (`newBufferWithBytesNoCopy`).
- **Pipeline creation.** SPIR-V → MSL translation and Metal compilation happen at pipeline creation, which makes the first
  load slower than on other drivers; MoltenVK's pipeline cache keeps MSL, not GPU binaries,
  and is not stored between processes (#581).
- **Submission.** Each Vulkan submit becomes Metal command buffers with MoltenVK's own encoding overhead; argument buffers
  and buffer device addresses are emulated on top of Metal 3 GPU addresses.
- **Diagnostics.** `VK_EXT_memory_budget` is reported, but no pipeline statistics or GPU counters (`VK_KHR_pipeline_executable_properties`), so kernel tuning needs Xcode's Metal tools.

## ARM64 CPU kernels

The CPU provider picks an instruction-set tier at startup (`CpuIsa`); `SHARPLIGHT_CPU_ISA` caps it for testing. Two Arm64
tiers sit between the portable 128-bit tier and the x86 tiers (a host supports only one family):

| Tier | Requires | Used by |
| --- | --- | --- |
| `neon` | `AdvSimd.Arm64` | f32 dot / dot4 / dot4x2, sums, max, exp, scale, axpy; f16 and bf16 → f32 conversion, f16 dot and axpy; 8-bit dequantization (`StoreU8x16` / `StoreI8x16`); the 6 x 16 GEMM micro-kernel with by-lane FMLA (also the gathered form used by the shifted convolution); the activation quantizer of the integer-dot matvec; the fused int-dot matvec of Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K (#302) and Q4_1 / Q5_1 / Q5_K / IQ4_NL / IQ4_XS (#328) with `sdot` emulated by `smull` + `saddlp` + `addp` (#302); tiled flash attention (8 lanes as two 128-bit vectors) and the decode attention's softmax |
| `neondot` | plus `Dp` (FEAT_DotProd, `sdot`) | the integer-dot matvec for every `IntDot` format (Q4_0 ... Q6_K, IQ4, MXFP4): codes enter as `u - 128`, products are summed exactly in int32 lanes and the shift returns through the offsets; reports the `int_dot` device feature; fused decode + `sdot` matvecs (`IntDot.FusedDot`, #302) for Q8_0, Q4_0, Q5_0, Q4_K and Q6_K (Q4_1, Q5_1, Q5_K, IQ4_NL and IQ4_XS since #328: mins from the activation group sums, the IQ4 codebook by `tbl`), which decode weights in registers instead of into scratch (benchmarks.md section 170); the integer GEMM tile of prompt-sized quantized matmuls (`IntGemm/`, #293: 4x8 `sdot` by element on signed codes, from `IntGemmMinRows` rows: 16 at first, 8 since #343, 5 since #351; see below) |

The tiers keep the structure of the x86 ones (same tile shapes, same task splits), and the integer part of the dot is exact
on every tier, so the reference tests (`IntDotTests` runs every supported tier against the scalar one) cover them. On x64
`AdvSimd.Arm64.IsSupported` is a JIT-time constant `false` and the paths disappear.

`i8mm` (`smmla`, 2x8 by 8x2 int8 matrix multiply) is available on the Neoverse N2 runner and on M2 and later, but .NET 11
exposes no intrinsic for it (only `Dp`, `Rdm` and SVE/SVE2 without the matrix instructions), so it is not used yet.

Integer GEMM on `neondot` (#293): `IntGemm` has an `sdot` tile, so `MatMulOp` / `MatMulIdOp` run prompt-sized quantized
matmuls on 8-bit activations there as on x86 (before, they took the f32 GEMM on dequantized weight panels). The tile is
4 activation rows x 8 weight columns (`SHARPLIGHT_CPU_INT_GEMM_VECTORS=1` for 4x4): per step one 16-byte load holds 4
values of all 4 rows, and `sdot vd.4s, vn.16b, vm.4b[row]` multiplies each column's 4 codes with one row's. Codes are
packed as signed bytes, u - 128 for formats whose codes reach 128 (the shift returns through the offsets, as in the matvec)
and u as it is for the others; no sign bytes as on x86 without VNNI. `IntGemmTests` / `MoeIntGemmTests` run it on the
`linux-arm64` and macOS jobs; on x86 the same packing and kernel run with `SHARPLIGHT_CPU_ISA=v128
SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1` (SSSE3 emulation of `sdot`, for checking logic only — it is slow). The CI jobs print
the tile's single-thread throughput (`IntGemmTests.MicroKernel`, `int-tile` notices in `read_ci_results.py`) and a
`neondot` `--bench 128` with `SHARPLIGHT_CPU_INT_GEMM=0` (the f32 GEMM) next to the tier table. An `smmla` 2x8x8x2 tile is
the next step once .NET exposes i8mm.

First CI results (#307, run 46226283204 on main, commit 80a7fd90, 2026-11-29; [benchmarks.md section 182](benchmarks.md)):
`IntGemmTests` / `MoeIntGemmTests` (with `NeonDotHasTheSdotTile`) pass on both hosts, so `Dp.DotProductBySelectedQuadruplet`
works as emulated. The tile runs at 120.6 GOP/s on one Neoverse N2 core and 209.5 on one M1 core (4x8, group 32; signed codes the
same, group 16 82.4 / 150.6). Qwen2.5-0.5B-Instruct Q4_K_M `--cpu --bench 128` prefill (best run) on `neondot`: 427.9 tok/s on the
tile against 214.4 on the f32 GEMM (`SHARPLIGHT_CPU_INT_GEMM=0`) on the N2 (2.0x), 568.9 against 248.8 on the M1 VM (2.3x); decode
is unchanged by the switch (55.5 / 81.1 tok/s, the fused int-dot matvec of #302). Against llama.cpp CPU, prefill went from 1.40x /
1.61x (pp128 / pp512) to 2.87x / 3.31x for the Q4_K_M model on the N2 and from 0.56x / 0.97x to 1.18x / 2.15x for Qwen3-0.6B Q8_0;
on the M1 VM 2.42x / 3.45x (Q4_K_M) and 0.56x / 0.80x (Q8_0, the one prefill still behind; llama.cpp repacks Q8_0 into `sdot`
tiles there). The f32 GEMM is slower at prompt sizes everywhere measured, so the defaults stay (4x8, from `IntGemmMinRows` = 16
rows). The `Integer GEMM sweep` step (`bench/arm64/int_gemm_sweep.sh`, `int-gemm-sweep` notices) times the tile against the 4x4
tile and the f32 GEMM at 128 rows and against the int-dot matvec at 8 / 16 / 32 rows for the next round.

Sweep and tuning (#343, run 46239182931 on main, commit 28f9b18c; [benchmarks.md section 186](benchmarks.md)). On the Neoverse N2,
prefill tok/s of the smoke model: 4x8 426.8, 4x4 366.6 and f32 GEMM 210.4 at 128 rows; tile against int-dot rows 293.1 / 78.4 at
32 rows, 232.9 / 74.7 at 16 and 152.9 / 72.4 at 8. On the M1 VM: 4x8 368.9 against 4x4 440.3 at 128 rows (one noisy median), and
tile against int-dot 339.5 / 55.2 at 32 rows, 224.2 / 54.8 at 16 and 172.8 / 55.2 at 8. The int-dot rows do not scale with the rows
above 4. So `MatMulOp.IntGemmMinRows` is now 8 on the `sdot` tile and stays 16 on x86. 4x8 stays the default; the next run repeats
the 128-row pair and times both widths in the micro kernel. The sweep now also times 5 and 6 rows, in one
multi-line notice. The M1 VM's Qwen3-0.6B Q8_0 prefill was at 0.93x / 1.04x of llama.cpp (pp128 / pp512) in this run, against
0.56x / 0.80x in run 46226283204. Sharplight's numbers stayed within the VM's noise, while llama.cpp's fell from 597 to 305 tok/s
at pp128. `cpu_vs_llama.py` now profiles every model, not only the first. Tile epilogue: `sdot` chunks of symmetric formats store
centered codes (Q4_0 u - 8, Q5_0 / MXFP4 u - 16, Q6_K u - 32, IQ grids u - 64; Q8_0 / IQ4 were already u - 128), so the tile
skips the offset FMA. Q6_K sums its int8 sub-block scales in int32 and converts once per 32 values (`IntGemmChunkLayout`,
`SHARPLIGHT_CPU_INT_GEMM_SUB_SCALES=0` for the per-16 float epilogue). Only the x86 emulation has checked this so far; the next run's
`int-tile` notices measure it.

First numbers of that change (#351, run 46252973191 on main, commit 2b138def; [benchmarks.md section 188](benchmarks.md)). The tile
on one core: centered codes at group 32 are 1.11-1.12x the old Offsets layout (N2 4x8 136.1 GOP/s, M1 258.0). Q6_K's int32
sub-scales reach 1.28x / 1.22x the group-16 Offsets row (106.1 / 204.6 GOP/s), so `SubScales` stays the default. 4x8 against 4x4:
micro kernel 1.05x on the N2, 1.34x on the M1. The repeated 128-row pair split on the M1 VM again (441 vs 461, then 615 vs 412),
while the N2 kept 4x8 ahead (465 / 450 vs 409 / 406). So 4x8 stays on every `sdot` core. At few rows the N2 tile takes 46-48 ms
for 5, 6 and 8 rows (two 4-row tiles each), against 61-93 ms for the int-dot rows (1.31x at 5 rows, 1.52x at 6). So
`MatMulOp.IntGemmMinRows` is now 5 on `neondot` (the minimum above `FusedRowsMax` = 4). Qwen3-0.6B Q8_0 prefill (`--bench 512` profile)
is 79 % MatMul.Q8_0 on the M1 VM (82 % on the N2) and 16 % (14 %) tiled attention; norms, RoPE and the rest are under 5 %. The gate
projection with its fused SiLU takes 1.41x the up projection on both hosts. M1 VM prefill against llama.cpp: 1.00x pp128,
1.37x pp512. Sharplight.Cpu.Tests pass on both Arm64 jobs (2382 passed, 0 failed).

Tier table of that run (Qwen2.5-0.5B-Instruct Q4_K_M, `--cpu --bench 128`, best prefill / best decode tok/s; the M1 VM is noisy, its medians
are up to 36 % lower: `neon` 60.6, `v128` 106.4 prefill):

| Host | `scalar` | `v128` | `neon` | `neondot` | `neondot`, `SHARPLIGHT_CPU_INT_GEMM=0` |
| --- | --- | --- | --- | --- | --- |
| Linux arm64, Neoverse N2, 4 vCPU | 12.7 / 1.44 | 77.2 / 1.43 | 210.2 / 14.2 | 427.9 / 55.5 | 214.4 / 55.8 |
| macOS arm64, Apple M1 (virtual), 3 vCPU | 8.4 / 5.03 | 152.4 / 5.08 | 94.5 / 15.5 | 568.9 / 81.1 | 248.8 / 82.2 |

Measured on CI before the `sdot` tile and the fused int-dot matvec (run of #292; Qwen2.5-0.5B-Instruct Q4_K_M, `--cpu --bench 128`, prefill of 128 tokens and decode, best run):

| Host | `scalar` | `v128` | `neon` | `neondot` |
| --- | --- | --- | --- | --- |
| Linux arm64, Neoverse N2, 4 vCPU | 12.5 tok/s prefill, 1.41 tok/s decode | 12.5 / 1.43 | 171.8 / 14.4 | 171.2 / 18.2 |
| macOS arm64, Apple M1 (virtual), 3 vCPU | 8.4 / 4.98 | 11.8 / 5.04 | 219.4 / 15.4 | 216.2 / 17.5 |

Before this round an Arm64 host ran the `v128` tier, which is effectively scalar for these kernels: on the Neoverse N2 the
NEON tiers are 13.7x faster in prefill and 13x faster in decode, and `sdot` adds another 26 % in decode; on the M1 VM
prefill is 18.6x faster and decode 3.5x (the VM's decode is memory bound and noisy).

Element-wise kernels: `BinaryOp`, the reductions' combine, Clip / Scale and the transcendental unary kernels
(`UnaryVectorLoops`) have NEON forms; the correctly rounded unary kernels (abs, neg, square, sqrt, reciprocal, rsqrt:
`ExactUnaryVectorLoops`, bit-identical to the scalar loop, `ExactUnaryVectorTests`), HardSwish / HardSigmoid and the min
reduction got theirs in #31. #241 added the NCHW depthwise convolution's 128-bit interior rows (`ConvOp.DwRow128`, stride 1
and 2 by `uzp1` / `shufps` even lanes, same tap order as the scalar border, also the stride-2 rows on AVX2) and the remaining
cheap unary kinds on every tier (`LaneUnaryLoops`): Sign, Floor / Ceil / Round, Softsign, LeakyRelu, ThresholdedRelu, IsNaN /
IsInf, Not bit-identical to the scalar loop, Elu / Celu / Selu via `VectorExp`. Measured on one Zen 4 core at `v128` (65536
values): Elu 223 → 68 µs, LeakyRelu 203 → 8 µs, Sign 195 → 8 µs; a 64 x 112 x 112 3x3 depthwise 1.97 → 1.18 ms (stride 1)
and 0.90 → 0.41 ms (stride 2). Not covered yet: the trigonometric / hyperbolic unary kinds and Log still run their scalar
loops on every tier, and `Simd.Prefetch` is a no-op (.NET has no Arm prefetch intrinsic).

### CPU against llama.cpp

`macos.yml` compares the CPU provider with llama.cpp's CPU backend on both Arm64 runners (#242): the `linux-arm64` job
(Neoverse N2, 4 vCPU) and the `macos-bench` job (M1 VM, 3 vCPU) build llama.cpp at the pinned `LLAMA_CPP_TAG` (b11177)
without Metal and BLAS (kernels against kernels; Accelerate would hand llama.cpp's f32 prompt GEMMs to the AMX unit) and run
[`bench/arm64/cpu_vs_llama.py`](../bench/arm64/cpu_vs_llama.py) on Qwen2.5-0.5B-Instruct Q4_K_M and Qwen3-0.6B Q8_0:

- llama.cpp: `llama-bench -m MODEL -p 128,512 -n 128 -r 3 -t <ncpu> -ngl 0`;
- Sharplight: `sharplight MODEL --cpu --bench 128` and `--bench 512` with `SHARPLIGHT_CPU_THREADS=<ncpu>` (the per-run
  means of 5 prefills; decode is 3 runs of 64 steps after the 128-token prompt (`SHARPLIGHT_BENCH_DECODE_RUNS=3`, #311; one run
  before), against llama.cpp's tg128 from an empty cache);
- one `SHARPLIGHT_CPU_PROFILE=1 --bench 512` run of the first model (the top 12 ops of decode `T=1` and prefill `T>1`, then that
  run's decode wall time per step against its ops' time per step: per-step cost outside the ops shows as wall > ops, #311).
- `--ab-env NAME=VALUE` (repeatable, #344): one more "tg128, NAME=VALUE" row per setting. With it the tg128 decode runs are
  interleaved (#385): 3 rounds of one `--bench 128` process per variant with one decode run each (default, then the settings,
  the order rotated per round), aggregated per variant, so the M1 VM's 20-40 % drift between runs hits every variant; the A/B
  processes skip the prefill repeats, pp128 is pooled over the default's 3 processes.

The table and the profile excerpt go to the job summary, to the `cpu-bench/` folder of the job's artifact (`results.md`,
`results.json`, raw logs) and to two `::notice` annotations. Job logs, summaries and artifacts of the public mirror need a
GitHub token even to read, check-run annotations do not, so `python3 bench/arm64/read_ci_results.py` prints the newest
run's tables without one (`--run ID` for a given run).

Results (run 46226283204 on main, commit 80a7fd90, 2026-11-29, the first with the fused NEON int-dot matvecs (#302), the `sdot`
integer GEMM tile (#293) and the NEON attention kernels (#303); tok/s, mean ± sd; ratio = Sharplight / llama.cpp; per-op profiles in
[benchmarks.md section 170.1](benchmarks.md), the previous run (31808611) in section 166):

| Host | Model | pp128 | pp512 | decode (tg128 / 64 steps after 128) |
| --- | --- | --- | --- | --- |
| Linux arm64, Neoverse N2, 4 vCPU | Qwen2.5-0.5B-Instruct Q4_K_M | 145.2 → 416.2 (2.87x) | 131.7 → 435.7 (3.31x) | 74.7 → 51.7 (0.69x) |
| Linux arm64, Neoverse N2, 4 vCPU | Qwen3-0.6B Q8_0 | 307.5 → 363.2 (1.18x) | 167.4 → 359.2 (2.15x) | 88.3 → 51.6 (0.58x) |
| macOS arm64, M1 VM, 3 vCPU | Qwen2.5-0.5B-Instruct Q4_K_M | 174.3 → 421.7 (2.42x) | 164.2 → 566.8 (3.45x) | 86.3 → 67.7 (0.78x) |
| macOS arm64, M1 VM, 3 vCPU | Qwen3-0.6B Q8_0 | 596.7 → 332.4 (0.56x) | 414.0 → 329.5 (0.80x) | 54.9 → 43.4 (0.79x) |

(llama.cpp → Sharplight.) Decode was 0.16-0.35x of llama.cpp in the run before (§166: every NEON int-dot row was decoded into scratch before the dot, Q5_0's
fifth bit in a scalar loop), now 0.58-0.79x. The rest of the decode gap is mostly Q5_0 (Qwen2.5's gate / up / q / o, 52-54 % of its
decode op time at 13-17 GB/s, the slowest fused form: 4.3 GB/s single-thread on `neondot`) and Q8_0's matvecs (Qwen3).
`IntDotSdotTests.MatvecMicroBench` prints the fused kernels' single-thread GB/s on both Arm64 tiers as `int-dot` notices (one per
tier; for Q5_0 also its two fifth-bit spreads, table and `cmtst`, #326 / benchmarks.md §181). Prefill against llama.cpp with the `sdot` GEMM tile is analysed in #307. The M1 VM is noisy (llama.cpp's sd up to 22 % of the
mean in this run, 27 % in the one before).

The next run on main (46233111362, commit 8ac1e3aa, the first with #311's reporting; benchmarks.md §170.2) had decode at 3 runs per
bench: N2 Qwen2.5 75.7 → 49.5 ± 2.6 (0.65x), Qwen3 83.0 → 50.0 ± 0.4 (0.60x); M1 VM Qwen2.5 96.5 → 53.5 ± 4.6 (0.55x), Qwen3
67.7 → 62.2 ± 4.8 (0.92x); prefill N2 2.75x / 3.29x (Qwen2.5 pp128 / pp512) and 1.26x / 2.13x (Qwen3), M1 2.69x / 2.71x and 0.67x / 0.95x.
Sharplight's decode sd is 8-9 % of the mean on the M1 VM (1-5 % on the N2), and the same build's M1 decode moves by 20-40 % between
runs: compare M1 numbers only within a run; decode A/Bs belong on the N2. The profiled run's wall time per decode step equals its
ops' time on both hosts (N2 21.2 ms wall mean vs 21.8 ms ops, M1 21.0 vs 21.2): there is no per-step overhead outside the ops (thread
pool wake-ups), so §166's 106 ms wall vs 72.7 ms ops on the M1 did not repeat. The `linux-arm64` job's `Failed tests` step shows
Sharplight.Cpu.Tests and its `neon`-tier run (with `IntDotSdotTests`) without failures. The M1 `macos` job
is green as well (Sharplight.Cpu.Tests 0 failed; MoltenVK 0 failed in all four groups). Single-thread fused int-dot rates on
`neondot`: N2 Q8_0 12.8, Q4_0 6.0, Q5_0 3.9, Q4_K 4.8, Q6_K 6.3 GB/s; M1 13.9, 10.2, 5.2, 12.4, 13.1 GB/s (Q5_0's `cmtst` spread is
faster than the default offset table on both, #342).

## Sharplight Studio.app

`packaging/macos/build-app.sh <version> [output directory]` (run on macOS) builds `Sharplight Studio.app`:

- a self-contained, ReadyToRun `osx-arm64` publish in `Contents/MacOS`;
- the MIT license in `Contents/Resources`; no MoltenVK (#661: the app runs Metal + CPU, and the CI's "Check the bundle" step
  fails if anything named MoltenVK is in it). The Vulkan provider would still find a `libMoltenVK.dylib` in `Contents/Frameworks`;
- `Info.plist` from `packaging/macos/Info.plist` (bundle id `io.github.infernitytech.sharplight.studio`, macOS 14+, `LSEnvironment`
  `MallocSpaceEfficient=1`: see "Freed memory and MallocSpaceEfficient" below);
- `sharplight-studio.icns`, made with `sips` and `iconutil` from `packaging/linux/sharplight-studio.png` (256 px, so the
  icon set stops at 256 px; a 1024 px source is needed for a full set);
- an **ad-hoc** signature (`codesign --sign -`), since Apple Silicon only runs signed code, and a zip
  (`Sharplight-Studio-<version>-macos-arm64.zip`, made with `ditto` to keep the bundle intact).

The CI job `studio-app` uploads the zip as an artifact and also runs the release track's `pack-studio.sh osx-arm64` (with the
osx-arm64 audio library and FFmpeg built in the job, as native.yml does); a failing pack leaves its output tail as a `velopack`
annotation (`bench/arm64/read_ci_results.py --velopack`).

Releases use Velopack instead (`.github/workflows/studio.yml`, `osx-arm64` on `macos-15`, through
`packaging/pack-studio.sh`): Metal + CPU only. Since #661 the publish carries no `libMoltenVK.dylib` (11 MB less), and the
script fails if it finds one (a publish with `-p:SharplightBundleMoltenVK=true`); the CI's Velopack step checks the portable zip
the same way.

### Freed memory and MallocSpaceEfficient

macOS's allocator keeps the memory a process freed in its footprint until the system runs short of memory, and only the environment at
process start changes that ([c-api.md](c-api.md), "Native heap (macOS, #809)"). A model load that compiles Metal kernels frees 400-500 MiB
of Slang and compiler memory, so without it the footprint stays that much higher while the model is loaded and after it is unloaded.
Sharplight's own long-lived processes therefore start with `MallocSpaceEfficient=1` (#902, benchmarks §342):

- **Sharplight Studio.app**: `LSEnvironment` in `Info.plist` sets it when LaunchServices starts the app (Finder, Dock, `open`); `build-app.sh`
  takes it from packaging/macos/Info.plist, and `pack-studio.sh` copies it from there into the Info.plist `vpk bundle` writes. Run directly
  (`Contents/MacOS/sharplight-studio`, `dotnet run`), the window process sets it and replaces itself with itself (`execv`: same process id
  and arguments) before anything else starts. `--smoke` runs as started.
- **The `sharplight` CLI**: `serve` and `run` (the chat REPL) relaunch themselves the same way. One-shot runs (a prompt,
  `--bench`, `list`, ...) keep the default allocator: the process exits anyway, and its kernel compilation is 10-18 % faster.

Setting `MallocSpaceEfficient` or `MallocLargeCache` to any value yourself, `MallocSpaceEfficient=0` included, keeps the process as it was
started (`MallocSpaceEfficient=0` behaves like no variable). The variable is inherited by child processes. Model loads, prefill and decode
are as fast as without it. Allocation-heavy UI work costs a few percent (Studio's headless UI test suite runs 3.5-7.7 % longer); an
idle Studio window is unchanged. The enterprise server and applications using the libraries or the C API choose for
themselves (`env MallocSpaceEfficient=1 ...`, `environment` of a launchd job, `LSEnvironment` of their own bundle).

### Opening the unsigned app

The app has no Developer ID signature and is not notarized, so Gatekeeper blocks the first launch of a downloaded copy
("cannot be opened because Apple cannot check it for malicious software"). To approve it once:

1. Unzip and move `Sharplight Studio.app` to `/Applications`.
2. Open it; macOS refuses. Open **System Settings → Privacy & Security**, scroll to *Security* and click **Open Anyway** for
   Sharplight Studio, then confirm with **Open**. (On macOS 14, Control-click the app in Finder and choose **Open** instead.)
3. Alternatively, remove the quarantine attribute in Terminal: `xattr -dr com.apple.quarantine "/Applications/Sharplight Studio.app"`.

### Signing and notarization (to do)

Distributing without these steps needs:

- An **Apple Developer Program** membership (99 USD per year) and a **Developer ID Application** certificate, exported as a
  `.p12`, stored as repository secrets (`MACOS_CERTIFICATE_P12` base64, `MACOS_CERTIFICATE_PASSWORD`) and imported into a
  temporary keychain in CI.
- Signing every Mach-O inside out (`libMoltenVK.dylib`, the .NET native libraries, `createdump`, then the app) with
  `codesign --options runtime --timestamp --sign "Developer ID Application: ..."` and an entitlements file for the hardened
  runtime. .NET needs `com.apple.security.cs.allow-jit` (the JIT) and `com.apple.security.cs.allow-unsigned-executable-memory`
  is not required with ReadyToRun; MoltenVK needs none. A NativeAOT build (the `sharplight` CLI, an app published with
  `PublishAot=true`) needs no JIT entitlement: the `aot` job of `macos.yml` signs it ad hoc with `--options runtime` and without
  `allow-jit` and runs a model on Metal and the CPU ([native-aot.md](native-aot.md#macos-hardened-runtime), #657).
- **Notarization** with `xcrun notarytool submit --wait` using an App Store Connect API key (secrets `APPLE_API_KEY_ID`,
  `APPLE_API_ISSUER_ID`, `APPLE_API_KEY_P8`) or an app-specific password with the team id, then
  `xcrun stapler staple "Sharplight Studio.app"` so the ticket works offline.
- Optionally a `.dmg` (`hdiutil create`), signed and notarized the same way.

## Native Metal provider

`Sharplight.Metal` (`src/Sharplight.Metal`) runs the same provider-neutral kernel library and graph lowering as the Vulkan
provider: `GraphLowerer` lowers each segment to a `KernelProgram`, Slang compiles its kernels to the Metal Shading Language
(`ShaderTarget.Metal`), and the provider only allocates buffers, creates pipelines and encodes the launches. Round 1 is on
branch `macos/metal-r1`, round 2 (split-K `gemm_sg`, 8x8 flash attention, `int_dot`, mapped weights) on `macos/metal-r2`; CI is the `metal` job of [`macos.yml`](../.github/workflows/macos.yml).

- **Interop.** Plain `net11.0`, no Xamarin / macOS workload: `LibraryImport` of `objc_msgSend` (one typed import per call
  shape, as arm64 requires), `sel_registerName`, `objc_getClass`, the autorelease pool functions and `MTLCopyAllDevices`
  (`Interop/`). AOT-compatible, no runtime registrar. Every call that returns autoreleased objects runs in an
  `AutoreleasePool` scope (thread-pool threads have none).
- **Kernels.** The Slang kernels compile to MSL unchanged. MSL has no threadgroup-size attribute, so `SlangCompiler` writes the
  entry point's `[numthreads]` (from Slang reflection) into a header line of the Metal code (`// sharplight-threads: x y z`),
  which the dispatch passes. The kernels' `uniform` parameter struct becomes `constant Params* [[buffer(0)]]` with `device T*`
  members: the provider packs it exactly like the Vulkan push constants (pointers first, then 32-bit scalars) and passes it with
  `setBytes`. Pointers are buffer GPU addresses (`MTLBuffer.gpuAddress`, macOS 13), so a device needs argument buffers tier 2.
  Kernels are compiled from source with `newLibraryWithSource` (fast math off, as on MoltenVK) and cached as MSL in the code
  tier (`kernel/<content hash>`, the per-user artifact store and `.slm` packages).
- **Memory.** Unified memory: every buffer is an `MTLBuffer` in shared storage with hazard tracking off. There is no staging:
  `SetInput` writes into the input buffer, outputs are read from the output buffer, runtime scalars go straight into the
  runtime buffer, and weights are copied (and repacked) by the CPU directly into their buffers (`WeightCopier`, shared with the
  Vulkan provider). Shared weights and per-graph states work as on Vulkan. Weights stored as the kernels read them (no repack)
  whose source is memory-mapped (GGUF, safetensors, `.slm`) are not copied: the runs of such weights in each mapped file are wrapped
  with `newBufferWithBytesNoCopy` (the whole file brought in first) and every weight is addressed at its offset in its run, so the GPU
  reads the mapped file. Repacked weights (Q8_0 → `Q8_0Split`, ...) are copied, and their file pages are not wrapped (#940, see "Weights
  held once" below). CI (run 44063648291, warm page cache, 0.49 GB smoke model): 56 ms against 301 ms for the parallel copy; the first
  version, one wrap per weight, took 12.4 s. `SHARPLIGHT_MTL_NO_COPY=0` copies instead.
- **Execution.** Each distinct binding of the symbols is recorded once (variant, pipeline, packed arguments, grid, barrier
  placement from the shared `HazardTracker`); an execution encodes the recording into a concurrent compute encoder with
  `memoryBarrierWithScope:buffers` where the hazard tracker places barriers, makes every buffer resident with one
  `useResources` call, commits and waits. Long steps are split into several command buffers. Copies of state rows
  (`ICompiledSegment.CopyStateRows`: recurrent-state snapshots for prefix caching and copy-on-write forks) are CPU copies in shared
  storage, ordered by the waits (compiles and builds in CI; not yet run on Apple hardware).
- **Device features** (neutral names): `fp16` and `subgroup_ops` on every listed GPU; `matrix_f16_8x8`
  (`DeviceFeatures.MatrixF16Small`) on Apple7 (M1) and later and the Mac2 family: `simdgroup_matrix` has only 8x8 fragments, so
  the kernels written for the 16x16 fragments of `matrix_f16` (Vulkan cooperative matrices) keep their SIMT fallbacks, and a
  dedicated 8x8 GEMM, `gemm_sg` (4 x 4 accumulators per SIMD-group, f16 inputs staged in threadgroup memory, f32
  accumulation; it reads the row-ranged f16 copy of x like the tensor-core GEMMs, #312), takes the prefill matmuls, split over K when its grid would leave the GPU idle (`SHARPLIGHT_GEMM_SG=0` keeps
  the SIMT GEMM). Since #788 (benchmarks §310) its simdgroup form runs 128 x 32 tiles of 4 SIMD-groups (64 x 64 where those pad
  fewer rows), each 8x8 fragment staged contiguously and two staging buffers with one barrier per K step: 4.0 → 4.4 TFLOPS on the
  M6, prefill at 1.00-1.05x of llama.cpp's simdgroup path, outputs bit-identical to the old 64 x 128 form.
  `SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0` gives the old form; the tensor-op form (`GEMM_TM`) keeps 64 x 128.
  First CI run with it (#900; run 46866546158, `ab0196bb`, `macos-15` M1 VM): the Metal suites are green (core 1214 / attention 137 /
  quant 663 / other 910 / async 2924 / window-kv 10 pass, 0 fail) and no `mtl-fallback` names `gemm_sg` except metal-unit-tests' deliberate
  one, so the M1's compiler takes the new tiles. But Qwen2.5-0.5B Q4_K_M `--bench 128` prefill fell 20-25 % against the two runs before
  it (`metal-async` best 1234-1316 tok/s, per-run means 1197-1296, against 1520-1729 / 1497-1678 in runs 46846970448 and 46856451392),
  with decode unchanged (benchmarks §310 "CI M1 VM"). The simdgroup form is what M1-M4 run by default (the M6 takes `GEMM_TM`), so #914
  A/Bs the forms within one CI run to pin a form per device capability.
  #914 A/B'd the forms within one CI run of the metal job (run 46888945328, `33f2f848`; `SHARPLIGHT_GEMM_SG_MACROS`: the default, `old`,
  and the single knobs `tile` = `SG_TBM=64,SG_TBN=128`, `db0` = `SG_DB=0`, `layout0` = `SG_LAYOUT=0`; Qwen2.5-0.5B `--bench 128` / `512` in
  three rotated rounds, `GemmThroughputTests` with `SHARPLIGHT_GEMM_TM=0` in two). The second staging buffer is what loses on the M1:
  `db0` runs pp512 at 1803-1823 tok/s (medians per round) against the default's 1380-1394 and `old`'s 1692-1711 (pp128 1651-1685 / 1235-1297 / 1599-1623), and the
  kernels at 1.42-1.58 TFLOPS against 1.06-1.17 / 1.31-1.51 at 512 rows. `tile` and `layout0` alone don't recover it. The checksums are
  identical across all five forms. So since #915 devices without `matrix_tensor_ops` run 128 x 32 / 64 x 64 tiles with contiguous fragments
  and a single staging buffer (`SG_DB=0`, keyed on that capability in `GraphLowerer.SmallMatrixDoubleBuffer`). Double buffering stays only
  for family-10 GPUs with `SHARPLIGHT_GEMM_TM=0`, where it was measured to win (#788). M2-M4 are unmeasured and assumed to behave like the M1.
  `SG_DB=1` in `SHARPLIGHT_GEMM_SG_MACROS` brings the double buffer back. The A/B steps were removed again (they cost ~16 minutes); the
  metal job's `metal-bench` / `metal-async` prefill lines are the check (benchmarks §310 "CI M1 VM"). The flash attention kernel `fa` has an 8x8 form (`FA_FRAG8`: each 16x16 tile of S and P·V as 2 x 2 fragments;
  `fe` is not used there). `int_dot` is reported too: Metal has no packed int8 dot instruction, so the integer-dot matvecs
  compile to unpacked integer multiply-adds (as MoltenVK emulates it), which still read fewer activation bytes than the f32
  matvecs. No `bf16` yet.
- **Batched decode steps (#800, #816, #825, #907; benchmarks §302, §312, §314, §320).** Single rows run the f32 matvec, 2-row steps the
  integer-dot matvec (Q8_0 up to 4), and 3-8 rows (Q4_0 from 4) the few-row MMA kernel `matvec_mma`: 8x8 f32 simdgroup matrices over
  8-row weight tiles, each weight dequantized once for all rows of x (llama.cpp b12774's `kernel_mul_mv_mma_gen` layout), the SIMD-groups
  of a workgroup splitting K. Llama-3.1-8B Q4_K_M on the M6: 8-row step 78 → 43 ms (1.23x a single row; llama.cpp server ~48 ms), 8
  concurrent chats 80 → 123 completion tok/s against llama-server's 113-118. `SHARPLIGHT_MV_MMA=0` brings back the f32 matvec. Steps of
  9-16 rows run its two-tile form (two 8-row x tiles sharing the dequantized weights, #907, benchmarks §320) instead of the prompt GEMM
  path (f16 copy of x, split-K `gemm_sg`, reduction); `SHARPLIGHT_MV_MMA_MAX_ROWS=8` brings that path back.
- **Causal flash attention on 8x8 fragments (`fm`, #656).** `fa`'s 32-query tiles need 48 KiB of threadgroup memory at head size 256
  (Metal has 32 KiB), so before #656 causal prompt rows with head sizes above 128 (Gemma 4's 256 sliding / 512 global layers, Gemma 3,
  Qwen3.5) ran the per-(head, query) kernel on Metal. `fm` (attention.slang, `GraphLowerer.Frag8Flash`) keeps scores, probabilities and
  output accumulators in `simdgroup_matrix` fragments within 32 KiB for padded head sizes up to 512 (subgroup pairs split the head
  dimensions above 256), over any KV format, with windows, multi-sequence runs, paged caches and per-head sinks. Lookahead passes (image
  rows of Gemma 3 / Gemma 4 `bidirectional_sliding` prompts) run it too since #718 (per-lane row limits `look[t]` / `look_back`, the
  block's key range from its last / first row as in `fa`; before, they took `fa` up to head size 128 and the per-(head, query) kernel
  above). One lookahead pass at Gemma 4 12B's sliding-layer shape (16 / 8 heads, head size 256, window 1024, f16 cache, a 280-row image block)
  on the M6, wall time per pass including upload and readback: 1024 rows 22 → 6.5-11 ms, 2048 rows 58 → 15-31 ms; head size 512 (one KV head)
  at 1024 rows 43 → 16-28 ms (`SHARPLIGHT_ATTN_LOOKAHEAD_FLASH=0` gives the old kernels). End to end (#881, benchmarks §318): Gemma 4
  12B QAT with Google's `gemma4uv` mmproj describing a 912×672 image (285-row prompt) prefills in 608-610 ms instead of 757-758 ms (-20 %), same text. It serves head size 128 too (6 % faster than `fa` there). Its per-lane rescale needs MSL's
  `thread_elements()`, which Slang's `CoopMat` does not expose on Metal, so the kernel carries it in `__intrinsic_asm` helpers; on current
  Metal compilers `thread_elements()` returns the whole `storage_type` (vec<T, 64>), whose first two entries are the lane's elements. Gemma 4
  12B QAT on the M6: a 2048-token prefill's attention 7.1 s → 0.6 s, prefill 114 → 182 tok/s (llama.cpp without the tensor API: 193;
  benchmarks.md §295). `SHARPLIGHT_ATTN_FM=0` off, `SHARPLIGHT_ATTN_FM_CFG=bk,qreg` for tile experiments. The same `__intrinsic_asm`
  route carries Metal 4 tensor operations before Slang emits them (#717, next item).
- **Metal 4 tensor operations (`matrix_tensor_ops`, #717).** GPU family 10 (M5 / M6 / A19) has matrix units in its shader cores that
  MetalPerformancePrimitives' `mpp::tensor_ops::matmul2d` runs on; simdgroup matrices don't use them. `gemm_sg` then multiplies each K
  step's staged 64 x 128 tile with one `matmul2d` executed by all 8 SIMD-groups (`GEMM_TM`; same staging, split-K and row-ranged f16 copy,
  f32 sums). Slang does not model MSL 4 tensors, so the product and the final store are prelude functions (`__requirePrelude` +
  `__intrinsic_asm`, matmul.slang `SGT_PRELUDE`); groupshared arrays are passed as parameters (Slang moves them into a kernel context, so
  the asm cannot name them), and the destination cooperative tensor lives only inside one K step: its elements are carried in a thread
  array between steps. Apple's compiler keeps that array in registers: in a standalone 512 x 4096 x 4096 f16 GEMM this form ran at 12.8 TFLOPS,
  faster than a cooperative tensor held across the loop (7.3) and ~3x `gemm_sg` (~4.4). `MetalTensorOps.Uses` makes the device compile such
  sources at language version 4.0 (`-std=metal4.0` for metallibs). The feature is detected from `MTLGPUFamilyMetal4`, GPU family ≥ 10 (the
  family with the matrix units: a capability, not a chip name) and a probe kernel that must compile into a pipeline at device enumeration;
  known profiles assume it for `apple10` from `--driver 26` on (a code tier of their own). `SHARPLIGHT_MTL_TENSOR_OPS=0` drops the feature,
  `=1` offers it on any Metal 4 GPU (llama.cpp measured no gain on Apple7-9; unmeasured here), `SHARPLIGHT_GEMM_TM=0` keeps the simdgroup
  products. Prefill on the M6 (benchmarks.md §305): Gemma 4 12B QAT q4_0 pp512 188 → 568 tok/s (llama.cpp with its tensor kernels 587),
  Llama-3.1-8B Q4_K_M 287 → 775 (840), Qwen3-0.6B Q8_0 3.9k → 9.1k (9.5k). The grouped MoE GEMM moved in #855 (below), attention in #854
  (next item), the implicit-GEMM convolution in #1139, `fa` (bidirectional / encoder attention) in #1140; the 8x8 forms in matmul.slang
  still run on simdgroup matrices.
- **Grouped MoE GEMM on tensor operations (`moe_gemm_cm` `MOE_TM`, #855).** With `matrix_tensor_ops` the expert GEMM's 8x8 form multiplies
  each K step's staged item x weight-row tiles with one `matmul2d` (same double-buffered f16 staging, expert-sorted row-ranged f16 rows and
  routing as `MOE_FRAG8`; prelude `MTM_PRELUDE` in moe.slang). The store needs no shared staging: each element of the destination cooperative
  tensor is scattered to its item row through `get_multidimensional_index` (scaled by the row's inverse range factor), which frees the 32 KiB
  for 64-item tiles on 8 SIMD-groups (64 x 128, as `gemm_sg`); routings with few items per expert keep 32-item tiles on 4 SIMD-groups.
  OLMoE-1B-7B Q4_K_M on the M6 (benchmarks.md §337): pp512 1.50k → 3.03k tok/s (llama.cpp with its tensor kernels 3.2-3.4k), pp2048
  1.66k → 3.19k (2.8-3.2k); the expert GEMMs themselves ~2.5x. `SHARPLIGHT_MOE_TM=0` keeps the simdgroup matrices.
  Since #1141 (benchmarks/1141.md) gate and up run as one dual launch (B tile: 64 rows of each matrix, two `matmul2d` per K step) that stores
  the generated SiLU·Mul epilogue, and the down projection stores its product times the router weight (`MOE_EPI1`, also in the simdgroup
  form): pp512 3.26k → 3.65k tok/s (llama.cpp 3.50k), pp2048 3.62k → 4.04k (3.32k). `SHARPLIGHT_MOE_DUAL=0` / `SHARPLIGHT_MOE_BIAS_EPILOGUE=0`
  keep the separate launches.
- **Convolutions on tensor operations (`conv_cm` `CONV_TM`, #1139).** With `matrix_tensor_ops` the implicit-GEMM convolution's 8x8 forms
  (f16 products under reduced precision, and the split-f16 form of f32 weights under strict / fast precision) multiply each K step's staged
  weight x im2col tiles with one `matmul2d` (prelude `CTM_PRELUDE` in conv_cm.slang; tiles and staging as `CONV_FRAG8`). The split form runs
  lo·hi, hi·lo, hi·hi as three `matmul2d` on the carried accumulators; its 16-pixel blocks keep their power-of-two scale across K steps while
  the values fit it, and a block whose scale moved multiplies its accumulators by the factor first (as the fast form does), so no per-step
  SIMT accumulation is left. The store applies bias / epilogue per element by its tile coordinates, without shared staging; convolutions that
  also write the scaled channels-last input of a following `conv_cl` keep the simdgroup form. On the M6 (benchmarks/1139.md) large convs run
  2x faster with f16 products (~7 TFLOPS) and 2.8x in the split form (~3.3 TFLOPS); the Flux / Z-Image VAE decode at 512 x 512 takes
  881 → 507 ms, at 1024 x 1024 4.69 → 3.16 s. `SHARPLIGHT_CONV_TM=0` keeps the simdgroup matrices.
- **Encoder flash attention on tensor operations (`fa` `FA_TM`, #1140).** With `matrix_tensor_ops` `fa`'s 8x8 form (bidirectional
  attention of vision towers, speech / embedding encoders and diffusion transformers, cross attention, packed spans, masks, biases, and the
  prompt attention `fm` does not take) runs S = Q·Kᵀ and O += P·V as `matmul2d` of its 4 SIMD-groups over the same 32 x 32 tiles (prelude
  `FAT_PRELUDE` in attention.slang): the scores go to threadgroup memory as f32, the softmax is unchanged, and the output accumulators stay in
  a thread array between key tiles, rescaled per row before each product, so the P·V staging (8 KiB) is gone. The split-f16 form of f32
  attention under strict precision runs its three products per tile the same way (the V tile's scale folded into the rescale); without the
  staging it fits 32 KiB at head size 64, so strict encoders with 64-wide heads move from the f32 SIMT kernel `fes` to it. On the M6
  (benchmarks/1140.md) the attention launches run 1.65-1.86x faster with f16 products (vision towers, Whisper, SD3 / Flux DiT shapes; ~5.8
  TFLOPS) and 3.5-4x under strict precision at head size 64; whisper-small transcribes an 11 s clip in 375 → 290 ms (warm).
  `SHARPLIGHT_ATTN_FA_TM=0` keeps the simdgroup matrices (and `fes` for strict 64-wide heads).
- **Causal flash attention on tensor operations (`fm` `FM_TM`, #854).** With `matrix_tensor_ops` `fm` runs S = Q·Kᵀ and O += P·V as
  `matmul2d` over threadgroup tiles executed by 8 SIMD-groups (the shape of llama.cpp's `fa_tensor`): per tile of 16 keys K is staged as f16
  (any KV format, paged caches, windows, multi-sequence runs, sinks and lookahead as before), the scores go to threadgroup memory as f32, the
  online softmax runs there (each row owned by 16 lanes of one SIMD-group, which keep its maximum and sum), P is written as f16 next to the
  row factors, V is staged into K's buffer, and the output cooperative tensor (carried in a thread array between tiles, as `GEMM_TM`) is
  rescaled per row and accumulated. The next tile's K / V loads go into registers before each tensor operation and are staged after it
  (`SHARPLIGHT_ATTN_FM_TM_PF=0` off). Tiles: 64 queries for padded head sizes up to 128, 32 up to 256 (staged f16 queries), and above 256
  32 queries read as f32 straight from device memory by the score product (`FM_TQD`; 32 staged rows of 512 leave no room for a K / V tile in
  32 KiB). Slang cannot splice macros into `__intrinsic_asm` text, so the prelude templates take every tile size from the array types Slang
  emits (`array<array<half, QS>, BQ>&` and so on). A destination cooperative tensor holds more elements per thread than its share
  for narrow tiles (at least 8, and N rounded up to 64: `bench/results/s315/capacity.swift`), which the thread array must cover.
  That formula was measured on the M6 only, and `get_capacity()` is a runtime intrinsic (no `static_assert`), so the copies guard it
  (#913): elements past the thread array's size are set to NaN before each product and before the store, so on a chip whose capacity
  exceeds it the attention output turns NaN (sampling then fails with `InvalidLogitsException`) instead of silently losing those elements
  between tiles. On the M6 the guard's loop runs no iteration; a halved thread array made every `fm` case of the paged / full / window
  attention tests return NaN. Should a newer chip trip it, run `capacity.swift` there and widen `FMT_CAP`; `SHARPLIGHT_ATTN_FM_TM=0` is the
  workaround meanwhile.
  `matmul2d`'s K must be a multiple of 16, a float × half product needs a cooperative destination (stored to threadgroup memory after
  it), and `const device` operands are rejected. Profiled attention of a pp2048 prefill, q8_0 cache (benchmarks.md §315): Gemma 4 12B
  605 → 393 ms (head size 256 per layer and pass 9.0 → 5.2 ms, 512 30.6 → 23.2), Llama-3.1-8B 288 → 220, Qwen3-0.6B 133 → 102;
  prefill Gemma pp512 +2 %, pp2048 +2.4-4.7 %, Qwen3-0.6B Q8_0 6.07k → 6.67k tok/s (+10 %), Llama-3.1-8B within its noise. `SHARPLIGHT_ATTN_FM_TM=0`
  keeps the simdgroup form, `SHARPLIGHT_ATTN_FM_TM_CFG=queries,keys[,qdev]` fixes a tile (qdev 0 staged, 1 f32 from device memory, 2 the f16 copy).
- **`fm` without K / V staging (#910).** The tensor form's products read K / V tiles straight from device memory (`FMT_KVDEV`, rows HKV·D
  apart, tensor extents clipped to the tile's keys; two barriers per tile instead of four): f16 caches in place (contiguous, or paged in
  blocks that hold whole tiles), quantized caches (q8_0, q4_0, FP8) through an f16 copy that a pass of its own (`fm_kv16`, as llama.cpp's
  `fa_tensor`) writes first: the rows the pass reads ([first window row, n_past + T)) of the step's sequence, by key position, so paged and
  multi-sequence caches work too. The copy holds caches up to 256 MiB of f16 rows per sequence; since #1218 it has a region per run (prompt
  steps of several sequences and the long runs of mixed steps, as many as fit 256 MiB together; steps with more keep the staged kernel), and
  paged f16 caches whose blocks don't hold a whole tile (16-row blocks) take it as well where the attention has no sliding window
  (benchmarks/1218.md). With K / V from memory the tiles take 32 keys (rows owned by 16 lanes: a whole SIMD-group per row,
  as #854 had it, made 32-key tiles slower), at head size 512 16 keys. Above head size 256 the score product reads an f16 copy of Q·SCALE
  that each workgroup writes into the attention scratch first (`FM_TQD=2`) instead of the f32 queries: 23.4 → 15.7 ms per Gemma 4 global
  layer and pp2048. Profiled attention of a pp2048 prefill against the staged kernel (benchmarks.md §348): Gemma 4 12B q8_0 329 → 262 ms
  (12-14 ms of it the conversion), f16 354 → 271, Llama-3.1-8B q8_0 240 → 133, f16 214 → 134, Qwen3-0.6B Q8_0 240 → 69-208 (noisy), f16
  323 → 123-197. `SHARPLIGHT_ATTN_FM_TM_KVDEV=0` stages every cache again, `SHARPLIGHT_ATTN_FM_TM_KVCONV=0` stages quantized ones.
- **`fm`'s split score product (#1217).** Where K comes from device memory, the score product's reduction is split over the SIMD-groups
  (`FMT_QKS`): each slice of 4 (or 2) SIMD-groups multiplies its share of the head dimensions on its own and the softmax sums the partial
  scores; before, every output fragment ran the whole reduction in sequence. 2 slices, 4 for 32-key tiles above head size 256, where the
  partial scores fit the 32 KiB of threadgroup memory; above head size 256 the tile grows to 64 keys, and P·V over 512 columns runs as two
  256-column products. Apple M6, profiled attention of a pp2048 (q8_0 cache, benchmarks/1217.md): Gemma 4 12B 232 → 158 ms (head-size-512
  layers 14.0 → 6.4 ms, 256: 2.70 → 2.50), Gemma 4 E4B 47 → 32 ms, Llama-3.1-8B 134 → 126 ms. `SHARPLIGHT_ATTN_FM_TM_QKS=n` sets the
  slices (1 = one product).
- **`fm`'s softmax without per-tile reductions (#2277).** Over a deep cache the two products already ran near the `matmul2d` rate; the
  online softmax between them cost as much as either (Qwen3-1.7B, 16,384-token prefill in 2,048-row passes: 1,140 of 3,160 ms of
  attention), mostly in the cross-lane reductions of each row's maximum and sum per tile. A row now keeps a reference instead of its
  running maximum: it moves (to the row's maximum, with the accumulators rescaled) only when a score of the tile passes it by more than
  e^4, which one `simd_any` per pass finds. Otherwise a tile needs no reduction and no rescale. P is stored as exp(s - reference) · 2^10
  (at most e^4 · 2^10, below the f16 maximum; normal f16 values reach 2^-24 of the reference, 2^-14 of the maximum before), each lane
  sums its own columns, and the row's lanes add up once after the last tile. Tiles whose keys every row of the block sees (the cached
  keys of a prompt pass) skip the causal mask. With that, 32 staged queries take 64-key tiles up to head size 128. Attention of that
  prefill 3,160 → 2,060 ms, 52 → 31 ms per 1,000 cached tokens per pass (mlx-lm on the same file: 32); benchmarks/2277.md.
- **`fm` in registers (#2425).** Prompt steps of one sequence with at least 64 rows at head sizes up to 128 take a second form of the
  tensor kernel (`FMT_REG`), the shape of MLX's attention kernel: every SIMD-group works alone on 16 query rows and keeps the queries
  (f16), a 64-key tile's scores, the softmax state of #2277 and the output accumulators in registers; both products are `matmul2d` of one
  SIMD-group (`execution_simdgroup`, 16 x 32 x 16, full precision) on cooperative input tensors that the lanes fill from device memory.
  No threadgroup memory and no barrier that waits for it. K / V are an f16 cache (contiguous) or the `fm_kv16` copy; windows, lookahead,
  steps of several sequences, shorter steps and wider heads keep the threadgroup form, and so do batch-invariant compiles. The arithmetic
  is the threadgroup form's (f16 queries and probabilities, f32 accumulators), the sum orders differ. Apple M6 (benchmarks/2425.md):
  a 2,048-row pass costs 28 ps per query-key pair at head size 128 against 33.4 before. `SHARPLIGHT_ATTN_FM_REG=0` turns it off.
- **f16 rows around the prompt attention (#2426).** At the steps of that register form the rows next to the attention are written as
  f16 by the kernels that compute them, instead of f32 rows that a launch of their own converts: the query rope stores f16 words of
  Q · scale (what `fm` rounds its queries to), `fm` stores the f16 rows the o projection's GEMM reads (plain f16: each output value is a
  weighted mean of f16 cache values), and the value projection's GEMM stores the f16 cache rows (from 17 rows on; the cache write's
  launch stays for decode steps). The stored values are the conversions' bits, so results do not change. The M6 moves ~130 GB/s, and
  each of these launches walked 2,048 x 1,024-2,048 values: a 2,048-row pass of Qwen3-1.7B 384.5 → 375.1 GPU ms, prefill +1.2 to +2.5 % on Qwen3-1.7B / 4B (MLX 4-bit, 512-4,096 tokens), decode level (benchmarks/2426.md).
  `SHARPLIGHT_ATTN_FM_O_F16=0` / `SHARPLIGHT_ATTN_FM_Q16=0` / `SHARPLIGHT_SG_CACHE_STORE=0` restore the separate launches.
- **Registration.** `services.AddMetalProvider(o => ...)`; `AddSharplightProviders()` registers Metal, Vulkan, CPU in that order,
  so discovery, the CLI and Studio prefer Metal on Apple silicon; MoltenVK is the fallback only where an app bundles it (#661). Off macOS, or without a
  suitable GPU, the provider reports itself unavailable. Studio lists both devices of the same GPU but splits a model only over
  GPUs of one provider. The CLI's `--provider metal|vulkan` picks one explicitly.
- **Offline compilation.** `MetalProvider.CompilePortableAsync` runs on any OS (a compile-only `MetalProfileDevice`), so MSL
  for a Metal profile can be precompiled on Linux; on a Mac with the Metal toolchain it adds a metallib per kernel. The device stage
  is one `MTLBinaryArchive` per model, GPU architecture and OS build. See [Precompiled kernels](#precompiled-kernels-648).
- **Tests.** `Sharplight.Metal.Tests` checks MSL generation on any OS (every kernel of a transformer block compiles for a
  Metal profile, with and without `matrix_f16_8x8`). The GPU kernel suite `Sharplight.Vulkan.Tests` is provider-neutral (graphs
  against the CPU oracle) and runs on the Metal device with `SHARPLIGHT_TEST_PROVIDER=metal`; the tests of Vulkan internals
  skip there.
- **Diagnostics** (`DiagnosticSwitches`): `SHARPLIGHT_MTL_SERIAL=1` (serial dispatches instead of concurrent ones with
  barriers), `SHARPLIGHT_MTL_FAST_MATH=1`, `SHARPLIGHT_MTL_TRACE=1`, `SHARPLIGHT_MTL_PROFILE=1` (one command buffer per launch,
  per-kernel GPU times in `--bench`), `SHARPLIGHT_MTL_CB_LOG=1` (#2435: one line per command buffer on standard error with its
  commit, kernel and GPU start / end times on the host's uptime clock; `bench/s2435/cb_passes.py` sums them per prompt pass), `SHARPLIGHT_MTL_DUMP_SOURCE=dir`, `SHARPLIGHT_MTL_ARCHIVE_STORE=0` (#655: no binary archive
  in the artifact store), `SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0` (#827: Slang may then fold groupshared loads past barriers).
- **Decode matvec layout per GPU family** (#1051, benchmarks §332, `MetalMatvecTuning`): single decode rows run the split-K `matvec_sk`;
  Apple10 (M5 / M6) takes Q4_0 half-block steps and 8 SIMD-groups per row from K = 2048 (Gemma 4 12B QAT 18.8 → 19.5 tok/s on the M6),
  Apple7 (M1) runs llama.cpp's mul_mv layout (`matvec_nr`, 4 rows per SIMD-group, 2 SIMD-groups) for every format (#1104, benchmarks
  §332.1: Gemma 4 12B QAT on an M1 Pro 12.9 → 19.1 tok/s, 0.63x → 0.93x of llama.cpp), single rows and speculative verification rows alike;
  Apple8-9 the layout of before until measured. Switches for measuring other layouts without a rebuild: `SHARPLIGHT_MTL_MV_NR=q4_0|all|0`
  (`matvec_nr` for those formats, 0: none; `_NR_R0` / `_NR_SG` its rows per SIMD-group / SIMD-groups), `SHARPLIGHT_MTL_MV_SK_SG=1|2|4|8`, `SHARPLIGHT_MTL_MV_Q4_HALF=0|1|2` (2, Apple10's default since #2478, unpacks the codes four at a time, [benchmarks/2478.md](benchmarks/2478.md)), `SHARPLIGHT_MTL_MV_IQ_SUB=1|0` (#1298), `SHARPLIGHT_MTL_MV_G64_SUB=0|1|2|3` (#2465, #2473: `q4_1_g64` steps of one 8-byte run of codes; 2 applies the block's scale and offset to the sums, 3, Apple10's default, also decodes the codes four at a time with `unpack_unorm4x8_to_float` — same decode speed, less GPU power with each, [benchmarks/2465.md](benchmarks/2465.md), [benchmarks/2473.md](benchmarks/2473.md)), `SHARPLIGHT_MTL_MV_KQ_SUB=0|1|2|3|4` (#2474: Q4_K / Q6_K steps of one 8-byte run of codes; 2 applies the scales and mins to the sums — faster decode at about half the GPU power, [benchmarks/2474.md](benchmarks/2474.md); 3, Apple10's default since #2478, also unpacks the codes four at a time, 4 moves Q6_K's −32 to the sums too — 1-1.5 W less again at the same speed, [benchmarks/2478.md](benchmarks/2478.md)), `SHARPLIGHT_MTL_MV_G64B_SUB=0|1|2` (#2486: `q8_1_g64` / `q6_1_g64` (MLX 8-bit / 6-bit) steps with the codes unpacked four at a time and the block's scale and offset applied to the sums; 1 one 8-weight group per step, 2, Apple10's default, 16 weights per step — slightly faster at 1.3-4 W less GPU power, [benchmarks/2486.md](benchmarks/2486.md)), `SHARPLIGHT_MTL_MV_MACROS=NAME=v,...`,
  `SHARPLIGHT_MTL_MV_FAMILY=n` (another family's defaults); `bench/results/s332/matvec-ab.sh` runs them interleaved.
- **Asynchronous submission (#624; the default since #683, `SHARPLIGHT_MTL_ASYNC=0` turns it off).** On the Mac mini (M6) both modes
  decode at the same speed in warm, interleaved runs (Llama-3.1-8B Q4_K_M 28.2-28.5 vs 27.4-28.6 tok/s, Gemma 4 12B and Qwen3-0.6B within
  1 %; benchmarks.md §297): the M6's host gap is 0.2-0.4 ms per step. It is the default because it costs nothing there, hides the host
  work on slower CPUs, and the whole GPU suite passes with it (CI VM, #639; the M6, #683). Beware of single runs: the M6's decode drifted
  by up to 25 % between runs (after cold compiles and heavy runs, in either mode). The switch lets
  `MetalSegment.Execute` return once its command buffers are committed (`ExecutesAsynchronously`, as on CUDA / Vulkan), so the
  engine's host work (sampling, the next step's inputs) overlaps the GPU. A per-graph `MetalPendingWork` (`MetalDevice.PendingWork`,
  keyed by `StateScope`) is waited on by every CPU access of the graph's shared-storage buffers: `SetInput`, `GetOutput`,
  `CopyStateRows`, forwarded inputs (also of another graph's producer), the next `Execute`, the statistics flush and `Dispose`.
  Segments that stream weights, publish data-dependent counts or are profiled stay synchronous. With the switch a step's first 64
  launches also go into a command buffer of their own, committed before the rest is encoded, as llama.cpp's Metal backend does
  (`SHARPLIGHT_MTL_SINGLE_COMMAND_BUFFER=1` turns that part off). The command buffers of one step are ordered by the segment's
  `MTLFence` (buffers are untracked), which also orders steps of more than 8192 launches by default. `--segment-timing` shows
  record / submit / wait / GPU ms (`LastRunTimings`). macos.yml's metal job runs the smoke test, an interleaved sync / async /
  async-single `--bench 128` ("metal-async" notices) and the whole GPU suite with the switch (`metal-async-tests`); `metal-bench`
  adds a synchronous row per model (since #683; before it, an async row while the switch was opt-in). The M1 VM is no reference
  (llama.cpp ran 3-11 tok/s there); the decision came from the Mac mini (#683, above).

  First main run with the switch (#639; run 46758648474, `a5597442`, `macos-15` M1 VM): the async smoke test passes, and so does the
  whole GPU suite with `SHARPLIGHT_MTL_ASYNC=1` except one test: `metal-async-tests` 2986 tests, 2865 pass, 120 skip, 1 fail. The
  four synchronous Metal suites of the same run were green (2986 tests together, 0 fail). The one failure,
  `LoadThreadsTests.ForEach_is_cancelled_by_its_token`, has nothing to do with Metal: it is a race in the test on the 3-core VM (the worker
  that takes item 5 can be preempted before it cancels while the other worker finishes items 6-999, so the loop ends with no item left
  and completes normally). It passed in the synchronous "remaining classes" suite of the same run. So no test fails only with
  asynchronous submission, and no missing `_pending.Wait()` showed up. Interleaved `--bench 128` on Qwen2.5-0.5B Q4_K_M (the
  "metal-async" notices; async-single = `SHARPLIGHT_MTL_SINGLE_COMMAND_BUFFER=1`, i.e. without the first-64-launch command buffer):

  | round | mode | prefill tok/s (median of 5) | decode tok/s (median) | GPU ms/step best / median | wall ms/step best |
  |---|---|---|---|---|---|
  | 1 | sync | 1542.5 | 55.60 | 15.19 / 17.49 | 15.65 |
  | 1 | async | 1510.4 | 56.69 | 15.59 / 17.22 | 16.07 |
  | 1 | async-single | 1488.4 | 59.60 | 15.15 / 16.32 | 15.86 |
  | 2 | sync | 1536.0 | 54.85 | 16.09 / 17.59 | 16.63 |
  | 2 | async | 1625.8 | 59.58 | 15.25 / 16.32 | 15.65 |
  | 2 | async-single | 1659.6 | 65.46 | 13.67 / 14.95 | 13.98 |

  Decode on the VM is GPU-bound: wall best minus GPU best is 0.3-0.7 ms of a 14-17 ms step in every mode, and that host gap is all that
  asynchronous submission can hide. The GPU time itself moves more than that between rounds (best 13.7-16.1 ms). Within each round
  both async modes decode at least as fast as sync (+2 to +9 % async, +7 to +19 % async-single), and async-single is the fastest
  mode in both rounds. Prefill is mixed: async loses 2-4 % in round 1 and gains 6-8 % in round 2 (each round runs sync, async, async-single in that order). Two rounds on a
  noisy paravirtual GPU do not settle whether the first-64-launch command buffer helps. The switch stays opt-in until a real Mac
  measures it next to llama.cpp.

**Round 2** (run 44031312716, branch `macos/metal-r2`): the GPU suite stays green on Metal (1486 pass, 0 fail, 40 skip) with
split-K `gemm_sg`, the 8x8 flash attention and `int_dot`. Prefill of 512 tokens rises 20-64 % over round 1 (Qwen3-0.6B Q4_K_M
811.9 -> 1331.5 tok/s, Qwen2.5-0.5B 1281 -> 1710); `int_dot` speeds up Q4_K_M decode by 5-25 % and leaves Q8_0 about equal
(benchmarks.md section 41.1).

**CI results** (run 44018997843, `macos-15`, paravirtual Apple GPU): the whole GPU kernel suite passes on the Metal device
(1526 tests: 1486 pass, 40 skip: benchmarks, opt-in large tests and the Vulkan-internal tests), as do the Metal unit tests and
the LLM smoke test. Benchmarks against MoltenVK and llama.cpp: [benchmarks.md section 41](benchmarks.md). Two Metal-specific
findings: the paravirtual GPU does not claim the Metal 3 family but has argument buffers tier 2 (the device check uses the tier);
and Metal has no device-scope release / acquire within a dispatch, so the decode attention's fused "last workgroup merges the
key splits" combine gave wrong results there and is off on Metal (`LoweringOptions.CrossWorkgroupFences`). Since #934 the decode
combine is fused again on macOS 15+, with MSL 3.2's coherent device memory and device-scope fences (`DeviceFeatures.CoherentDeviceMemory`,
docs/notes/metal.md "Cross-threadgroup hand-offs").

Round 3 (branch `macos/metal-r2`): the device stage (one `MTLBinaryArchive` per model and device, entry `metal/binary_archive`,
binary tier matched on GPU name, OS build and kernel ABI; loads try it first with `FailOnBinaryArchiveMiss`, so hits are
counted and a miss compiles from MSL; `kernel_binaries` turns it off), zero-copy weights wrapping each mapped file once
(`IWeightSource.TryGetMapping`, pages pre-faulted in parallel; the default since it loads faster than the copy), and an 8x8 form with half-array staging of the convolution
GEMM's single-product form (`CONV_FRAG8`, reduced precision; strict f32 convolutions kept the SIMT kernel on Metal until round 5). An 8x8
form of the MoE GEMM (`moe_gemm_cm` with 2 x 2 fragments per 16x16 tile) crashed Metal's backend compiler on the CI GPU with
its 64-row tile (32 accumulators per SIMD-group; "Compilation failed" at pipeline creation, run 44063648291), after which every
later pipeline of the process failed too. (#892 later added a 64 x 64 tile with 16 accumulators per SIMD-group, as `gemm_sg`'s,
benchmarks §339.)

Round 4 (branch `macos/metal-r4`):
- **Compile guard.** A pipeline Metal fails to create is tried once more after 250 ms (the compiler service may be restarting
  after a crash); when it fails again and the segment uses `matrix_f16_8x8` or `int_dot`, the segment is lowered again without
  those features, so the portable SIMT kernels replace the failing ones instead of failing the model
  (`CompileOptions.WithDisabledFeatures`, `MetalDevice.PipelineFallbacks`). `FailingPipelineFallsBackToThePortableKernels`
  checks it on the CI GPU with deliberately invalid MSL for `gemm_sg`. Every fallback is written to stderr
  (`[mtl] fallback n, segment s: ...`), so CI logs show which kernels did not take their Metal form. Since #893 these lines are
  readable without a token too: `tools/xunit-run.py` repeats a suite's fallback lines as one `mtl-fallback <suite>` warning, and the
  `metal` job's LLM benchmark steps keep them in their `metal-bench <provider> <tokens>` / `metal-async <mode> round <n>` notices (with
  the prefill and decode lines; `bench/arm64/read_ci_results.py --tests` prints all three). `metal-unit-tests` always has one: the
  deliberate `gemm_sg` failure of the test above; a fallback in the kernel suites (`metal-core` / `-attention` / `-quant` / `-other` /
  `-async`) or the benchmarks is a real one.
- **MoE GEMM on 8x8 fragments** again, on 32-row tiles only (16 accumulators per SIMD-group, as `gemm_sg`), behind the guard.
- Not done, and why (see the open items below): a strict-precision (split-f16) convolution form for Metal needs per-block rescaling of the accumulators
  (`acc + t * r`), element-wise fragment arithmetic that the MSL hazard above turns into matrix products, so strict f32
  convolutions keep the SIMT kernel; Metal 4 tensor operations (`MTLTensor`, `mpp::tensor_ops`) need macOS 26, an M5-class GPU
  and MSL 4, which neither Slang nor the CI runners have. A Metal row in the website benchmark data needs the identical
  procedure against llama.cpp Metal on a real Mac (the CI VM's llama.cpp numbers are not representative).

Round 5 (issue #243):
- **Strict-precision convolutions on simdgroup matrices.** `conv_cm`'s split-f16 form (PARTS 4: host-split f16 hi + lo weights,
  im2col blocks of 16 pixels scaled by a power of two, hi·hi + hi·lo + lo·hi) now has an 8x8 form (`CONV_FRAG8` with PARTS 4,
  also its `HI_ONLY` variant for `MatrixPrecision.Fast`). The per-step rescale (`acc + t * r`, `HI_ONLY`: `acc * f + t`) is the
  element-wise fragment arithmetic of the hazard below, so the accumulators are plain f32 registers per lane (the 8 values
  `lane + 32 e` of each 16x16 tile, the epilogue's layout): each step's products sum from zero in 2 x 2 fragments per tile, are
  stored to the SIMD-group's slice of `sC` (`simdgroup_barrier`) and rescaled / accumulated in SIMT code. The tile is 64 x 64
  pixels (128-pixel tiles with both staged pairs exceed 32 KiB of threadgroup memory; this one takes 24.6 KiB). Strict f32
  convolutions with constant weights therefore no longer fall back to the SIMT `conv_gemm` on Metal. MSL generation is checked by
  `StrictConvolutionTakesTheSplitHalfFormOnSimdgroupMatrices`; numerical correctness by `ConvMatrixTests` / `ConvEpilogueTests`
  in the `metal` job (not yet run on Apple hardware at the time of writing).
- **Residency sets.** On macOS 15+ the device keeps one `MTLResidencySet` attached to its command queue
  (`MetalResidencySet`): every allocated or wrapped buffer is added once (committed and `requestResidency` before the next
  execution, removed and committed before it is released), and the encoders skip the per-command-buffer `useResources` over all of
  a segment's buffers, whose cost grows with the buffer count of large models. `SHARPLIGHT_MTL_RESIDENCY_SET=0` restores
  `useResources`; older systems use it anyway.
- **8x8 causal `fe`: not needed as a separate kernel.** An 8x8 `fe` would have to keep its output accumulators out of the fragments
  for the same reason as the convolution, and with SIMT accumulators rescaled per key tile it is the `fa` kernel's `FA_FRAG8` form,
  which already serves causal prefill on Metal. (Superseded by `fm`, #656: `fa`'s tiles did not fit 32 KiB above head size 128, and
  `fm` keeps the accumulators in fragments, rescaled per lane through `thread_elements()`.)

Round 6 (issue #263): **the split-f16 GEMM on 8x8 fragments.** gemm_cm2's split-f16 form (`GEMM_SPLIT`) has an 8x8 form
(`GEMM_FRAG8`, devices with `matrix_f16_8x8` only, MSL): tiles staged as half arrays, each step's products (lo·hi, hi·lo, hi·hi;
`SPLIT_W16` lo·w, hi·w; `SPLIT_PARTS 1` hi·hi) summed from zero in 2 x 2 fragments per 16x16 tile, and every lane adding its two
elements of each fragment (`thread_elements()`, as `fm` does) to f32 registers. No `sC` staging and no `simdgroup_barrier`, unlike
`conv_cm`'s form; the store undoes the row scales on those registers. Tiles end at 64 tokens (64 x 128: 30 KiB for the three-product
form, 128-token tiles would need 40 KiB), with 32-value K blocks except for the single product. Measured on the M6 (GPU times per
kernel, `SplitHalfGemmTests` shapes and [2048 x 2048] → 2048):

| Form | f32 SIMT GEMM | `GEMM_FRAG8` |
|---|---|---|
| Strict, f32 weights (3 products) | 2.6-3.0 TFLOPS | 1.35-1.5 TFLOPS (0.5x) |
| Full, f16 weights (`SPLIT_W16`, 2 products) | 3.0 | 2.3 (0.75x) |
| Fast (`SPLIT_PARTS 1`, 1 product) | 2.3-3.0 (0.6-0.8 at 64-197 rows) | 2.9-4.2 (0.8-1.0), 1.2-1.4x |

Three f16 simdgroup products cannot beat Apple's f32 FMA rate (gemm_sg's single product peaks at ~4.4 TFLOPS), so by default only fast
matrix precision takes the form; strict and full precision keep the f32 SIMT GEMM, which is f32-accurate already.
`SHARPLIGHT_GEMM_SPLIT_FRAG8=1` takes every form (1.1-2.1e-7 relative RMS against the SIMT GEMM's 2-10e-7), `=0` none. On Metal 4
tensor operations (M5 / M6) both leave the SIMT GEMM: `gemm_sg`'s split form (`GEMM_TM 2` with `GEMM_SPLIT`) runs strict f32 weights
as three `matmul2d` per K step (#1318, ~2x the SIMT GEMM) and f16 / bf16 weights under full precision as two on the whole weights
(`SPLIT_W16`, #999: 8.5-9.1 against 3.0 TFLOPS, [benchmarks/999.md](benchmarks/999.md)); `SHARPLIGHT_GEMM_SPLIT_TM=0` keeps the SIMT
GEMM. Large products of two activations (single-batch bmm, #1000) take the same 8x8-fragment form: under fast precision both operands
are scaled to f16 per call (`split_strided`) and gemm_cm2's single product runs 1.04-1.53x the f32 SIMT bmm on the M6 when
M·N / (M + N) ≥ 192 (narrower outputs would spend more on the operand split than the product saves); strict precision keeps the SIMT
bmm (three products: 0.46-0.73x), `SHARPLIGHT_GEMM_SPLIT_FRAG8=1` takes every form and shape ([benchmarks/1000.md](benchmarks/1000.md)).
Checked by `FastMatMulTakesTheSplitHalfFormOnSimdgroupMatrices` / `SplitHalfGemmFormsCompileOnSimdgroupMatrices` (MSL, every form within
32 KiB) and on the M6 by `SplitHalfGemmTests`, `MatMulTests`, `FusionTests`, `NormTests` with and without the switch.

**Round 5 on the runner** (#261). The first `metal` run with round 5 is main run
[46211857518](https://github.com/infernitytech/sharplight/actions/runs/46211857518) (commit 2168169a, 2026-11-29). Only step
results were readable then (job logs need a GitHub token, and the swarm's had expired):

| Step | Before round 5 (run 46196077452, f81ce2d8) | Run 46211857518 |
|---|---|---|
| Metal unit tests | pass | **fail** |
| LLM smoke test (Metal), LLM benchmark (Metal against MoltenVK) | pass | pass |
| Kernel suite, core / attention | pass / pass | pass / pass |
| Kernel suite, quantized formats and data kernels | fail | fail |
| Kernel suite, remaining classes (`ConvMatrixTests`, `ConvEpilogueTests`) | fail | fail |
| Stateful attention, serial dispatches | pass | pass |

So round 5 broke the Metal unit tests (its new test there is `DeviceKeepsItsBuffersInAResidencySetOnMacOS15`), while the
Metal LLM smoke test and the core and attention suites stay green with residency sets on (or with `useResources`, if the runner
refused the set). The two failing kernel-suite parts failed before round 5 too; whether the convolution classes are among their
failures could not be read. A failed unit-test step also skipped the kernel-cache restore (which had no `if:`), so that run compiled
every pipeline from scratch.

Changes after that run: the residency-set test skips on the paravirtual runner GPU when Metal gives it no residency set, with the
reason (`MetalDevice.NoResidencySetReason`: macOS version, missing selector, or Metal's `newResidencySetWithDescriptor` error), and
fails with that reason on real Apple GPUs; the "Failed tests" steps of both macOS suite jobs write each part's counts as a
`xunit-counts` notice and its failed tests as `xunit-failures <part>` errors (`tools/xunit-annotations.py`; a missing result file,
i.e. a crashed test process, is reported too), which `bench/arm64/read_ci_results.py --tests [--run ID]` prints without a token.

First run with the annotations: main run [46220253738](https://github.com/infernitytech/sharplight/actions/runs/46220253738)
(commit 31808611, 2026-11-29; `python3 bench/arm64/read_ci_results.py --tests --run 46220253738`):

| Part | Total | Passed | Failed | Skipped |
|---|---|---|---|---|
| Metal unit tests | 10 | 8 | 0 | 2 |
| Metal kernel suite, core | 814 | 813 | 0 | 1 |
| Metal kernel suite, attention | 114 | 114 | 0 | 0 |
| Metal kernel suite, quantized formats and data kernels | 618 | 613 | 4 | 1 |
| Metal kernel suite, remaining classes | 548 | 447 | 43 | 58 |
| Cpu suite (macOS arm64) | 1912 | 1801 | 1 | 110 |
| Vulkan suite (MoltenVK), core / MMQ / quantized | 814 / 93 / 525 | 813 / 93 / 524 | 0 / 0 / 0 | 1 / 0 / 1 |
| Vulkan suite (MoltenVK), remaining classes | 662 | 599 | 25 | 38 |

- The Metal unit tests pass again (2 skipped, among them the residency-set test): the round-5 failure of run 46211857518 was that
  test on a paravirtual GPU without a residency set, not a crash; the residency-set code itself therefore still awaits a real Mac.
- Metal, f16 range (pre-existing, #312): all four "quantized formats" failures and most of the readable "remaining classes"
  ones are `F16RangeTests` / `MoeTests.RoutedExpertBlockLargeActivations` / `MoeTests.SortedStoreScalesLargeRows` giving NaN or inf:
  `gemm_sg` and the 8x8 MoE GEMM convert activations to f16 without the row-ranged copies (`f16_range_scale`) of the
  tensor-core paths, so rows beyond 65504 overflow. Fixed by #312: `gemm_sg` reads the shared
  row-ranged f16 copy (`to_f16_ranged`, `X_F16`; `f16_range_unscale` / `splitk_reduce` with `X_RS` undo the row scales), and
  `moe_gemm_cm` the ranged expert-sorted rows of `moe_gather_x16` (`X_F16` + `X_SORTED`, row inverses in its store).
  Confirmed on the runner (#335): in main run [46233111362](https://github.com/infernitytech/sharplight/actions/runs/46233111362)
  (commit 8ac1e3aa, the first `metal` run with #312) the whole Metal job passes with no failed test: unit tests 9 / 0 / 2
  (passed / failed / skipped, of 11), core 813 / 0 / 1, attention 114 / 0 / 0, quantized formats 617 / 0 / 1, remaining classes
  485 / 0 / 65 (the five extra skips are the `StreamedExpertsTests` cases below). So the f16 loads compile in MSL and every
  `F16RangeTests` / large-activation `MoeTests` case passes, with no regression in the other MoE, matmul or fallback tests. The
  Metal prefill numbers of that job's "LLM benchmark" step are only in its log, which needs a GitHub token, so the cost of
  `gemm_sg`'s separate x→f16 launch against its halved x reads is not measured yet.
- Metal, streamed experts: `StreamedExpertsTests` (three tests, five cases) failed with "0 streamed segments" because the Metal
  device does not stream weights (`IComputeDevice.StreamsWeights`); they now skip there (streaming on Metal: #313).
  #313: `MetalDevice.StreamsWeights` is true and `MetalSegment` is an `IStreamedSegment`: with `CompileOptions.StreamWeights` its
  weight buffers come from `MetalDevice.SharedArenas` (per graph scope, `stream<StreamBuffer>:<weight ordinal>`, as on Vulkan), and
  before an execution the CPU copies the weights into them (shared storage, no staging; `BeginStreaming` runs the copy on a worker
  thread while the previous segment executes), expert banks stored as is only the experts a pass selects. Inputs / outputs and
  activations are not shared between the streamed twins (the CPU writes them in place, without staging), and there is no sparse
  (`SparseExpertSlots`) compilation, so `SplitExpertsMatchTheCpu` still skips. On unified memory this only helps a model above the
  working-set budget (`recommendedMaxWorkingSetSize`); `StreamedAndCpuExpertsMatchTheCpu`, `StreamedSelectedExpertsMatchTheGpu`
  and `StreamedIqExpertsMatchTheGpu` now run on the Metal job instead of skipping.
  #370 (run 46279319224, the first completed main run with #313, commit 62fe109c): all five cases of those three tests run and pass
  (`StreamedAndCpuExpertsMatchTheCpu` rows 40 / buffers 1 and 2, rows 3 / buffers 1; `StreamedSelectedExpertsMatchTheGpu`;
  `StreamedIqExpertsMatchTheGpu`), remaining classes 495 / 0 / 60 (65 skips before; five more tests in the class set since). Still
  skipping in `StreamedExpertsTests`: `SplitExpertsMatchTheCpu` (no sparse compilation) and
  `DiskExpertsStreamedForPrefillMatchTheResidentStreamedExperts` (Metal has no `IComputeDevice.StreamsFromExpertCache`, CUDA and Vulkan only, #269, #405).
  No change to `MetalSegment` was needed.
- Cpu suite: `MoeTests.GatedPairMatchesSeparateActivation(t: 9, intDot: True)` was off by one ulp: the MoE gated activation runs
  SiLU on column ranges whose widths follow the thread count, and the range's last values took the scalar `MathF.Exp` instead of
  the vector lanes' `VectorExp` (they differ by an ulp for some inputs, on x64 too). SiLU's tail now goes through the vector
  arithmetic on a padded copy (`UnaryVectorLoops.SiluTail`, `SiluRangeInvarianceTests`).
- MoltenVK, remaining classes (pre-existing): `ConvMatrixTests` / `ConvChannelsLastTests` fail with `ErrorInitializationFailed`
  (pipeline creation) or all-zero outputs, `MemoryLimitsTests` with out-of-memory on the paravirtual device's staging limits (#323).
  Fixed by #323: in run 46233111362 the part passes with no failures (624 passed, 40 skipped of 664; the convolution classes have
  no skip conditions, so the all-zero `StrictMatchesF32` cases were the 33 KB SIMT tile too; `MemoryLimitsTests.SparseBufferSpansSeveralAllocations`
  skips there, as the device has no sparse binding; #336).
- Studio.app job: the "Velopack package (pack-studio.sh)" step failed on every main run (#314). pack-studio.sh publishes with
  `SharplightRequireFfmpeg=true` and checks for the native audio library, which studio.yml downloads from native.yml's artifacts but
  the `studio-app` job never had; it now builds both for osx-arm64 itself (cached by `native/**` + `third_party/**`) and turns a
  failure's output tail into a `velopack` annotation (`bench/arm64/read_ci_results.py --velopack`).
- GitHub cuts each annotation at 4096 characters, so only 21 of the 43 Metal and 17 of the 25 MoltenVK "remaining classes"
  failures were readable; whether `ConvMatrixTests` / `ConvEpilogueTests` (the 8x8 split-f16 `conv_cm`) fail on Metal is among the
  unreadable rest. `tools/xunit-annotations.py` now continues a long list in further annotations ("xunit-failures <part> (2)", ...); the next run's
  complete lists go here (#324).
  Answered by main run [46233111362](https://github.com/infernitytech/sharplight/actions/runs/46233111362) (commit 8ac1e3aa, the first
  with the continued lists; `python3 bench/arm64/read_ci_results.py --tests --run 46233111362`):

  | Part | Total | Passed | Failed | Skipped |
  |---|---|---|---|---|
  | Metal unit tests | 11 | 9 | 0 | 2 |
  | Metal kernel suite, core | 814 | 813 | 0 | 1 |
  | Metal kernel suite, attention | 114 | 114 | 0 | 0 |
  | Metal kernel suite, quantized formats and data kernels | 618 | 617 | 0 | 1 |
  | Metal kernel suite, remaining classes | 550 | 485 | 0 | 65 |
  | Linux arm64 Cpu suite / `neon` tier | 2414 / 303 | 2326 / 302 | 0 / 0 | 88 / 1 |

  No Metal part has a failed test, so no `xunit-failures` annotation was written, and `ConvMatrixTests` / `ConvEpilogueTests`
  pass on the runner's Apple GPU at the strict f32 tolerances (atol 2e-5, rtol 1e-4), including the large-magnitude and wide-range
  cases. Neither class has a skip condition. The suite does not print which conv kernel `GraphLowerer.ConvMatrixForm` picked, but the
  runner's Metal device runs the 8x8 simdgroup kernels elsewhere, so these are the 8x8 split-f16 `conv_cm` (`CONV_FRAG8`, PARTS 4) and
  the reduced-precision PARTS 1 form. A device without matrix features would run the SIMT conv for the same graphs. No bisection with `SHARPLIGHT_CONV_SPLIT_F16=0` or
  `SHARPLIGHT_MTL_RESIDENCY_SET=0` was needed. The MoltenVK job's lists for that run (`ConvMatrixTests` / `ConvChannelsLastTests` /
  `MemoryLimitsTests` after #323) are covered by #336.

**Open items of the Metal track** (after round 5):
- Metal 4 tensor operations (`MTLTensor`, `mpp::tensor_ops::matmul2d`) on M5-class GPUs, once Slang emits MSL 4 and a runner (or a
  real Mac) with macOS 26 is available; detected per device, with the simdgroup kernels as the fallback.
- ~~A benchmark on a real Mac against llama.cpp's Metal backend with an identical procedure~~ done on the fleet's Mac mini (M6, #262,
  benchmarks §327, `bench/results/s262/`): prefill 0.85-0.93x of llama.cpp b12774's tensor-API run, decode 0.91-1.07x, Qwen2.5-0.5B
  (mostly Q5_0) 0.75x / 0.82x (#1005); residency sets neutral for decode, prefill +2-10 % in five of six pairs, so they stay the default.
- Smaller: ~~the decode attention's fused combine needs device-scope fences Metal lacks within a dispatch~~ fused on macOS 15+ through
  MSL 3.2's `coherent(device)` and `thread_scope_device` fences (#934); the split-f16 GEMM
  (`gemm_cm2` with `GEMM_SPLIT`) has no 8x8 form yet, so strict f32 matmuls with constant weights keep the SIMT GEMM on Metal.

### Precompiled kernels (#648)

A Metal kernel goes through three steps before it runs: Slang → MSL, MSL → AIR (Metal's front end, `newLibraryWithSource`), and
AIR → GPU machine code (the back end, at pipeline creation). A `.slm` stores all three outputs through the provider-neutral
two-stage contract ([model-format.md](model-format.md#two-stage-precompilation)), the same contract the Vulkan provider uses:

| Stage | Tier, kind | Keys | Matched on | Produced by |
|---|---|---|---|---|
| MSL | code, `msl` | `kernel/<hash>` | code target (content addressed) | `CompilePortableAsync`, any OS |
| metallib (AIR) | code, `msl` (same set) | `metallib/<hash>` (hash of the kernel) | as the MSL | `CompilePortableAsync` on a Mac with the Metal toolchain |
| GPU machine code | binary, `binary-archive` | `metal/binary_archive` | GPU architecture, OS version + build, kernel ABI | `CompileDeviceSpecificAsync` on the device |

- **No front-end compile at load.** A load that finds a kernel's metallib in the model's code tier creates its library with
  `newLibraryWithData` instead of `newLibraryWithSource`, then looks the pipeline up in the archive. Before #648 every load compiled
  the MSL first, and the archive only saved the back end: a customer measured 15.3 s for a Gemma 4 12B `.slm` in a new program
  even though all 148 pipelines came from the archive. A refused metallib (counted in `RejectedMetallibs`; e.g. an OS that cannot
  read the AIR) falls back to the MSL. `SHARPLIGHT_LOAD_TIMING=1` (`TaskLoadOptions.LoadTiming`) prints `libraries from metallibs`. The metallib path itself is still unmeasured: the Mac
  mini has no Metal toolchain (see "Measured on the Mac mini" below); `PrecompiledMetallibsReplaceTheSourceCompileAtLoad` checks it
  where one is installed and skips with "No metallibs: ..." elsewhere.
- **Where metallibs come from.** Only Apple's offline compiler (`xcrun metal` + `metallib`) writes AIR. It comes with Xcode, or
  with `xcodebuild -downloadComponent MetalToolchain` (Xcode 26 ships the toolchain separately), and is not installed on
  end users' Macs. `MetalToolchain` finds it with `xcrun -sdk macosx -f`; when `xcode-select` points at the Command Line
  Tools (no Metal compiler) and `DEVELOPER_DIR` is unset, it retries with `DEVELOPER_DIR` set to an installed Xcode's developer directory
  (`/Applications/Xcode.app`, `Xcode-beta.app`, then Spotlight's `com.apple.dt.Xcode` bundles) for its own child processes (#1235). Metal itself cannot serialize an executable library (only `MTLDynamicLibrary`, which cannot hold kernels), so a
  load without the toolchain cannot produce metallibs. So: precompile on a development Mac (`sharplight-convert precompile
  model.slm --all-devices` or `--profile`) and ship the `.slm`. `MetalToolchain` compiles with `-fno-fast-math` (as the loads do;
  `SHARPLIGHT_MTL_FAST_MATH=1` skips metallibs) and `-mmacosx-version-min=13.0`, so the AIR loads on every macOS the provider
  supports, on any Apple GPU. A kernel the toolchain rejects keeps only its MSL (`[mtl] no metallib for ...` on stderr).
  `SHARPLIGHT_MTL_METALLIB=0` neither builds nor uses them. The metallibs share the MSL set: a set from Linux (MSL only) and one
  from a Mac (MSL + metallibs) have the same descriptor, and the Mac's is appended as the newer set.
- **Archive key.** `DeviceInfo.Driver` is the OS version with its build (`15.3.1 (24D70)`, from `kern.osversion`), not only
  `Environment.OSVersion`. Metal's compiler ships with the OS and can change with any build, including a Rapid Security Response
  that keeps the version number. The device identity is the GPU architecture (`MTLDevice.architecture.name`, macOS 14+, e.g.
  `applegpu_g13s` for the M1 Pro; descriptor key `device`), not the GPU family: Apple7 covers the A14 and every M1 variant, but
  their binaries differ (M1 Pro `g13s`, M1 Max `g13c`), so a family-keyed archive would be consulted and miss. Before macOS 14 the
  GPU name stands in (one name per chip). Archives from before #648 (matched on the GPU name) no longer match and are rebuilt.
- **Parallel device stage.** `CompileDeviceCode` used to compile each kernel's library and add its pipeline to the archive in one
  serial loop (125 kernels of Qwen3 took 32.3 s cold). It now creates every library and pipeline on all cores (`LoadThreads`,
  cancellable between kernels), which fills Metal's compiler cache, then adds the functions to the archive serially, since the
  archive is not documented as thread-safe. Those adds find the pipelines in the cache, as after a normal load (0.3-0.5 s for the
  same model in the customer's measurement). Measured on the Mac mini (#669, below): about 3x faster than serial.
- **Measured on the Mac mini (#669).** Apple M6 (12 cores, `applegpu_g18g`), macOS 27.2.1 (26B131), Command Line Tools 27.2 only:
  no Xcode, so no `xcrun metal` and no metallibs (installing Xcode 26 + `xcodebuild -downloadComponent MetalToolchain` needs an
  admin; deferred). `Sharplight.Metal.Tests`: 55 tests, 0 failed, 2 skipped (`ProviderIsUnavailableOffMacOS`;
  `PrecompiledMetallibsReplaceTheSourceCompileAtLoad` with "No metallibs: no Metal toolchain (xcrun: ... unable to find utility
  "metal" ...)"). `DeviceStageArchiveServesThePipelinesOfLaterLoads` and both `ProfileDeviceCompilesEveryKernelOfATransformerBlock`
  cases pass. The run found one bug: the device stage passed an *empty* metallib for every kernel without one. In
  `found ? stored : null`, the `null` becomes an empty `ReadOnlyMemory<byte>` (implicit conversion from `byte[]`). Metal refused
  each of those (`[mtl] stored metallib of kernel/... refused` on every Mac without the toolchain), and `RejectedMetallibs` counted
  them in `CodeStatistics.RejectedDeviceCode`. Fixed with `MetalLibraries.Find`.
  Timings (`sharplight-convert precompile --device metal:0 --tier binary`, device stage only, 3-4 runs each). Metal's on-disk
  compiler cache (`$(getconf DARWIN_USER_CACHE_DIR)/com.apple.metal`) is shared with the other agents on the Mac, so it was not
  wiped. Instead, cold runs prefixed every MSL with a unique unused declaration (a local, uncommitted change), which misses Metal's
  library cache. Whether that also misses its back-end cache is not certain. "Serial" is `DOTNET_PROCESSOR_COUNT=1` (one thread in
  `LoadThreads.ForEachAsync`), close to the loop before #648:

  | Model (kernels) | Parallel, cold | Serial, cold | Parallel / serial, warm Metal cache |
  |---|---|---|---|
  | Qwen3-0.6B Q8_0 (159) | 0.68-0.85 s | 2.30-2.41 s | 0.20 / 0.24 s |
  | Gemma 4 12B QAT q4_0 (196) | 0.79-0.97 s | 2.48-3.49 s | 0.23-0.32 / 0.24-0.28 s |

  Cold loads (`sharplight <model.slm> --provider metal`, empty `SHARPLIGHT_COMPILATION_CACHE`, `SHARPLIGHT_LOAD_TIMING=1`;
  MSL from the package, so no Slang compile; time to compile `decode`):

  | Model (pipelines) | Archive hit, Metal cache warm | Archive hit, front end cold | Archive missed, cold |
  |---|---|---|---|
  | Qwen3-0.6B (100) | 0.33 s (0.2 s summed) | 0.70-0.72 s (4.1-4.2 s summed) | 0.67-0.75 s (3.9-4.3 s summed) |
  | Gemma 4 12B (140) | 0.44 s (0.2 s summed) | 0.85-1.0 s (6.1-6.3 s summed) | 0.82-0.85 s (6.0 s summed) |

  On this machine the front end (`newLibraryWithSource`) is the whole cold cost: 4-6 s of CPU per load, 0.4-0.6 s wall time on
  12 cores. That is what metallibs would remove. With a cold front end, archive hits saved nothing measurable here. On a Mac with
  fewer cores (the customer's M1 Pro: 15.3 s) the same work takes longer. Metallib loads are measured in #735 (waits for the toolchain).
  Pitfall: `sharplight-convert precompile` does not replace a binary set whose descriptor is already stored, even when its single
  archive entry differs (other `--slots` / `--ctx`, more kernels): it logs "Already stored". `strip --tier binary` first (#736).
- **`sharplight-convert`** registers the Metal provider: `AddSharplight()` adds Metal, Vulkan, then CPU, and the tool adds CUDA.
  `--device metal:0` and `--all-devices` run both stages on a Mac, and `--profile <metal profile>` writes MSL anywhere, plus
  metallibs on a Mac with the toolchain. The old docs listed only Vulkan, CUDA and the CPU.
- **Known GPU families (#252).** `MetalProvider` is an `IKnownDeviceCatalog`: `--profile metal:apple7` (`apple8`, `apple9`,
  `apple10`; `profile --list` / `profile --known metal:apple9 --driver 15.3`) needs no exported profile and no Mac. Metal code
  generation reads only the SIMD width (32), the threadgroup memory the kernels are specialized for (32 KB) and the features
  (`fp16`, `subgroup_ops`, `int_dot`, `matrix_f16_8x8` from Apple7 on), all the same on every Apple-silicon family, so the code tier
  descriptor (what stored sets are matched on) is identical for every family and a set built for one serves every Apple-silicon Mac.
  `--driver` is the target's macOS version (default 13.0); it only fills `os_version` / `metal4`. Memory, buffer limit, GPU
  architecture and registry id differ per chip and are left out; the archive (GPU machine code) still needs the Mac. Checked on the
  Mac mini (M6, `apple_family` 10, macOS 27.2): `KnownFamilyProfileTests.ProfileMatchesTheLiveDevicesCodeTier` compares a live export
  with the family profile, and Qwen3-0.6B Q8_0 precompiled with `--profile metal:apple7` (159 MSL kernels, 55 s, no toolchain
  installed) loaded on the M6 with an empty kernel cache and zero Slang compilations. An Apple GPU with other limits (a future family
  with more threadgroup memory or 16x16 matrices) would need its own entry and a new code tier.
- **`sharplight --save`** (`PackageSaver`) stores the MSL a load used, the metallibs and the archive (#670). It exports the load's
  recording instead of running the portable stage again, and completes it first through the provider-neutral
  `IExecutionProvider.CompletePortableCodeAsync` (via `CompilationArtifacts.CompletePortableCodeAsync`), which Metal implements with the
  same `MetalLibraries.AddTo` as its portable stage: metallibs stored with the model are reused, the others are built where the Metal
  toolchain is installed. The archive is then compiled from the metallibs, as at load. Without the toolchain the file holds the MSL
  and the archive, as before; `sharplight-convert precompile` on a Mac with the toolchain adds the metallibs later.
- **Archive in the artifact store (#655; one shared archive, replaced by per-segment archives in #683 below).** Models without a `.slm` (GGUF files, graphs built in code) have no device stage of
  their own, so before #655 their GPU code came from macOS's Metal cache, which is cold after every new build of the host program
  (Gemma 4 12B on an M1 Pro: 9-15 s instead of 1.3-4 s). Now each device also keeps an archive in the artifact store, in the set
  of the binary-tier target above (same descriptor, key `metal/binary_archive`: GPU architecture, OS build, kernel ABI), as Vulkan
  keeps its pipeline cache there. On the first compile the device opens it for lookups (after the model's own archive; a hit counts
  in `PipelinesFromArchive` and `PipelinesFromStoredArchive`). Pipelines found in neither are recorded (their function and library
  stay retained), and `PipelineArchiveRecorder` merges them into the stored archive on `ArchiveSaveSchedule`'s pacing, taken from
  the Vulkan saver (#552): the first save right after the load, later ones ≥ 10 s and ≥ 20x the last save's time apart, the last
  one at device disposal. Merge, not replace: a save continues from the archive in the store. If another process wrote it since,
  the save starts from that one and adds all of its own pipelines again. A stored archive Metal refuses is counted in
  `RejectedDeviceCode` and deleted. Past 512 MiB the entry is deleted and the device stops writing; the next process rebuilds it
  from the pipelines it uses. Core, Hosting and the store know nothing of Metal: the device uses `ArtifactStore.EntriesFor` with
  its own target. `SHARPLIGHT_MTL_ARCHIVE_STORE=0` turns lookups and saves off; disabling `kernel_binaries` does too. CI checks it
  with `PipelinesCompiledAtLoadAreStoredForTheNextProcess` and `ADamagedStoredArchiveIsRejectedAndReplaced` (Metal unit tests).
  The merge logic runs on any OS: `PipelineArchiveRecorderTests`. Checked on the Mac mini in #680 (below); the customer's M1 Pro
  load times are still open.
- **One small archive per compiled segment (#683).** The shared archive above grew with every model and test suite run on a device:
  on the Mac mini it reached 169 MiB (~4400 pipelines), and Metal's cost of opening and extending an archive grows with all it holds.
  Opening it took 5-34 s per process; the 21 pipelines of Qwen3-0.6B Q8_0 it no longer took were merged again by every process
  (a minute at 6-10 GB peak RSS), and each merge left ~2 GB of work files under `$(getconf DARWIN_USER_CACHE_DIR)com.apple.gpuarchiver`,
  which Metal did not delete: 117 GB had piled up there, plus 11 GB of temporary `archive-*.metallib` files of killed processes in the
  cache folder's `metal/`, and the disk was full. A `sharplight <Qwen3-0.6B Q8_0> --bench 16` took 68-210 s against 1.3-1.8 s with
  `SHARPLIGHT_MTL_ARCHIVE_STORE=0`. Now the entries of the binary-tier set are small archives with keys of their own, like the
  per-kernel entries Vulkan and CUDA keep: `metal/segment/<SHA-256 of the segment's kernel keys>` holds the pipelines of one compiled
  segment (`StoredSegmentPipelines`: opened once before its pipelines are created, written again with all of them only when one was
  missing), and `metal/pipeline/<kernel key>` single pipelines (prepare, #663, and pipelines created outside a segment's compile),
  looked up after the segment's archive. `PipelineArchiveRecorder` writes each entry as a new archive (no read-modify-write, so
  concurrent processes cannot lose each other's pipelines), the store's least-recently-used eviction (2 GiB cap) drops entries no model
  uses, and the shared `metal/binary_archive` entry is deleted when a device opens the store. One archive per pipeline was measured
  first: Metal's `newBinaryArchiveWithDescriptor` costs a fixed ~40 ms per archive summed over 12 threads (~3 ms of wall time each,
  contended), 4 s summed for 100 pipelines, hence one per segment. Mac mini (Apple M6), `SHARPLIGHT_LOAD_TIMING=1`, fresh store:

  | | First run (compiles, stores) | Next runs |
  |---|---|---|
  | Qwen3-0.6B Q8_0, 100 pipelines | 3.3 s process, 1 entry of 3.3 MB | 1.24-1.29 s process, 100 / 100 from the store, 99 ms pipelines summed, 1.48 GB peak RSS |
  | Gemma 4 12B QAT q4_0, 140 pipelines | `decode` 6.9 s | `decode` 0.5 s, 140 / 140 from a 5.5 MB entry, 2.0 s process |
  | Qwen3-0.6B, one archive per pipeline (not kept) | 3.5 s | 1.53 s, 4.1 s pipelines summed |

  **Every written archive leaked a `gpuarchiver-*` folder (#1072).** Measured with small Objective-C repros and the test suites, each in an
  app bundle of its own (so its folder `$(getconf DARWIN_USER_CACHE_DIR)<bundle id>/com.apple.gpuarchiver` sees no other process; programs
  without a bundle id share `com.apple.gpuarchiver`, all `dotnet x.dll` programs `com.microsoft.dotnet.dotnet/com.apple.gpuarchiver`):
  the first `addComputePipelineFunctionsWithDescriptor:error:` of an archive that compiles creates one folder (0.5-2.5 MB: an LMDB
  `PersistentState`, descriptors, AIR, GPU code), or `serializeToURL:error:` does when every pipeline came from Metal's compiler cache.
  Metal never deletes it: not when the archive is released, not when the device is, not at exit, with or without a serialization
  (macOS 27.2, Apple M6; the earlier "deleted asynchronously" was other processes' folders coming and going in the shared one). It holds
  open no file, and `serializeToURL` reads it (deleted before, the serialization fails with "cannot open .../PersistentState"). Loading an
  archive, pipelines from archives (hits and misses) and plain compiles create none. So `MetalBinaryArchive` lists the folder before and
  after every add and the serialization (`ArchiveWorkDirectoryTracker`; all archives of the process serialized by one lock, re-listed only
  when the folder's mtime changed) and collects the new entries. Since other processes create theirs in the same folder at any time (the
  fleet: one every ~3 s), and a foreign folder deleted breaks that process's serialization, the archive deletes a folder at disposal only
  if it was serialized successfully and exactly one new entry appeared across all its operations; two or more (one is foreign), or no
  successful serialization (nothing added, cancelled, failed), delete nothing and count as unattributed in
  `MetalDevice.ArchiveWorkDirectories` (`ArchiveWorkDirectoryTrackerTests` cover the rule on a faked listing). Whole
  `Sharplight.Metal.Tests` run (131 tests): 13 and 26 folders (14 MB) left before, 0 after, same time (13.8-14.5 s); after the
  attribution rule (141 tests, two runs, load ~9 from other slots): 0 folders, 20.6-25.0 s, `MetalCodeTests` 9.2-9.3 s; the new
  `WrittenArchivesDeleteTheirMetalWorkDirectories` writes 5 archives and finds and deletes 5 folders. `Sharplight.Vulkan.Tests` through
  MoltenVK (125 tests of `BatchMatMulTests`, `ConvTests`, `DataOpTests`, `DeviceLifetimeTests`) left none before the change: MoltenVK
  creates no archive it adds pipelines to. `tools/infra/disk-guard.sh` still removes leftovers older than 2 h (other programs, killed
  processes, unattributed folders).
- **Archive in the artifact store, measured on the Mac mini (#680).** Apple M6, macOS 27.2.1 (26B131), no Metal toolchain.
  `Sharplight.Metal.Tests` (cold `SHARPLIGHT_COMPILATION_CACHE`, as CI's first run, then warm): 55 tests, 0 failed, 2 skipped
  (`ProviderIsUnavailableOffMacOS`, `PrecompiledMetallibsReplaceTheSourceCompileAtLoad`: no toolchain), exit 0, 31 s cold / 5 s
  warm, no "Foreground threads were left running". `PipelinesCompiledAtLoadAreStoredForTheNextProcess`: "53 of 53 pipelines from
  the stored archive (1632 KiB; 53 compiled by the first device)": every pipeline, so the archive add and the lookup agree on the
  function identity on real hardware. `ADamagedStoredArchiveIsRejectedAndReplaced`
  and `DeviceStageArchiveServesThePipelinesOfLaterLoads` pass; the suite leaves a `metal.binary.binary-archive.*` set in the cache dir.
  The CI run was not read (the issue made it optional).
  New host builds (the customer's case): `samples/Sharplight.Cli` published once, then each "new build" is a fresh copy whose apphost is
  re-signed ad hoc with its own identifier (`codesign -f -s - -i <unique id>`; every unsigned .NET apphost is otherwise `apphost`),
  `sharplight <gguf> --provider metal -p hi -n 1` with `SHARPLIGHT_LOAD_TIMING=1`, all copies sharing one artifact store:

  | Run | Qwen3-0.6B Q8_0 (100 pipelines) | Gemma 4 12B QAT q4_0 GGUF (140 pipelines) |
  |---|---|---|
  | First copy, empty store (Slang + Metal compile) | `decode` 3.6 s, 100 Slang compiles | `decode` 19.9 s, 140 Slang compiles (19.6 s summed) |
  | Same copy again | 0.33 s, 100 / 100 from the store | 0.55 s, 140 / 140 from the store |
  | New re-signed copy, same store | 0.36 s, 100 / 100 from the store | 0.43-1.15 s typical, 140 / 140 from the store, in every one of 12 copies |
  | New copy, `SHARPLIGHT_MTL_ARCHIVE_STORE=0` | 0.53 s (150 ms pipelines summed) | 1.13 s (876 ms pipelines summed) |

  So a new build of the host makes no Slang compile and finds every pipeline in the stored archive; on this Mac `decode` is then
  0.4-1.2 s and the process 1.3-2.3 s, inside the 1.3-4 s target. The "cold in program B" effect of the customer (above) did not show
  here: with the store off, a new copy's pipelines took 0.15 / 0.9 s summed, so Metal's system cache was warm across programs (its
  directory under `$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal` is per user, not per program, on macOS 27). Whether the archive
  alone gets an M1 Pro whose cache is cold per program to the target is open: with a cold front end the library compile
  (`newLibraryWithSource`) still runs and was the whole cold cost in #669; only metallibs (#735) remove it.
  Noise: the Mac mini was swapping (7-7.5 of 8 GB swap, other agents' jobs) and some runs of new *and* old copies took 3-21 s in
  `decode`. The new `[load]` timings (`segment built in`, `stored archive opened in`, #680) put that time in the `MetalSegment`
  constructor (allocation, reset launches, waiting for its kernels), not in opening the archive (9-43 ms) or in kernel
  compiles, and a copy's first run was not slower than a later one in the last round. Re-measure on an idle Mac before reading
  a single run.
- **"Cold in program B once more, then warm for every program" (customer report, unexplained).** Kernels that program A compiled
  were cold again on the first load in a differently signed copy B (9-15 s). After that they were warm for every copy, even
  never-started ones, and the MSL handed to Metal was byte-identical. This fits a system shader cache whose entries are first
  written per program (code-signing identity) and later promoted to a shared cache. That is an inference, not documented by
  Apple. With metallibs and the archive stored in the `.slm` the load skips both compilers, so it does not depend on that cache.
  To measure cold loads, use a new signed copy of the program and an empty `SHARPLIGHT_COMPILATION_CACHE`.

### Cold loads of large packages (#932)

Report: a 6.5 GB `.slm` took 13 s to load on a Mac whose SSD reads 5 GB/s sequentially (0.5 GB/s). Metal wraps the mapped model
file without a copy (`newBufferWithBytesNoCopy`, `MetalDevice.TryWrapMapping`). Before that, it brings the whole mapping into memory,
so a cold load is bounded by how fast that happens. Measured on the Mac mini (Apple M6, 16 GB, internal SSD at 3.2-3.3 GB/s with
large reads; each file was evicted from the page cache with `msync(MS_INVALIDATE)` before a run, since there is no `sudo purge`):

- **Page faults are slow.** Touching one byte per page of a mapping on 12 threads (the prefault before #932) reaches 1.0-1.6 GB/s.
  Each fault reads one small read-ahead cluster. On one thread it is 0.8-0.9 GB/s, and `madvise(MADV_WILLNEED)` / `F_RDADVISE` first
  only get it to 2.0-2.4 GB/s. Plain `pread`s of 8 MiB on 1-6 threads read at the disk's 3.2-3.3 GB/s; 12 threads lose ~10 %.
- **Read, then touch, piece by piece.** `MappedFilePrefault` (since #932) reads each 8 MiB piece through the file (at most 4 reads
  in flight) and then touches its pages, which are soft faults by then. Reading the whole file first and touching it afterwards is
  no good when the file is larger than the free memory. The pages are evicted in between, and the 7 GB file took 11.9 s that way.
  Pieces already in the page cache (`mincore`) are only touched. `SHARPLIGHT_MTL_PREFAULT_READ=0` restores the touch-only form,
  and `SHARPLIGHT_LOAD_TIMING=1` prints `[load] mapping wrapped: … prefault N ms (file reads|page touches, MB/s)`.

  | Package (cold) | Prefault, touch only | Prefault, read + touch | CLI `-p hi -n 1`, touch / read |
  |---|---|---|---|
  | Llama-3.1-8B Q4_K_M `.slm` (4.9 GB) | 3.06-4.43 s (1.1-1.6 GB/s) | 1.45-2.02 s (2.4-3.4 GB/s) | 3.8-5.2 s / 2.15-2.85 s |
  | Gemma 4 12B QAT Q4_0 `.slm` (7.0 GB) | 4.7-9.5 s (0.7-1.5 GB/s) | 2.09-2.45 s (2.9-3.3 GB/s) | — (see below) |
  | Warm page cache, Llama `.slm` | 60 ms | 72 ms | |

  The Gemma runs failed their first execution with Metal's "Insufficient Memory": other agents held up to 10 GB wired on the 16 GB
  machine at the time. The load itself took 3.0 s: 0.6 s import, 0.3 s lowering, 0.4 s kernels from the cache, 2.1 s prefault.
  The ranges are over interleaved runs with memory pressure from other agents.
- **Fragmented files read slowly whatever the reader.** Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf in `~/models` reads at 0.8 GB/s even
  with sequential `read()`s. `F_LOG2PHYS_EXT` shows 581,235 extents of 8 KiB on average. The same bytes rewritten (`cat a > b`, or
  `cp`, which does not clone without `-c`) are 153 extents and read at 3.1 GB/s. Our converter's `.slm` files have 60-220 extents of
  30-80 MB. The two fragmented files on the Mac mini (81k and 581k extents) were both written while its disk was full (#683,
  1.9 GB free), when APFS fills the remaining small free blocks. Interleaved 64 KiB writes of two files did not fragment them
  (APFS's delayed allocation gives 8 MB extents), so our sequential downloaders (`FileTransfer`, `PackageDownloader`) are not
  suspected. A model file that loads far below the disk's speed with `SHARPLIGHT_LOAD_TIMING`'s `file reads` may be fragmented. Copying it
  to a new file on a volume with free space fixes it.
- **Fragmentation warning (#938, Linux #947).** Every model load from a path (`TaskModel.Load`, the
  CLI, hosting, Studio) starts `ModelFileFragmentation.StartCheck` on a thread-pool thread: the model's files of at least 1 GB (a folder's
  largest 16, two levels deep, links followed; auxiliary files too) get their extents counted over the first GiB (physically contiguous
  neighbours count as one, at most 250 ms per file). Pieces averaging under 128 KiB (`FileFragmentation.MinAverageExtentBytes`; 1 MiB before
  #1053) give the load log a line starting "Model file is fragmented:" with the estimated piece count and the fix (`cp`, on Linux
  `cp --reflink=never`: a reflink copy shares the pieces). When the file's volume is nearly full (under 15 % free, or not room for two copies of
  the file: `FileFragmentation.IsVolumeNearlyFull`, from `Measure`'s `VolumeFreeBytes` / `VolumeTotalBytes`), the line says to free disk space
  first, because APFS then hands out small extents and the copy is fragmented again. A process warns once per file (until its length or write
  time changes), so a long-running host or Studio does not repeat it on every load. The Llama file above:
  ~511k pieces of 9 KiB, 41 ms for its first GiB. The CLI prints it on stderr, hosting logs it as a warning (`HostedLoadWarnings` when no load
  log is configured), Studio writes it to its log. `SHARPLIGHT_FRAGMENTATION_CHECK=0` (`TaskLoadOptions.FragmentationCheck`) turns it off; `ModelFileFragmentation.Measure(path)` /
  `FindFragmented(path)` are public for tools. Studio (#946) also checks its library in the background: fragmented models get a badge, a load
  banner and a notice in the package inspector, with *Defragment (copy)*, a preallocated stream copy renamed over the original (docs/studio.md
  "Fragmented files"). .NET's `File.Copy` clones on APFS (0 ms, the same 581,235 extents), so the copy must be a stream copy; the stream copy of
  that file has 19 extents and took 10 s.
  - Threshold (#1053): a user's GGUF of 9423 extents of ~0.7 MiB and `.slm` of 1 MiB extents (M1 Pro, 90 % full disk) read at 3.6-4.4 GB/s,
    yet the 1 MiB limit warned on every load. Cold reads (`F_NOCACHE`, 8 MiB `pread`s by 1-8 threads, as the prefault does) on the Mac mini,
    of files whose extents were made a fixed size (a clone with every other piece rewritten, so it gets new blocks):

    | Average extent | 8 KiB (#932 file) | 16 KiB | 32 KiB | 64 KiB | 128 KiB | 256 KiB | 512 KiB | 1 MiB | ≥ 4 MiB (healthy files) |
    |---|---|---|---|---|---|---|---|---|---|
    | GB/s | 0.8-1.2 | 1.1-1.9 | 1.3 | 1.2-2.3 | 1.8-3.0 | 1.7-3.2 | 2.0-2.9 | 2.6-3.1 | 3.2-3.4 |

    Real files on the same disk: 1.1 MiB extents (gliner's `pytorch_model.bin`) 3.36 GB/s, 2.2-200 MiB 3.2-3.4 GB/s. The new limit warns where a
    file reads at about half the disk's speed or worse (the alternating test layout is a worst case; a real 0.7-1 MiB file reads at full speed).
  - macOS: `fcntl(F_LOG2PHYS_EXT)`, one call per extent. `fcntl` is variadic: on Apple arm64 its third argument goes on the stack, so the
    P/Invoke passes the pointer as every argument (registers and the first stack slot).
  - Linux (and Android): `ioctl(FS_IOC_FIEMAP)`, 512 extents per call (x86-64 / arm64 pass variadic arguments in registers). Extents without
    a place yet (`UNKNOWN` / `DELALLOC`) and inline data are not counted; tmpfs and filesystems without FIEMAP give null. Compressed extents
    (`ENCODED`, btrfs `compress=`, Fedora's default) are not counted either, and a file whose first GiB is at least 1/8 compressed gives
    null: the uncompressed stretches between compressed 128 KiB extents are small pieces whatever the disk's state (a bf16 safetensors
    shard: 269 pieces of 807 KiB), and a copy is compressed the same way. On fedora-blackwell's btrfs (zstd) none of 165 model files of
    ≥ 1 GB was reported (77 measured, 88 mostly compressed), 0-4 ms each; a file written in 64 KiB blocks interleaved with another file
    (each block synced) counts 256 pieces, as `filefrag` does.
- **Early start (#936, docs/benchmarks.md section 355).** The prefault starts when the placement is known (`CompiledModel` compile start,
  `MetalDevice.StartMappedWeightPrefetch`), beside graph lowering and kernel loads: one background `MappedFileEarlyPrefault` per mapping
  that holds weights of the Metal segments, with the same read + touch per piece on the thread pool (at most 4 pieces at a time, so the
  load threads stay free for lowering). It `mlock`s every Metal weight of the mapping as it reads it, since the wrapped runs are only known
  after lowering; the first `TryWrapMapping` of the mapping waits for it, takes its locks over (the segment unlocks them after committing its
  residency set, as before) and runs the prefault once more, which only touches the cached pieces (15-50 ms) and reads any that were evicted.
  It is skipped (log line `[load] early prefault skipped`) when the mappings' pages not in memory plus a reserve (1/8 of memory, at most
  4 GiB) do not fit the host's free memory; the wrap then reads and locks as before. Cancellation and disposal of the compilation stop it
  and release its locks. `SHARPLIGHT_MTL_PREFAULT_EARLY=0` turns it off; the wrap's timing line ends with `early prefault N ms (...),
  started N ms before the wrap, waited N ms`. Cold files with cached kernels: Llama-3.1-8B `.slm` CLI `-p hi -n 1` 2.28-2.38 → 2.13-2.23 s,
  Gemma 4 12B 3.22-4.21 → 2.97-3.57 s. Only lowering (0.2-0.3 s) runs before the first wrap, so the gain is about that much. With cold
  kernels the load time stays the same (2.8-2.9 s): the kernel compiles take longer than the prefault either way.
- **CPU provider (#937).** `MappedWeightWarmup` (from the start of the compilation, on background threads) does the same on macOS: each
  8 MiB piece of the CPU segments' mapped weights is read through its file (`IWeightSource.TryGetFileRange`; ranges that continue each
  other are joined) and then touched, cached pieces only touched, four threads. The shared steps are `Runtime/MappedFileReads.cs` in
  Core, compiled into Sharplight.Metal as linked source. It runs from 256 MiB on. `SHARPLIGHT_LOAD_TIMING=1` prints
  `[load] weight warm-up: N MB in T ms (file reads, MB/s)`, or why it was skipped or cut; `SHARPLIGHT_WEIGHT_WARMUP=0` (`TaskLoadOptions.WeightWarmup`) turns it off.
  Cold runs (`sharplight <model> --provider cpu -p hi -n 1`, file evicted first, other agents' processes on the machine):

  | Model (cold, CPU) | Warm-up off: total / prompt | Warm-up on: total / prompt | Warm-up |
  |---|---|---|---|
  | Qwen3-0.6B Q8_0 GGUF (604 MB in place) | 0.90-1.29 s / 413-646 ms | 0.62-0.68 s / 123-139 ms | (not timed) |
  | Llama-3.1-8B Q4_K_M `.slm` (4.4 GB in place) | 3.3-7.9 s / 2.8-6.9 s | 1.92-2.29 s / 1.30-1.60 s | 1.4-1.7 s, 2.7-3.2 GB/s |

  The Llama rows ran with the reserve lowered to 1 GiB (a local build): the other agents left 1.8-5 GB available, and #937's rule
  (all weights + copies + 4 GiB within the available memory, or nothing) skipped the warm-up, also for Qwen3-0.6B later on (2.2-2.5 GB
  available). Without the warm-up the first pass faults the weights in at 0.6-1.6 GB/s.
- **Fit rule on macOS (#945).** The first pass faults all these pages in anyway; reading them earlier only loses when they are evicted
  before the pass reaches them. So on macOS the warm-up reads the longest prefix in graph order whose pages not yet in memory (`mincore`,
  `MappedFileReads.ResidentBytes`) fit the available memory less the CPU's copies / states and a reserve of an eighth of the installed
  memory, at most 4 GiB (2 GiB on the 16 GB Mac mini; `MappedWeightWarmup.ReserveBytes` / `Fit`; the range crossing the budget is cut
  to whole 8 MiB pieces). Linux keeps the all-or-nothing rule with 4 GiB (not measured there). Llama-3.1-8B Q4_K_M `.slm`, cold, CPU,
  interleaved pairs with the order rotated (anonymous random data held by another process for memory pressure):

  | Available (engine) | Warm-up | Off: total / prompt | On: total / prompt |
  |---|---|---|---|
  | 6.8-9 GB (no extra pressure) | 4.2-4.4 GB | 3.22-3.76 s / 2.74-3.09 s | 1.91-2.05 s / 1.32-1.37 s |
  | 3.6-6.7 GB (7 GB held) | 1.0-4.4 GB prefix | 3.35-5.96 s / 2.80-5.38 s | 1.99-4.89 s / 1.32-3.89 s, 6 of 6 pairs faster |
  | 5.1-5.9 GB (9 GB held) | 2.5-3.3 GB prefix | 3.17-5.68 s / 2.77-5.02 s | 2.31-2.85 s / 1.84-2.27 s, 6 of 6 pairs faster |

  #937's rule skipped every one of these runs (4.4 GB + 0.5 GB copies + 4 GiB > available). Qwen3-0.6B Q8_0 under the same pressure:
  0.70-0.78 s / 115-122 ms on, 1.00-1.07 s / 454-462 ms off. Two pairs in the first seconds after the holder had started (others' memory
  still going into the compressor) were slower with the warm-up (359 MB prefix: 6.35 vs 3.73 s; 2.2 GB: 5.06 vs 3.83 s); no settled run was.
  Below ~1 GB available the planner refuses the 8B model on the CPU anyway ("Model does not fit").

### Residency after the prefault (#1052)

Report (M1 Pro 16 GB, Gemma 4 12B Q4_0 GGUF, 6.5 GB, `serve --ctx 8192 --slots 2 --kv-type q8_0`): after an 8-minute idle pause the
segment build took 4.1-6.2 s instead of 0.5-0.7 s warm. `sample` put ~3.5 s into one `MetalResidencySet.CommitPending` →
`-[IOGPUMetalResidencySet requestResidency]`, after the 1.6-1.9 s prefault. `requestResidency` wires the pages of the no-copy buffers.
Pages that are not in memory any more are faulted in one read-ahead cluster at a time (as touching does, ~1 GB/s).

The cause is the page cache, not the idle GPU. Measured on the Mac mini (M6, 16 GB, other agents' memory in use, 7.6 GB of swap)
with the same GGUF (6.98 GB). Each run had the file evicted first (`msync(MS_INVALIDATE)`). Pressure came from 6-8.5 GB held by
another process:

- Right after reading the whole file and touching it, only 65-80 % of its pages were still cached under pressure (`mincore`). The
  prefault's first pieces were evicted again while its last ones were read. `requestResidency` then took 1.2-3.9 s. With enough free
  memory it took 46-76 ms for the same 7.65 GB, whether the file had been cold or warm before the prefault.
- After 5-minute pauses, 3 of 4 runs had a slow `requestResidency` (3.3-6.2 s) and one a fast one (70 ms). The pause matters through
  the memory others take meanwhile. "Right after another GPU run" is fast because the previous run has just freed its 7 GB.
- Overlapping did not help. A background `requestResidency` started at the wrap and run beside the prefault took 6.2 s instead of
  3.9 s after a pause, and the build took 6.40 s instead of 6.56 s. Residency without any prefault wires at 2.7 GB/s on an idle
  machine (2.64 s vs 2.09 s prefault + 0.05 s). So the prefault stays, and its pages must stay in memory until they are wired.
- **Fix: lock what will be wired.** The prefault (`MappedFilePrefault`) now `mlock`s the parts of each 8 MiB piece that fall in the
  runs Metal wraps (`MappedWeightRuns`), right after reading the piece. The segment commits the residency set once its buffers exist and
  then `munlock`s, so the GPU's wiring holds the pages from then on. Wired memory at the end is the same as before; it is only reached
  earlier. When `mlock` fails (wired-memory limit: `vm.user_wire_limit`), the rest of the file is only touched.
  `SHARPLIGHT_MTL_PREFAULT_LOCK=0` turns the locking off. Without a residency set (`SHARPLIGHT_MTL_RESIDENCY_SET=0`, macOS < 15),
  nothing is locked.

  | 7.5 GB held by another process (re-touched every 0.5 s), file cold | `requestResidency` | segment built | `Compiled 'decode'` (load) |
  |---|---|---|---|
  | Locked (default) | 152-160 ms | 2.44-2.60 s | 2.80-3.00 s |
  | `SHARPLIGHT_MTL_PREFAULT_LOCK=0` | 1.70-3.05 s | 3.88-5.31 s | 4.31-5.60 s |

  The runs alternated, three of each. Without pressure the two are the same: residency 47-183 ms, and warm-cache builds of 0.41-0.49 s.
  The first request (14 prompt tokens, 8 generated) ran at 11.6-15.1 tok/s overall either way, so no cost moved into the first run.
- `SHARPLIGHT_LOAD_TIMING=1` reports every commit of at least 16 MB or 5 ms:
  `[load] residency set: 115 buffers, 7.65 GB committed in 0.0 ms, requestResidency 157 ms; set 115 buffers, 7.65 GB`. The
  `mapping range wrapped` line also says how much the prefault locked (`6.96 GB locked`). A slow `requestResidency` together with
  `0.00 GB locked` means the pages had to be read again.
- After the same pauses, pipelines from the binary archive took 4-6.7 s summed over the load threads instead of 0.14-0.17 s. That
  ran beside the prefault and the residency and did not lengthen the build here.

- **Copied weights are not locked through the commit (#1307).** The early prefault (#936) locks every weight of the mapping, since which
  ones Metal wraps is only known after lowering; the segment now unlocks the sources of the weights it copies (repacked Q8_0, ...) before it
  commits the residency set that wires their copies. Before, a Q8_0 model was wired twice during the commit: Gemma 4 E4B Q8_0 (8.19 GB)
  locked 8.12 GB and committed 8.31 GB, which hung the 16 GB Mac mini (kernel watchdog, 15.9 GB wired). Peak wired delta of
  `sharplight --bench 512` (`vm_stat`, Mac mini M6):

  | Model (file) | Before | `SHARPLIGHT_MTL_PREFAULT_LOCK=0` | After |
  |---|---|---|---|
  | Qwen3-0.6B Q8_0 (0.64 GB) | +1.42 GB | +0.74 GB | +0.73 GB (0.63 GB unlocked) |
  | Gemma 4 E4B Q8_0 (8.19 GB) | panic | +8.44 GB | +7.94 GB (7.84 GB unlocked; pp512 1365 tok/s, tg 27.1 tok/s) |

  `SHARPLIGHT_LOAD_TIMING=1` prints `[load] segment N: unlocked X MB of copied weights' sources before the residency commit`.

### Resident before the upload (#2283)

Report (#2236's memory record, Mac mini M6 16 GB): every Sharplight run of a Q8_0 GGUF showed a compressor peak of ~8.1 GB, one
more copy of the weights beside the 8.7 GB in Metal buffers; llama.cpp stayed near 1 GB. At 16K the machine reached the critical
pressure level and swapped out 2.2M pages.

There is no second copy. Q8_0 is repacked straight into the Metal buffers' contents (`WeightCopier.CopyChunk`), no scratch stays
alive, and the mapped source is page cache. The 8 GB are the Metal buffers themselves, on their way in. A timeline of the load
(`bench/s2283/timeline.py`, Gemma 4 E4B Q8_0, `--bench 512`) shows it:

- Shared-storage buffers are ordinary anonymous memory until they are resident. The segment filled them first (12.7 s) and the
  residency set was committed at the first execution. With less free memory than the model's size (other processes, the file's own
  page cache), the system compressed the weights as fast as they were written: the compressor grew from 3.6 to 8.2 GB during the
  upload while wired memory stayed at 2.0 GB. The first `requestResidency` then decompressed and wired them (7.7 s, compressor back
  to 1.5 GB).
- Committing the set before the upload is not enough. `requestResidency` wires the empty buffers in 0.1-1.5 s, but Metal ends the
  residency of a set that no command buffer uses 2.5-4.5 s later: wired memory fell from 10.6 back to 2.2 GB in the middle of the
  upload, and the rest went through the compressor as before. The same happened with the default settings, where the segment
  already committed early for the prefault's locks (#1052).
- **Fix: resident before the upload, and kept so.** `MetalSegment` commits the residency set before it copies weights, and
  `MetalResidencySet.BeginKeepResident` asks for the residency again every 250 ms (0.1 ms when resident) until 30 s after the
  upload, by when the first execution's command buffers hold it. A model that is loaded and not run is Metal's to unwire again.
  The sources of copied weights are unlocked before the commit as before (#1307). `SHARPLIGHT_MTL_RESIDENT_UPLOAD=0` restores the
  old order.

Qwen3-8B Q8_0 (8.71 GB), `sharplight --provider metal --bench 512 --batch 2048` with `SHARPLIGHT_MTL_PREFAULT_LOCK=0
SHARPLIGHT_MTL_NO_COPY=0`, alternating runs on the Mac mini (other agent slots running):

| | Compressor growth | Swap-outs (16 KiB pages) | Upload + `requestResidency` | pp512 / decode tok/s |
|---|---:|---:|---:|---:|
| Resident upload | 0.39 / 0.36 GB | 0 / 0 | 7.9 / 8.5 s | 1144 / 17.8, 1140 / 17.9 |
| `SHARPLIGHT_MTL_RESIDENT_UPLOAD=0` | 6.9 / 7.8 GB | 1,446 / 495 | 11.8 / 10.2 s | 1137 / 17.8, 1135 / 17.8 |

`MODELS=qwen8b ROWS=q8_0 ENGINES=sharplight-metal bench/s2236/run.sh` (peak wired / peak compressor in MB / pressure level /
swap-outs per run, as docs/benchmarks/2236.md "Memory"; three passes in this order within 25 minutes):

| N | Resident upload, busy machine | `SHARPLIGHT_MTL_RESIDENT_UPLOAD=0` | Resident upload |
|---|---|---|---|
| 1 | 11,035 / 4,934 / 4 / 196,268 | 10,956 / 8,158 / 2 / 122,968 | 10,997 / 1,702 / 1 / 0 |
| 512 | 11,051 / 2,808 / 2 / 108,952 | 11,057 / 8,154 / 2 / 96,196 | 11,063 / 1,719 / 1 / 24 |
| 4,096 | 11,610 / 2,933 / 4 / 594,859 | 11,557 / 8,144 / 2 / 210,504 | 11,551 / 1,712 / 1 / 0 |
| 16,384 | 13,343 / 7,018 / 4 / 1,512,903 | 13,514 / 8,132 / 2 / 584,104 | 13,285 / 3,328 / 2 / 72,839 |

The first pass ran while other slots' test suites held memory (load average 8.5, 1.9 GB of swap in use at its start): what
the wired model displaces then is other processes' memory, which is where the compressor and the swap-outs of that pass come from.
Its peaks are machine-wide, so they include that. At 16,384 tokens the 16K KV cache and compute buffers leave under 1 GB free
(llama.cpp swaps there too, #2236). Decode and prefill are the same as in #2236 (18.1 / 17.8 / 16.8 / 13.8 tok/s at depth
0 / 512 / 4K / 16K, pp512 1139, pp4096 1017, pp16384 716 tok/s in the third pass). With the default settings (prefault lock,
wrapped mappings) Gemma 4 E4B Q8_0 peaks at 3.3 GB of compressor instead of 8.2 GB (`e4b_default_settings_mem.tsv`).

### Weights held once (#940)

Report (M1 Pro, NativeAOT, the transcribe.cpp GGUFs): wired memory after loading Parakeet Ultra +1.64 GB (transcribe.cpp +0.92 GB) and
Whisper large-v3-turbo +2.31 GB (+1.26 GB), about twice the weights. Cause: Metal wrapped each mapped model file whole, and a wrapped
buffer's pages are wired while it is resident, while the Q8_0 matrices (most of these files) are repacked by the lowering into copies
(`WeightRepack.Q8_0Split`: scales apart, quants 8-byte aligned). So every repacked weight was held twice, once as wired file pages and
once as its copy. LLM files of other formats (Gemma 4 12B QAT Q4_0) are read in place throughout and were not affected.

- **Only the parts kernels read are wrapped.** `MappedWeightRuns.Plan` groups a segment's in-place weights (no repack, no constant data)
  per mapping into runs of consecutive weights (joined across gaps up to 256 KiB, so a layer's norms join its matrices, while a repacked
  matrix splits the run); runs under 1 MiB are copied instead of wrapped. `MetalDevice.TryWrapMapping` wraps a run's pages once per
  device and reuses a wrapped range that already holds a weight (the encoder / decoder / joint graphs of one file share them).
  Only weights whose first byte is 16-byte aligned are read in place (#1344): the kernels' 16-byte vector loads need it, and safetensors
  files do not align their tensors; misaligned weights are copied.
  `SHARPLIGHT_LOAD_TIMING=1` prints `[load] mapping range wrapped: N MB at offset of size`. The file pages of repacked weights stay
  ordinary page cache (clean, reclaimable, not wired); nothing needs releasing.
- **The repack stays.** It pays off on the M6: Whisper large-v3-turbo Q8_0, jfk.wav, 0.43 s per window with it against 0.62 s with
  `SHARPLIGHT_NO_REPACK=1`.
- **Measured on the Mac mini (M6)**: `IComputeDevice.GetMemoryInfo().Usage` (`MTLDevice.currentAllocatedSize`, which counts wrapped ranges
  and copies) after loading and one transcription of jfk.wav. The process footprint (`phys_footprint`) does not show the doubling (wired
  file pages are not part of it): 834-836 MiB for Parakeet before and after.

  | Model (file) | Before #940 | After |
  |---|---|---|
  | Parakeet Ultra Q8_0 (706 MiB) | +1469 MiB | +911 MiB |
  | Whisper large-v3-turbo Q8_0 (845 MiB) | +1967 MiB | +1154 MiB |
  | Gemma 4 12B QAT Q4_0 (6.98 GB) | whole file wrapped | one 6.96 GB run wrapped, 695 MiB held (unchanged) |

  System-wide wired pages (`vm_stat`) while transcribing 11 minutes with Parakeet Ultra: +1489 MiB before, +933 MiB after. The
  `SpeechMemoryTests` bound (Sharplight.Speech.Tests, `SHARPLIGHT_TEST_PROVIDER=metal`) is the file + 512 MiB; `MappedWeightTests`
  (Sharplight.Metal.Tests) checks that a repacked weight between two in-place ones is not wrapped.
- **CUDA / Vulkan** copy resident weights to device memory; they page-lock (`cuMemHostRegister`) or import (VK_EXT_external_memory_host)
  mapped pages only for streamed and sparse expert weights, which read them at every step. The file pages of uploaded weights stay
  clean page cache, so nothing is held twice there.

### Weight splitting under a largest buffer (#766)

`MetalDevice.LargestWeightBuffer` is `maxBufferLength` or `DeviceMemoryLimits.MaxAllocation` (`SHARPLIGHT_LIMIT_MAX_ALLOCATION`),
whichever is smaller (#758); `CompiledModel` splits larger weights into row pieces (`WeightSplitting`). Checked on the Mac mini (M6):

- `WeightSplittingTests` (Sharplight.Metal.Tests, ported from the Vulkan suite; device opened with `MaxAllocation` 1 MiB): split MatMul
  (F32 / F16 / Q8_0), Gather (exact), MatMulId banks (F32 / Q8_0, by rows of every expert and by expert ranges), Conv, grouped Conv and
  ConvTranspose match the unlimited device (products within 2e-3 relative). 14 / 14 passed at the first run; nothing in the Metal
  kernels needed changing.
- Two things did: **wrapped mapped-file runs** (#940) were not bounded, so Qwen3-0.6B Q4_K_M under a 64 MiB limit wrapped one 263 MB
  range (on an iOS device with a small `maxBufferLength` that wrap fails). `MappedWeightRuns.Plan` now ends a run before the largest
  buffer less two pages (the wrap rounds to pages), and `TryWrapMapping` refuses a larger range (the weight is copied);
  `MappedWeightTests.RunsStayWithinTheLargestBuffer`. And **the activation arena** is one buffer too: the automatic rows per pass
  (`LlmModel.BatchTokens`) also halve until the estimated activations fit the devices' smallest `LargestWeightBuffer` (2048 rows of
  Qwen3-0.6B need a 107 MiB arena; under 64 MiB it now picks 512). Below the 512-row floor, give `--batch` yourself.
- End to end, `sharplight <gguf> --provider metal -p "The history of the Roman Empire in three sentences:" -n 128 --trace`,
  `SHARPLIGHT_LIMIT_MAX_ALLOCATION=67108864` against no limit: Qwen3-0.6B Q8_0 (token embeddings split, 677 → 696 nodes) and Q4_K_M
  (wrapped runs of 63.9-66.9 MB) give the same 128 ids. MoE: `tiny-random-inkling2-wide-f32.gguf` (expert banks 384 KiB) with a 256 KiB
  limit (`--ctx 128 --batch 2`) and a 128 KiB limit (`--ctx 64 --batch 1`) gives the unlimited run's 32 ids.

### Speculative decoding: row-invariant and plain forms (#1034)

> Speculative decoding itself (n-gram and draft-head speculators) is a Sharplight Server feature since #1947; the open engine does not speculate. This section records the measurements made on the earlier open engine. The row-invariant lowering it describes stays in the open compiler.

#794 compiles a speculative target decoder (`CompileOptions.RowInvariantRows`) twice and merges the row-invariant and the plain lowering
into one program. Verification steps (`WellKnown.RowInvariantStepSymbol` 1) run the row-invariant launches; everything else (0) runs the
plain ones. Metal uses the same lowering. Checked on the Mac mini (Apple M6), with no code changes needed:

- Kernel suite with `SHARPLIGHT_TEST_PROVIDER=metal`: `RowInvarianceTests` + `PlainMatvecRowsTests` 539 / 539 pass (223 s). This includes
  `Check`'s 2-8-row steps bound to `row_invariant=0` against a plain compile.
- `VerificationRowInvarianceTests` (Families; it now honors `SHARPLIGHT_TEST_PROVIDER=metal`, as `SpeculativeRowInvarianceTests` does):
  the 14 Qwen3-0.6B Q8_0 / Q4_K_M cases are bit-identical to the session. That covers the 516-token prompt at `MaxBatchTokens` 512 with
  k = 3, the 520-token one with k = 7, and the 3- / 6-token prompts. With `SHARPLIGHT_ROW_INVARIANT_STEPS=0` exactly those 5 fail, by 0.0009-0.28.
- Greedy n-gram speculation (k = 3, Qwen3-0.6B Q4_K_M and Q8_0, prompts of 52, 516 and 3 tokens, 96 tokens each) gives the same text as
  plain decoding. With `=0`, Q8_0's 3-token prompt gives a different text.
- Load cost (benchmarks/1034.md): a 4-slot k = 3 decoder for Qwen3-0.6B Q4_K_M takes 0.41 → 0.46 s at its first creation (warm binary
  archive) and 0.09 → 0.14-0.16 s at later creations. Kernels go from 122 to 159. Device memory is unchanged: no plain-only weights, same arena.

### Slang: 8x8 fragment loads from `uint4` shared arrays on Metal

The 16x16-fragment kernels `fe` (causal flash attention), `conv_cm` (convolution GEMMs) and the MoE GEMM stage their tiles in
shared arrays of packed halves (`groupshared uint4 buf[]`, 8 halves per element) and load fragments from them with
`CoopMat.Load(buf, offset / 8, stride / 8)`. Slang's Metal backend (SlangShaderSharp 2026.22.0) cannot emit such a load for
`simdgroup_matrix`; loads from `half` / `float` shared arrays and device pointers work. Minimal repro (compile for target
`metal`, profile `metal`):

```slang
using namespace linalg;
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
typealias Acc = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;
groupshared uint4 buf[256];
struct Params { uint4* a; float* c; };
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 lt : SV_GroupThreadID, uniform Params p)
{
    buf[lt.x] = p.a[lt.x];
    GroupMemoryBarrierWithGroupSync();
    MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(buf, 0, 2);
    MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(buf, 16, 2);
    Acc acc = coopMatMulAdd<float, false>(a, b, Acc(0.0));
    acc.Store<CoopMatMatrixLayout.RowMajor>(p.c, 0, 8);
}
```

Result: `internal error[E99999]: unimplemented feature in Slang compiler: unexpected IR opcode during code emit`. The same
kernel with `groupshared half buf[2048]` (offsets and strides in halves) compiles to `simdgroup_load` from a `threadgroup half*`.
The SPIR-V target compiles both. The Metal forms of these kernels therefore stage their tiles as `half` arrays (`*_FRAG8`).

A second hazard of the same backend: an element-wise product of two fragments (`Acc a * Acc b`, which the SPIR-V target emits as
a component-wise multiply) is emitted as `a * b` on two `simdgroup_matrix` values, and MSL defines `operator*` on
`simdgroup_matrix` as the **matrix** product. The Metal forms therefore avoid element-wise fragment arithmetic: `fa`, `gemm_sg`
and `conv_cm` (single-product form) only load, multiply-accumulate and store fragments. The causal `fe` kernel
keeps its output accumulators in fragments and rescales them per row with exactly such a product (`o[i] * cm`) on every key
tile; a diagonal-matrix product would need the accumulator as a B operand, which Slang's `CoopMat` cannot convert to, so `fe`
has no Metal form and causal prefill ran `fa` (`FA_FRAG8`) there. Since #656 `fm` does that rescale on each lane's elements through an
`__intrinsic_asm` helper on `thread_elements()` instead of a fragment product (see "Causal flash attention on 8x8 fragments").

Issue text for upstream (not posted):

> **Metal: CoopMat.Load from a groupshared vector array fails with "unexpected IR opcode during code emit"**
>
> Loading a `CoopMat<half, MemoryScope.Subgroup, 8, 8, ...>` from a `groupshared uint4[]` array (element offset and stride in
> units of the vector type, as the SPIR-V target accepts) aborts code generation for `-target metal` with E99999 "unimplemented
> feature in Slang compiler: unexpected IR opcode during code emit". The same load from `groupshared half[]` works (emits
> `simdgroup_load` from `threadgroup half*`), and the vector-array form compiles for SPIR-V. Expected: the Metal backend
> reinterprets the vector array as its scalar element type (as for SPIR-V), or reports an unsupported-feature diagnostic.
> Repro: (the kernel above). Slang 2026.22 (via SlangShaderSharp), `-target metal -profile metal`.

### Slang: groupshared loads folded past barriers on Metal (#827)

Slang's MSL emitter (SlangShaderSharp / slangc 2026.22) folds a local variable that is used once into its use, and it does so
across `GroupMemoryBarrierWithGroupSync` (and across function calls); only a store in between stops it. Its CUDA C++ emitter keeps
the order. The workgroup reductions of `rows_split.slang` end with

```slang
float r = sRed[0];
GroupMemoryBarrierWithGroupSync();
return r;
```

and came out as `threadgroup_barrier(mem_flags::mem_threadgroup); return (*_S2)[int(0)];`. The read of the total thus happens
after the barrier that lets thread 0 start the next reduction and overwrite `sRed[0]` with its own partial value. Some threads then
used a wrong mean / variance. CogVideoX's VAE decode (`TinyCogVideoXTests.GraphsMatchDiffusers`, GroupNorms of 2 × 27 648 elements
per group on the split kernels) failed in 1-2 of 5 variants per run at 1e-4 to 2e-3 relative RMS, on native Metal as on MoltenVK. In
repeated runs, the first output that differed was always a GroupNorm whose input was the same, also with `SHARPLIGHT_MTL_SERIAL=1`.
MoltenVK showed the same race through SPIRV-Cross, which #967 fixed in `SpirvPortability`.

Since #827 Metal kernels are compiled with Slang's standard debug information (`CompilerOptionName.DebugInformation`), and Slang
then emits every named local where the kernel assigns it. This is the generic fix: the text scan for `x = shared[..]; barrier`
patterns found more than a dozen such sites (attention, sample, radix_select, nonzero, rope, spatial). Metal's own compiler still
optimizes the code. The kernel cache key has a `metal-keep-locals-1` component, so stored MSL compiled without it is not reused.
`SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0` compiles without it (diagnostics only). Measured on the Mac mini (M6, Qwen3-0.6B Q8_0, `--bench 512`,
three interleaved runs per mode), the fix costs nothing: prefill medians were 9109-9219 tok/s with it and 9192-9210 without, decode
178.2-178.9 and 178.0-178.6 tok/s, and the `decode` compile took 328-344 ms and 326-330 ms. With it, the GPU kernel suite on Metal
(`Sharplight.Vulkan.Tests`, `SHARPLIGHT_TEST_PROVIDER=metal`) passes: 3217 tests, 0 failed. So does `Sharplight.Metal.Tests` (129 tests).
`TinyCogVideoXTests` passed 5 runs in a row on the CPU, MoltenVK and Metal. `MetalBarrierOrderCodeTests` (Sharplight.Vulkan.Tests, no
device) checks the order in the Metal code of `wg_sum`.

Repro (`slangc t.slang -target metal -entry k -stage compute`, with and without `-g`):

```slang
groupshared float sRed[256];
float wg_sum(float v, uint tid)
{
    sRed[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) sRed[tid] += sRed[tid + s]; GroupMemoryBarrierWithGroupSync(); }
    float r = sRed[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}
RWStructuredBuffer<float> o;
[shader("compute")][numthreads(256,1,1)]
void k(uint3 t : SV_GroupThreadID) { float a = wg_sum(float(t.x), t.x); o[t.x] = wg_sum(a * 2, t.x); }
```

## Native Metal provider plan (original design notes)

The next step for Macs is a `Sharplight.Metal` execution provider next to `Sharplight.Vulkan`, with the same graph lowering
and kernel library. Planned design (not started):

- **Kernels from Slang.** `Sharplight.Shaders` already has `ShaderTarget.Metal`; the Slang kernels compile to MSL with the
  same lowering (`KernelProgram`), so the provider mostly needs launch, memory and synchronization code. Feature-specific
  variants get Metal mechanisms behind the provider-neutral names (`matrix_f16`, `matrix_bf16` via `simdgroup_matrix`).
- **Thin Objective-C interop on plain `net11.0`.** No Xamarin / `net11.0-macos` workload: P/Invoke into
  `libobjc.dylib` (`objc_msgSend`, `sel_registerName`, `objc_getClass`) and `Metal.framework` (`MTLCreateSystemDefaultDevice`)
  with a small set of hand-written wrappers for `MTLDevice`, `MTLCommandQueue`, `MTLCommandBuffer`,
  `MTLComputeCommandEncoder`, `MTLBuffer`, `MTLLibrary`, `MTLComputePipelineState`, `MTLSharedEvent`. AOT-compatible, no
  runtime registrar.
- **No-copy weights.** On unified memory, page-aligned mmapped weight files become `MTLBuffer`s with
  `newBufferWithBytesNoCopy:length:options:deallocator:` (storage mode shared), so loading a model maps it instead of copying;
  the GGUF / `.slm` loaders already produce page-aligned tensor data.
- **Matrix units.** `simdgroup_matrix<half|float|bfloat, 8, 8>` (`simdgroup_multiply_accumulate`) for the GEMM and attention
  kernels on M1 and later; **Metal 4 tensor operations** (`MTLTensor`, `mpp::tensor_ops::matmul2d`) on M5 where the neural
  accelerators in the GPU cores are exposed, detected per device and with the simdgroup path as fallback.
- **Two-stage code generation** (the provider contract of [model-format.md](model-format.md#two-stage-precompilation); no
  change to the package format, only new `ArtifactTargets`):
  - *Portable stage* (`PortableCodeFormat` = `air`, `CompilePortableAsync`): Slang's Metal output (MSL) for the request's
    `DeviceProfile`, compiled offline to AIR and linked into a **metallib** (`xcrun metal -c` / `metallib`, or
    `MTLDevice.newLibraryWithSource` + `MTLLibrary` serialization where no toolchain is installed). A metallib is
    GPU-independent within a Metal language version and target OS, so it plays SPIR-V's role: keyed by content hash, stored in
    the `code` tier and shared by every Apple GPU of a profile (Metal version, SIMD width 32, threadgroup memory, features). It
    needs no device, so `sharplight-convert precompile --profile` can produce it on any Mac.
  - *Device stage* (`CompileDeviceSpecificAsync`): an **`MTLBinaryArchive`** with one compute pipeline descriptor per kernel
    (`addComputePipelineFunctionsWithDescriptor`, `serializeToURL`), i.e. the GPU machine code of exactly this GPU family and OS
    build, stored in the `binary` tier and keyed like the Vulkan pipeline binaries (device identity = GPU family / registry id
    class, driver = OS build). Loads pass the archive in `MTLComputePipelineDescriptor.binaryArchives`, so pipeline creation
    skips the backend compiler; a stale or foreign archive is simply a miss (Metal falls back to compiling the metallib). The
    feature name `kernel_binaries` disables the stage, as on Vulkan.
  - Precedence and the per-user `ArtifactStore` stay as they are (package sets, then the store, then compilation).
- **Registration** (DI, like every provider, see [api-overview.md](api-overview.md#registration)): a `Sharplight.Metal`
  assembly with `services.AddMetalProvider(o => ...)` (`MetalProviderOptions`: validation via `MTL_DEBUG_LAYER`, shader
  validation, capture directory), registering `MetalProvider` as an `IExecutionProvider` in the `ExecutionProviderCatalog`.
  `AddSharplight()` adds it on macOS ahead of `AddVulkanProvider()` so discovery prefers it; MoltenVK stays available
  (hosts that do not register the Metal provider, or pick the Vulkan device explicitly) as the fallback and the reference for
  kernel parity.
- **Device properties**: `ConcurrentWorkgroups` and compute units from the GPU core count (IOKit `gpu-core-count`) and
  `maxThreadsPerThreadgroup`, not from the device type (see [the prefill regression](#moltenvk-prefill-regression-round-2)).
- **Argument passing** through `setBytes` (≤ 4 KB, the push-constant equivalent) and GPU addresses (`MTLBuffer.gpuAddress`,
  Metal 3) for the pointer-based kernels; residency sets (`MTLResidencySet`, macOS 15) for large models.
- **Tests:** the same suites as Vulkan (`Sharplight.Vulkan.Tests` structure) on the `macos-15` runners, whose paravirtual
  GPU supports Metal 3 but not every Apple GPU family feature.
