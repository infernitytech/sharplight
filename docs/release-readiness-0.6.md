# When to cut 0.6 (#972)

Assessment of 2026-12-02 (main `13fc1e46`). It covers when `release/v0.6` should be cut from `main`, given the features, performance
(Metal especially) and model work since 0.5. The procedure itself is in [releasing.md](releasing.md).

## Recommendation

The cut itself is #977. It depends on #699, #948, #941 and #976.

**Update 2026-12-02: 0.5 is skipped** (human decision). `release/v0.5` was never published and is merged back into `main` (#699);
0.6 is the first published version since 0.3.3 and the API baseline stays 0.3.3. Until 0.6, `main`'s `0.6.0-alpha.<n>` prereleases
are on nuget.org (#1061).

**Cut 0.6 as soon as the gates below are met, which should take about one to two days of swarm work.
Don't wait for more model or kernel work.** Every Metal improvement measured on the Mac mini landed on `main` after `release/v0.5`
was cut. 0.5 (never published) had Metal as a "preview" whose release notes quote 0.45x prefill and 0.74x decode of llama.cpp (customer M1 Pro). On
`main`, Metal on the M6 is at or near llama.cpp parity, and ahead of it on batched decode and Whisper. That is the headline of 0.6.
The rest of the open board is a long tail of low-priority follow-ups (about 130 todo issues, almost all `low`), and none of it changes
that picture.

The cut is held up by release mechanics and by the work in flight, not by missing features:

| # | Gate | State on 2026-12-02 | Tracked by |
|---|---|---|---|
| 1 | ~~0.5.0 is on nuget.org and the API baseline moves to 0.5.0.~~ 0.5 is skipped: `release/v0.5` is merged back into `main`, the API baseline stays 0.3.3, migration.md and the CHANGELOG mark 0.5 as never published. | Done by #699 | #699 |
| 2 | The streaming speech work in flight is merged: live transcription and Parakeet window overlap. These are the customer's stated conditions for using our STT (#943). | In progress | #948, #941 |
| 3 | `main` is green on one commit in `ci.yml`, `prerelease.yml` (`packages.yml` until #891), `macos.yml`, `studio.yml`, `c-api.yml` and `android.yml`. | Mirror runs of the afternoon (up to `b48c95c6`) were red. Pack had the unlisted CP0002 breaks, fixed by #966 at `3014266e`. CI had style checks plus a Core.Tests start failure; the style checks pass on `13fc1e46`. Android (run 46963805889, `68340393`, after #1004): the desktop comparisons run now; build, sample app, the arm64 container (ids equal, ONNX bit-identical at `neondot`) and the emulator (ids equal, ONNX bit-identical at `v128`) pass. The x64 container fails: ONNX bit-identical, but its greedy ids part from the desktop's at step 18 at the same `v128` tier. The emulator runs the same build and agrees with the desktop, so the suspect is termux-docker's older bionic libm (scalar `MathF.Exp` in the softmax tails at `v128`). Run 46966952888 (`d5fe130`, #1019) confirmed it: the containers' bionic rounds `expf` 1 ulp off glibc for 415 of 4096 inputs, and at x86 `v128` every softmax / SiLU value went through it. #1019 takes `exp` / `tanh` out of libm in the CPU kernels (docs/android.md "Fifth round"); that run's emulator did not start (no result). Run 46971192979 (`60b34a44`, after #1019, #1026) is green: the x64 container's 32 ids equal the desktop's at `v128`, arm64 container and emulator x86_64 equal as well, all ONNX outputs bit-identical (docs/android.md "Sixth round"). | Android done; the other workflows on one commit |
| 4 | The Metal GPU suite is green on the Mac mini. | 4 `ChunkedSsdTests` and 2 `GraphLogMelSpectrogramTests` miss their tolerance by 5-20 %. These are numeric-bound problems, not wrong results. | #956 (= #783), #973 |
| 5 | A release-candidate benchmark on the Mac mini: the #683 / §297 procedure against llama.cpp b12774, plus Whisper against transcribe.cpp, on the candidate commit. The 0.6 notes then quote one consistent table instead of numbers spread over §297-§326. | Run on `71b33221` (2026-12-04, [benchmarks/976.md](benchmarks/976.md)): prefill 1.13-1.29x llama.cpp's tensor API, decode at depth 0.99-1.10x, 8 chats 1.13x llama-server, Whisper 0.84-0.85x transcribe.cpp's time; no regression against §297-§327. Metal paragraph of the notes drafted in [release-notes/v0.6.md](release-notes/v0.6.md). Suites: Metal.Tests 172 / 0 failed; Vulkan.Tests on Metal 3,622, **1 failed**: `NormSplitCopyTests.WideLayerNormThenMatMuls(t: 9, Strict)` gives zeros since #1318 (#1384). Gate passes once #1384 is fixed. | #976 |

Gates 2, 4 and 5 are swarm work. Gate 1 was decided by the humans on 2026-12-02: 0.5 is skipped as 0.4 was, 0.6 is cut directly and
the baseline stays on 0.3.3.

## What 0.6 has that 0.5 does not

116 first-parent merges on `main` since the cut (`5993610a`, 2026-12-02 00:56 UTC). The release cadence so far: 0.2 on 11-17, 0.3 on
11-25, 0.4 on 11-29 and 0.5 on 12-02 (both cut, never published).

**Metal** (none of this is in `release/v0.5`). These are Apple M6 measurements against llama.cpp b12774 on the same GGUF files:

| Area | Issues | Now | llama.cpp |
|---|---|---|---|
| Prefill GEMM on Metal 4 tensor ops (M5 / M6) | #717, #909 | pp512 Qwen3-0.6B Q8_0 8.9-9.0k, Llama-3.1-8B Q4_K_M 688-765, Gemma 4 12B QAT 517-521 tok/s (§322) | 9.5-10.0k / 840-846 / 587-589 (0.82-0.95x) |
| Causal flash attention (`fm`, then on tensor ops) | #656, #854, #881 | Gemma 4 12B pp2048 466-467 tok/s, Qwen3-0.6B pp2048 6.67k (§315) | 564 / 7.57k (0.83x / 0.88x) |
| Single-stream decode | #683, #816, #904 | 0.90-1.03x (§297) | parity |
| Batched decode (3-16 rows, serving) | #800, #825, #907, #920, #921 | 8 Llama-3.1-8B chats 123 completion tok/s, 12 Qwen3-0.6B chats 803 (§314, §320) | llama-server 113-118 (ahead) |
| Simdgroup GEMM for M1-M4 | #788, #914, #915 | CI M1 VM pp512 ~1815 vs ~1387 before #915; real M1-M4 hardware unmeasured | — |
| Whisper large-v3-turbo | #939 | 30 s clip 0.84 s (Q8_0) (§326) | transcribe.cpp 0.96 s (ahead) |
| Memory: weights held once | #940 | speech models no longer hold mapped plus copied weights | — |
| Loads: per-segment archives, prefault, fragmentation warning | #683, #932, #938, #946 | Qwen3-0.6B process start 68-210 s → 1.3 s; files read at disk speed | — |

**Models and features** (CHANGELOG "0.6 (in development)"): speech to speech (Moshi, Studio *Converse*), Kyutai STT, Canary GGUF,
streaming input for speech recognition, Qwen2.5-Omni thinker with audio, MiniCPM-o audio chat, CogVideoX I2V / 1.5, Mochi 1, Hunyuan3D-2mv / 2.1,
Mask2Former instance / panoptic and ResNet backbones, PaddleOCR server detector and PP-OCRv6 recognizers, MusicGen melody, EnCodec 48 kHz,
CLAP fusion, Pocket TTS GGUF, Mistral Large 4 from HF and DSpark drafters, Studio ControlNet and PDF page search, the C API distribution
per RID and Android builds.

## Known gaps that do not block 0.6

Put these in the 0.6 release notes' "Known limitations":

- **M1-M4 Macs are unmeasured on real hardware.** The simdgroup path (#788 / #915) is only checked on GitHub's M1 VM, and the fleet has no
  M1-M4 Mac. The best source is the customer who reported the M1 Pro numbers of #656: ask them to run the release candidate (human
  action). Until then, the notes should say "measured on M6; M1-M4 run the simdgroup path".
- ~~**Long-prompt prefill on M5 / M6** is 0.83-0.88x of llama.cpp at 2048 tokens, because attention trails `fa_tensor` (#910, #913).~~
  Resolved on the release candidate: pp2048 1.13-1.29x of llama.cpp's tensor API (#976, [benchmarks/976.md](benchmarks/976.md)).
- **Precompiled metallibs** are unmeasured: the Mac mini has no Xcode / Metal toolchain (#735, needs a human to install Xcode).
- **Studio.app is unsigned and not notarized**. This needs an Apple Developer ID (docs/macos.md "Signing and notarization", human). It is
  unchanged from 0.5.
- **MoltenVK** keeps failing kernel tests (#967, #827, #843). MoltenVK has been opt-in since 0.5, so Metal users are unaffected.
- The remaining Metal 8x8 kernels (MoE GEMM, conv, bmm) still run on simdgroup matrices, not tensor ops (#855, #892).

## Not worth waiting for

The next performance steps (#908, #934, #936, #949, #910) are each a few percent. The HTTP / C API / Studio live transcription layers
(#958, #959, #960) are new surface that can go into 0.7. The model follow-ups and GPU re-checks on NVIDIA are routine and continuous. A
short release cycle (2-4 days, as from 0.2 to 0.5) gets these to users sooner than holding 0.6 for them.
