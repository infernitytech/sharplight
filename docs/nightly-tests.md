# Nightly test runs and the per-issue test policy

Issue work runs only what its change can break (CLAUDE.md "Test policy", `tools/affected-tests.py`). The complete suites run once a
night per machine class with `tools/nightly/run.py`. A new failure becomes one board issue that names the failing test and the first bad
merge. This replaces the per-issue full runs, the reviewer's repeat runs and the "check on GPU X" follow-up issues (#1064).

## tools/affected-tests.py

```
python3 tools/affected-tests.py                    # worker: the branch + working tree against origin/main
python3 tools/affected-tests.py --head origin/issue-123   # reviewer: the pushed branch only
python3 tools/affected-tests.py --run              # run the printed commands, stop at the first failure
```

It works on any checkout it is run from, so sharplight-server uses it as `python3 ../sharplight/tools/affected-tests.py`. It reads the diff, maps each file to its project (nearest `.csproj`; the linked `tests/Shared/*.cs` to the projects that link it), and
walks the ProjectReference graph to the test projects. Then it applies these rules:

| change | build | tests |
|---|---|---|
| docs, `*.md`, CHANGELOG, `.github/`, `bench/results/` | none | none (CI checks workflows) |
| only `//` comments / blank lines in a source file | its project | none |
| a test file | its test project | the changed test methods (`-method`) if the diff lies inside them, else the class (`-class`) |
| a test helper (no `[Fact]` / `[Theory]`) | its test project | the test classes that use its type |
| a source file `Foo.cs` | the test projects that run its tests | test classes named `Foo*Tests` and, when at most 12 per suite, those using `Foo`; with none, the project's own suite whole if it takes ≤ 5 min and is not a GPU run |
| a shared layer: `Sharplight.Core/{Graph,Runtime,Tensors}/`, `Sharplight.Shaders` (not `Kernels/`) | + Core / Cpu / kernel suites | Core.Tests + Cpu.Tests whole, plus the GPU smoke filter (MatMul / Norm / Rope / Elementwise / FullAttention kernel classes) on one provider |
| GPU provider code (`Sharplight.{Vulkan,Cuda*,Metal}`), a kernel (`.slang`, `.cu`, `.metal`) | the kernel suite | the classes that use the type / name the kernel, on that provider only (`SHARPLIGHT_TEST_PROVIDER`); the smoke filter if none |
| `Directory.Build.*`, `Directory.Packages.props`, `Sharplight.slnx`, `global.json`, `version.json` | `Sharplight.slnx` | the nightly run |
| `catalog/`, `design/`, `api/`, `docs/migration.md` | | the CI check commands for them |

Runs without a provider hide the GPUs (`VK_DRIVER_FILES=/nonexistent.json CUDA_VISIBLE_DEVICES=`), so the mixed suites run only their CPU cases.
A plan wider than 6 suites keeps only the changed projects' own suites, the changed test files' suites and the shared-layer / kernel
suites; the notes list what the nightly run covers instead. The estimate adds up measured full-suite times on fedora-ws
(`SUITE_MINUTES`), scaled by the share of a suite's test classes a filter selects.

GPU runs (#1356): a GPU suite never runs whole per issue, and the GPU runs of one plan stop at about 10 estimated minutes
(`--gpu-cap`). Changed test methods come first, then the classes of the changed projects' own suites and the kernel suite; the rest is
printed under "Left to the nightly GPU runs" (name that list in `complete_work`). A cheap suite that runs whole as a CPU fallback runs
CPU-only even when a GPU type's classes joined it. The worker runs the plan as printed; the reviewer runs none of it again (CLAUDE.md
"Test policy").

## tools/nightly/run.py

One run per machine class and night:

| class | where | what | CI already covers |
|---|---|---|---|
| `cpu` | fedora-ws (any machine with `~/models` provisioned) | every suite but Cuda.Tests CPU-only, with the ONNX conformance runner and the Vulkan / Metal code-generation tests | ci.yml runs the same suites on hosted runners without model assets, so the model cases skip there |
| `cuda` | an NVIDIA machine (fedora-ws GPU 1, fedora-blackwell) | kernel suite on CUDA, Cuda.Tests, the GPU cases of the model suites (`SHARPLIGHT_TEST_CUDA=1`) | ci.yml compiles the CUDA kernels to PTX only (no GPU) |
| `vulkan` | an NVIDIA machine | kernel suite and model suites on Vulkan | nothing (no GPU runner) |
| `metal` | the Mac mini | Metal.Tests, kernel suite and model suites on Metal | macos.yml: Metal unit tests and MoltenVK suites on hosted M1 VMs (weekly and on Metal / MoltenVK / Cpu pushes) |

Steps: worktree of its own at `$SHARPLIGHT_SCRATCH/nightly/<class>/src` on `origin/main` → build the class's test projects → each
suite through `tools/xunit-run.py` with a result XML → compare with `state.json` (the last commit each suite ran on, each test's status). A
test that fails now and passed before (or is new) is a new failure. For each one, the script binary-searches the first-parent merges
between that suite's last run and now, building the suite and running only the new failures (`-method`) per probe, at most
`--max-probes` 8. The result lands in `runs/<date>-<commit>/`: `report.md` (per-suite counts and minutes, new / still failing),
`new-failures.json` (one issue draft per new failure: title, body with the message, the first bad merge and its issue number, a
reproduce command) and the result XMLs. A test that already failed on the suite's first run has no baseline. It goes into the report
and is not filed.

Filing: with `SHARPLIGHT_NIGHTLY_FILE_ISSUE` set, the script runs that command once per draft: the title is the last argument and the
body arrives on stdin. Without it, an agent session files the drafts from `new-failures.json` with `create_issue`, priority high,
label `nightly` (for the GPU classes, `requires` = the class's capabilities). Each draft carries these fields (`priority`,
`labels`, `requires`), so the session passes them through as they are. `--upload` puts the run folder into the artifact store as
`nightly/<class>-<date>.tar.gz`.

Install on Linux (systemd user units, no root):

```
# a clone of its own, not an agent workspace. It fetches origin with the enrolled machine's token (agent sessions
# authenticate through GIT_CONFIG_* variables that a systemd unit doesn't have), kept in the clone's own .git/config:
T=$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.multiclaude/credentials.json')))['token'])")
H="http.<origin scheme://host:port>/.extraHeader"
git -c "$H=Authorization: Bearer $T" clone <origin> ~/sharplight-nightly/repo
git -C ~/sharplight-nightly/repo config "$H" "Authorization: Bearer $T" && chmod 600 ~/sharplight-nightly/repo/.git/config
mkdir -p ~/.config/sharplight ~/.config/systemd/user
cat > ~/.config/sharplight/nightly.env <<'ENV'
SHARPLIGHT_REPO=/home/<user>/sharplight-nightly/repo
SHARPLIGHT_SCRATCH=/home/<user>/scratch
PATH=/home/<user>/.local/share/dotnetup/dotnet:/home/<user>/.multiclaude/bin:/usr/local/bin:/usr/bin:/bin
DOTNET_ROOT=/home/<user>/.local/share/dotnetup/dotnet
# --upload runs `mgent artifact put` outside a session: it needs these two (credentials: the enrolled machine's)
MGENT_SERVER=<mgent server URL>
MGENT_PROJECT=sharplight
ENV
cp ~/sharplight-nightly/repo/tools/nightly/sharplight-nightly@.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now sharplight-nightly@cpu.timer
loginctl enable-linger "$USER"
```

Where it runs:

- **fedora-ws, `cpu`, daily at 02:00** (+ up to 15 min random delay), installed by #1078.
  - Clone: `~/sharplight-nightly/repo`. Scratch and state: `~/scratch/nightly/cpu` (btrfs). Each run uploads `nightly/cpu-<date>.tar.gz`.
  - `SHARPLIGHT_NIGHTLY_FILE_ISSUE` is unset (machines have no CLI for creating issues), so an agent files `new-failures.json`.
  - Logs: `journalctl --user -u sharplight-nightly@cpu`.

  First run (the baseline), main 1e969b0c7 on 2026-12-03: 79 min wall clock, about 4.5 min of it building 28 test projects, 21 GB peak RSS, beside a busy swarm.

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vision | 23.3 | Families | 7.3 | Speech | 2.5 |
  | Vulkan (code tests) | 20.5 | Embeddings | 4.2 | TimeSeries | 1.4 |
  | Studio | 11.1 | Serving | 1.1 | Metal (code tests) | 0.6 |
  | Import.HuggingFace | 0.5 | Distributed, Extensions.AI, Import.Onnx | 0.4 each | the other 14 | ≤ 0.2 each |

  - Its 8 failures (11 cases) are on the board: #1103 (StorageWriters / OpenCodeTool), #1008 (compatible-models table), #1097 (live Whisper latency under load), #1128 (FIEMAP on btrfs), #1070 (MiniCPM mmproj ×4), #1129 (Pixtral-12B CPU placement).
  - About 2,350 cases skip because their assets aren't in fedora-ws's `~/models` (#1130): all of `audio-models`, most tiny image-generation references, several TTS checkpoints. The GPU rows skip as well, by design (GPUs hidden).
  - The big suites (Families, Vision, Speech, ImageGeneration) run in a `MemoryMax=24G` scope, which the CPU device reports as its total memory: models larger than that don't place on the CPU, and the Pixtral-12B CPU case (23.1 GiB of BF16 weights) skips with the memory figures (#1129).
  - The FIEMAP test only runs where the scratch dir is a real filesystem: agent sessions use the tmpfs `/tmp`.

- **Mac-mini (M6, 16 GB), `metal`, daily board issue** (see below). Work folder `/tmp/sharplight/nightly/metal`, baseline
  `nightly/state/metal-Mac-mini.json`, each run uploads `nightly/metal-<date>.tar.gz`.

  First run (the baseline, #1241), main 9cc51c765 on 2026-12-03: 60 min wall clock, about 1.5 min of it building 13 test projects,
  beside two other agent sessions on the same Mac. 10,193 cases: 4,453 skipped, 20 failed (first run, so not filed by the script).

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vulkan (shared GPU tests on Metal) | 20.6 | Families | 1.4 | ImageGeneration | 1.0 |
  | TextToSpeech | 16.6 | Embeddings | 1.0 | Serving | 0.5 |
  | Vision | 13.6 | Metal | 0.4 | the other 4 | ≤ 0.1 each |
  | Speech | 2.5 | | | | |

  - Its 20 failures are on the board, grouped by cause: #1270 (12 cases: GLiNER bi-edge, tiny-random-GPTNeoX, Qwen3.5-0.8B and
    Qwen3-0.6B folders in the Mac's `~/models/hf` hold only tokenizers, and the tests gate on the folder), #1271 (5 cases: Mistral Large 4
    tiny fixtures from before #927 without `[IMG_BREAK]`, and a missing mmproj asserts instead of skipping), #1272
    (SpeechPackageTests.PrecompiledPackageLoadsWithStoredKernels builds a plain VulkanProvider on macOS), #1273 (OneFormer DiNAT-L asks
    Metal for a 57 GB activation arena).
  - Memory: everything else fits the 16 GB; the one case that doesn't is OneFormer DiNAT-L (#1273). Metal's 10 `GemmThroughput` cases are
    explicit benchmarks (Not Run).
  - Notable skips (assets not in the Mac's `~/models`): 353 + ~60 CUDA / Vulkan-only rows by design; `hf/quant` (250), almost all of
    AudioModels (140 of 145), GLiNER (64), GigaAM ×7, nemotron / parakeet / Voxtral / cohere / Qwen3-ASR speech checkpoints, encodec /
    stable-audio audio models, most TTS checkpoints (chatterbox, pocket-tts, Dia, omnivoice, VoxCPM2, qwen3-tts 1.7B), tiny SD 1.5 /
    LoRA / LyCORIS / ControlNet / qwen-image-edit references, tiny-random-qwen3.5-mtp, SmolLM2-135M gguf.

- **fedora-ws (RTX 4090, 24 GB, Ada), `vulkan`, daily board issue** (see below). The session's GPU only: `SHARPLIGHT_VK_DEVICES=<the
  Vulkan index of its CUDA_VISIBLE_DEVICES GPU>` (match `vulkaninfo --summary`'s deviceUUID to `nvidia-smi`'s; GPU 0 = Vulkan 0 here),
  because `CUDA_VISIBLE_DEVICES` doesn't hide GPUs from Vulkan. Work folder `$SHARPLIGHT_SCRATCH/nightly/vulkan` (`~/scratch`, not
  the tmpfs `/tmp`), baseline `nightly/state/vulkan-fedora-ws.json`, each run uploads `nightly/vulkan-<date>.tar.gz`.

  First run (the baseline, #1240), main 9cc51c765 on 2026-12-03: 136 min wall clock, about 2 min of it building 12 test projects,
  beside the cuda baseline (#1239) on GPU 1. 9,735 cases: 3,026 skipped, 8 failed, plus Embeddings.Tests OOM-killed (first run, so not
  filed by the script).

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vulkan | 60.6 | Families | 10.6 | TextToSpeech | 2.3 |
  | Vision | 27.8 | Embeddings (killed) | 5.1 | TimeSeries | 2.1 |
  | ImageGeneration | 18.6 | Speech | 5.0 | Import.Onnx | 1.2 |
  | Serving | 1.0 | Import.HuggingFace | 0.3 | AudioModels | 0.0 |

  - Its failures are on the board, grouped by cause: #1285 (Embeddings.Tests on Vulkan climbs to ~49 GB RSS / ~20 GB VRAM within a
    minute and is OOM-killed, also when run alone, so the suite has no baseline yet;
    fixed by #1285: the test classes' unbounded model caches became one LRU of 2 models per device, `LoadedModels.cs`; alone on the
    RTX PRO 6000 peak RSS 39 → 20.6 GB, VRAM 24.8 → 18.5 GB, 336 → 185 s), #1286 (device memory builds up within Speech /
    Vision: GigaAM-Multilingual-v2 ×3, Gemma4_26b gpu and tiny-random-gemma3-vl run out of VRAM in the suite but pass alone; parallel GPU
    tests, not a leak: since #1286 one GPU test runs at a time, `tests/Shared/GpuTestGateAttribute.cs`), #1287
    (PagedAttention ManySequencesLongContextsDecode f8e4m3_b32, deterministic), and the existing #1190 (FewRowSiblingProjections q8_0
    T=5 / T=8).
  - Notable skips: 353 CUDA-only rows by design, 109 benchmarks (`SHARPLIGHT_BENCH`), 27 Metal-only matvec_mma rows, and ~1,300 rows whose
    assets aren't in `~/models` (#1130: AudioModels 140 of 145, tiny image-generation / LoRA / ControlNet references, speech clips and
    checkpoints, TTS checkpoints).

GPU classes (`cuda`, `vulkan`, `metal`) run as **a daily board issue per class** (Q58 answer, #1111), not from a timer: the board hands
GPUs to agent sessions exclusively and around the clock, so a 02:00 timer would share its GPU with whatever session holds it (wrong
timings, OOMs, flaky failures), and outside a session there is no way to file issues. The session gets the GPU to itself, runs the
script and files the drafts with `create_issue`.

- **Templates:** `tools/nightly/board-issues.json` holds the three issues (title with `{date}`, body with the session's steps,
  `requires`, priority high, labels `nightly`, `tests`). The mgent server's scheduler creates one of each daily at 02:00 server time.
  The swarm claims them like any issue. Since they need special capabilities, the GPU machines take them before plain issues as soon as a
  GPU frees up, so a run starts between 02:00 and the end of the longest running GPU session.

  | class | `requires` | machines that take it |
  |---|---|---|
  | `cuda` | `gpu`, `cuda` | fedora-ws (RTX 4090), fedora-blackwell (RTX PRO 6000), 9031898e6dc8 (RTX 5090) |
  | `vulkan` | `gpu`, `nvidia` | the same three |
  | `metal` | `gpu`, `macos` | Mac-mini (M6) |

- **Session steps** (the issue body): `python3 tools/nightly/run.py --class <class> --upload --state-store`, then
  `create_issue` for each draft in the printed `new-failures.json` (each draft carries `title`, `body`, `priority`, `labels` and
  `requires`; skip tests that already have an open issue), `report.md` as a comment, no commits, `complete_work`.
- **GPU pinning (#1288):** the board hands the session its GPU through `CUDA_VISIBLE_DEVICES`, which Vulkan ignores (the tests
  default to the first discrete Vulkan device, `tests/Shared/TestGpu.cs`). For `cuda` and `vulkan`, when `SHARPLIGHT_VK_DEVICES` is
  unset and `CUDA_VISIBLE_DEVICES` lists GPUs, run.py maps each of them (index or `GPU-<uuid>`) to its Vulkan enumeration index by UUID
  (`nvidia-smi --query-gpu=index,uuid`, `vulkaninfo --summary` `deviceUUID`) and sets `SHARPLIGHT_VK_DEVICES` for every suite and
  bisect probe. The mapping is the first line of the output, run.log and report.md; "WARNING: Vulkan devices NOT pinned" means it
  failed (no vulkaninfo, unknown GPU): set `SHARPLIGHT_VK_DEVICES` by hand. A value set by the caller is kept. The pin is left out of
  the drafts' reproduce commands (another machine picks its own GPU).
- **Work folder:** `--workdir`, else `$SHARPLIGHT_SCRATCH/nightly/<class>` (`/tmp/sharplight/nightly/<class>`), holds the worktree, the
  builds and the runs. run.py warns (stderr, run.log, report.md) when it lies on a tmpfs; on fedora-ws `/tmp` is a small tmpfs, so
  the session sets `SHARPLIGHT_SCRATCH` to a disk-backed folder (the issue bodies say so).
- **Baseline per host:** `--state-store` keeps `state.json` in the artifact store as `nightly/state/<class>-<host>.json`. It is
  fetched before the run and put back after it, because an agent session's work folder (`$SHARPLIGHT_SCRATCH`, else `/tmp/sharplight`)
  may not survive until the class next lands on that host. The baseline is per host, not per class, because the GPUs differ (an
  sm_89-only failure such as #1230 must not flip between "new" and "fixed" as the issue moves between machines). A host's first run is
  its baseline: its failures go into the report and are not filed. A host that last ran several nights ago bisects over all the
  merges since then.
- **fedora-ws, `cuda`, RTX 4090 (24 GB, sm_89)**, first run (the baseline, #1239): main 695f0c10e on 2026-12-03, 224 min wall
  clock (222 min of it in the suites, the build of the 13 test projects about 2), from an agent session holding GPU 1 (`CUDA_VISIBLE_DEVICES=1`,
  `SHARPLIGHT_VK_DEVICES=1`, `SHARPLIGHT_SCRATCH` on disk, `--workdir ~/scratch/nightly/cuda`). Baseline: `nightly/state/cuda-fedora-ws.json`,
  run folder `nightly/cuda-2026-12-03.tar.gz`.

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Families | 50.6 | Speech | 16.4 | Onnx import | 7.1 |
  | Vulkan (provider cuda) | 44.2 | Embeddings | 9.0 | TimeSeries | 4.8 |
  | ImageGeneration | 43.9 | Cuda | 8.8 | TextToSpeech | 3.8 |
  | Vision | 29.6 | Serving | 3.0 | HuggingFace import, AudioModels | ≤ 0.8 each |

  - 10,227 cases, 33 failed (16 tests in report.md, which counts a theory once): 30 of them are one cause, #1289 (GPU memory
    accumulates over a suite: late in Embeddings, Speech and Vision every GPU case fails with "Model does not fit ... no room" or a
    cuMemAlloc OOM with the test process holding 23.2 of 24 GB; each passes on its own). Plus #1290 (AQLM codebook product not row
    invariant on CUDA at T=2) and #1190 (Vulkan.Tests `FewRowSiblingProjections(q8_0)`, already open; the suite runs its provider-neutral
    cases on CUDA).
  - Notable skips: most model cases whose assets aren't in `~/models` (#1130): AudioModels 140 of 145, TextToSpeech 327 of 359,
    ImageGeneration 605 of 766 (tiny LoRA / FLUX / SD references), Import.HuggingFace 281. Cuda.Tests: 12 sm_89 skips (no hand-written
    FP8 / FP4 GEMM with tensor copies below sm_90 / sm_120) and 3 for cuBLASLt not installed (`Sharplight.Cuda.Blas`). Vulkan.Tests: 97
    benchmarks (`SHARPLIGHT_BENCH`), 62 Vulkan-internal cases (provider is cuda). Families: 19 large models (`SHARPLIGHT_TEST_LARGE`).
- The `cpu` class stays on fedora-ws's systemd timer: it needs no GPU. Its drafts still wait for an agent to file them, because
  `SHARPLIGHT_NIGHTLY_FILE_ISSUE` is unset. Folding it into the daily issues (requires empty) is possible if that turns out simpler.

Try it without touching the real state: `--workdir <dir> --suites Sharplight.Core.Tests`, or `--dry-run` for the plan.
