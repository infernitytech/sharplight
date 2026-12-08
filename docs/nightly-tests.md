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

It works on any checkout it is run from, so sharplight-server uses it as `python3 ../sharplight/tools/affected-tests.py`. It reads the diff, maps each file to its project (nearest `.csproj`; a linked `tests/Shared/*.cs` to the test projects that link it, a linked `bench/Shared/*.cs` to the bench tools that link it, which are built only), and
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
`--max-probes` 8. The first probe runs the new failures alone at the night's own commit (#1637): a test that passes there failed only in
the full run (memory pressure on the host, an interaction between tests) and is not bisected — before #1637 the bad end was assumed
to fail, so a bisect whose probes all passed blamed the newest merge (the OOM night of 2026-12-05 on fedora-ws filed ~25
"fails on main since f87183507" issues for a merge that touched only CUDA kernels). Those tests become **one** draft per suite and
night, priority medium: "N tests of <suite> failed only in the full run on <host> (pass in isolation at <commit>)", with the distinct
messages and their counts, the suites of the run without results, and "memory pressure" when the messages are out-of-memory errors
(`InsufficientMemoryException`, "has no room") or a suite was killed (exit 137). They are not recorded as failing in `state.json`, so a
failure the next night is probed again. A probe without a result XML counts as unknown (like an unbuildable commit), not as a pass.
A probe counts as good only when the test passes there (#2168): the cases of the test that failed at the night's commit must pass, or the
test must not exist yet. A skip ("No cuda device"), a case that did not run, a resource failure (GPU placement / device OOM, host OOM,
device unavailable) or a failure with another exception type than the night's is **inconclusive**: a skip or a resource failure is probed
once more (after the GPU wait), then the search takes the nearest other commit of the range, and a range it cannot narrow is drafted as
"first bad merge unknown: between X and Y, inconclusive probes (X: GPU OOM, ...)" instead of naming a merge. The good end (the suite's
last night) is only assumed to pass — a skipped case leaves no failure in the full run either — so it is probed when the search ends next
to it; a test that fails there too gets "fails at the good end as well". A test that does not exist at the good end (`git grep` of its
class and method in `tests/<suite>`, no build) is searched only from the first commit that has it; failing there, it is drafted as
"fails on main since it was added in #N" (no regression to bisect). #2162 (9031898e6dc8, 2026-12-07) blamed 61a1e04ba for
ProteinStructureReferenceTests.MatchesTransformers(hf, vulkan) because its "good" probes had failed with a `DeviceOutOfMemoryException`
(BatchBench held the GPU) and an `InsufficientMemoryException` and been skipped for "No cuda device"; the test (#1851) had failed with
the same assertion since its first night.

Shared GPU (#1686): the GPU classes on NVIDIA record the night's GPU occupancy (`tools/nightly/gpu_occupancy.py`) before and every 30 s
during each suite and each probe: `nvidia-smi` used / total memory and the compute apps on the run's GPUs (those in
`CUDA_VISIBLE_DEVICES`, else all) outside the run's own process tree ("foreign"); in the sample before a suite or probe, used memory no
compute app accounts for (a Vulkan client nvidia-smi lists as a graphics app) counts as foreign too. report.md gets a GPU column (used
before / total, foreign peak) and a list per suite and probe with the largest foreign processes; a regular draft names its suite's
occupancy. The placement planner sizes models against *free* VRAM, so a test failing with a GPU placement OOM
(`InsufficientMemoryException`, "Model does not fit", "has no room", `DeviceOutOfMemoryException` / Vulkan / CUDA out-of-device-memory) while foreign processes held more
than `--foreign-vram-percent` (10; `SHARPLIGHT_NIGHTLY_FOREIGN_VRAM_PERCENT`) of the GPU says nothing about the merges: when its probe
at the night's commit fails that way, it is not bisected and joins the suite's memory-pressure draft ("N tests of <suite> failed with
GPU placement OOMs on a shared GPU on <host> (other processes held P % of VRAM)", search `<suite> on a shared GPU`; mixed with tests
that passed alone it keeps the #1637 title), with the occupancy of the suite's run and probes, and is not recorded as failing. A
placement OOM of the full run on a shared GPU whose probe at head passed (#2159) joins that draft too: it is the same shared-GPU case, not
an interaction between tests (a test the probe reproduced keeps its bisect result). Such a
failure at a probe inside the range counts as unknown. A placement OOM at the night's commit on an idle GPU is a real regression and is
bisected as before; with `--no-bisect`, the full run's occupancy decides. Before each suite and probe the run waits for foreign
processes to drop under the threshold, at most `--gpu-wait` minutes per run in total (30; `SHARPLIGHT_NIGHTLY_GPU_WAIT`, 0 = never),
so the probe at the night's commit is the "retry when idle" where the GPU frees up in time. In a container the GPU's processes have
other PIDs than the run's, so its own processes would count as foreign: there the occupancy overstates (only the cuda class runs
there, see below).
The result lands in `runs/<date>-<commit>/`: `report.md` (per-suite counts and minutes, new / still failing),
`new-failures.json` (one issue draft per new failure: title, body with the message, the first bad merge and its issue number, a
reproduce command) and the result XMLs. A test that already failed on the suite's first run has no baseline. It goes into the report
and is not filed.

Filing: with `SHARPLIGHT_NIGHTLY_FILE_ISSUE` set, the script runs that command once per draft: the title is the last argument and the
body arrives on stdin. Machines have no command for creating issues, so normally `--upload` puts the drafts into the artifact store and
agent sessions file them (below, "Filing from the artifact store"). Each draft carries `priority` (high), `labels` (`nightly`) and
`requires` (the GPU class's capabilities), which the session passes through as they are. `--upload` stores, per run:

| artifact | what |
|---|---|
| `nightly/<class>-<date>-<host>.tar.gz` | the run folder (report.md, run.log, result XMLs, new-failures.json) |
| `nightly/new-failures/<date>-<class>-<host>.json` | the issue drafts, only when there are new failures |
| `nightly/state/<class>-<host>.json` | the baseline (`--state-store`) |
| `nightly/skipped/<date>-<classes>-<host>.txt` | a night when the GPU never got idle (when-idle.py) |

(Runs before #1360 stored `nightly/<class>-<date>.tar.gz`, without the host.) `SHARPLIGHT_NIGHTLY_STORE_DIR=<folder>` replaces the
store with a local folder for every nightly script (tests, dry runs).

## Starting when the GPU is idle: tools/nightly/when-idle.py (#1360)

The board hands GPUs to agent sessions around the clock, and the mgent server has no scheduler for daily issues (#1111's plan), so each
GPU machine starts its classes from a timer of its own, through `tools/nightly/when-idle.py --class <classes>`:

1. **Start window 01:00-07:00** local time (`--window`, `SHARPLIGHT_NIGHTLY_WINDOW`); once a night (a `started-<date>-<classes>`
   marker in `$SHARPLIGHT_SCRATCH/nightly`). A run that started goes on past 07:00.
2. **Idle rule**, polled every 30 s, the GPU idle for 5 minutes in a row (`--idle-minutes`):
   - NVIDIA: `nvidia-smi --query-compute-apps` lists no process on the GPU(s) in `CUDA_VISIBLE_DEVICES` (all GPUs when unset). A
     failing nvidia-smi counts as busy. On a workstation the desktop's compositor and a browser's GPU process are compute apps all
     the time: `SHARPLIGHT_NIGHTLY_IGNORE_APPS` (a regex, `re.search` on nvidia-smi's `process_name`) lists processes that never
     count as busy (#1365; fedora-blackwell: `^/usr/bin/(kwin_wayland|Xwayland|plasmashell)$|chrome.*--type=gpu-process`).
   - Mac: no test process runs (`pgrep -fl 'Tests|testhost'`, then only processes whose executable is an xunit apphost
     `Sharplight.<X>.Tests` or testhost, or `dotnet` running one: `dotnet run --project tests/Sharplight.<X>.Tests`, `dotnet <X>.Tests.dll`,
     `dotnet test`; agent sessions (`claude -p <prompt>`) and shells carry test names in their command lines, #1366) and the
     AGXAccelerator's `"Device Utilization %"` in `ioreg -r -c AGXAccelerator` is at most 5.
   - cpu class: no wait.
   Polling for the whole window is what "between sessions" means: any 5-minute gap between two GPU sessions starts the run.
3. **No idle GPU before 07:00:** the night is skipped and logged (`when-idle.log`, `nightly/skipped/...` in the store).
4. **Run:** `git pull --ff-only` of the clone (a clone installed from an issue branch switches to `main` once main contains it), then
   per class `nice -n 10 python3 tools/nightly/run.py --class <c> --upload --state-store`, in turn (`--class cuda,vulkan`, or
   `cuda:vulkan` as a systemd instance name). Memory cap: `--memory-max-gb` / `SHARPLIGHT_NIGHTLY_MEMORY_MAX_GB` kills the run's process
   tree above that RSS (SIGTERM, then SIGKILL); the systemd unit adds `MemoryMax=48G`, and run.py runs the big suites in their own
   24 GB scopes.
5. **Sharing:** a session that claims the GPU during the run shares it. The nightly classes hold correctness tests only (benchmarks
   need `SHARPLIGHT_BENCH`, Metal's `GemmThroughput` cases are explicit), which tolerate that; an out-of-memory failure that passes
   alone is the likely cause when a run overlapped a session (see the run's log times against the board).

`--probe` prints the GPU state now (exit 0 idle, 1 busy); `--now` starts at once (waiting up to 6 h for an idle GPU) for a manual
baseline; `--dry-run` waits as configured and prints the run.py commands.

Install on Linux (systemd user units, no root):

```
# a clone of its own, not an agent workspace. It fetches origin with the enrolled machine's token (agent sessions
# authenticate through GIT_CONFIG_* variables that a systemd unit doesn't have), kept in the clone's own .git/config.
# The credentials file is ~/.mgent/credentials.json (~/.multiclaude/credentials.json on machines enrolled before the rename).
C=~/.mgent/credentials.json
T=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['token'])" $C)
S=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['server'].rstrip('/'))" $C)
H="http.$S/.extraHeader"
git -c "$H=Authorization: Bearer $T" clone "$S/git/sharplight.git" ~/sharplight-nightly/repo
git -C ~/sharplight-nightly/repo config "$H" "Authorization: Bearer $T" && chmod 600 ~/sharplight-nightly/repo/.git/config
mkdir -p ~/.config/sharplight ~/.config/systemd/user
cat > ~/.config/sharplight/nightly.env <<ENV
SHARPLIGHT_REPO=$HOME/sharplight-nightly/repo
SHARPLIGHT_SCRATCH=$HOME/scratch
PATH=<dir of the .NET 11 dotnet>:$HOME/.mgent/bin:/usr/local/bin:/usr/bin:/bin
DOTNET_ROOT=<dir of the .NET 11 dotnet>
# --upload runs `mgent artifact put` outside a session: it needs these two (credentials: the enrolled machine's)
MGENT_SERVER=$S
MGENT_PROJECT=sharplight
# GPU classes: the GPU to wait for and test on (Vulkan is pinned to the same one by UUID, #1288)
CUDA_VISIBLE_DEVICES=0
# optional: SHARPLIGHT_NIGHTLY_SUITE_TIMEOUT=<minutes per suite, default 90>, SHARPLIGHT_NIGHTLY_MEMORY_MAX_GB=<cap>
ENV
cp ~/sharplight-nightly/repo/tools/nightly/sharplight-nightly*.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now sharplight-nightly-gpu@cuda:vulkan.timer   # GPU classes: waits for the idle GPU
systemctl --user enable --now sharplight-nightly@cpu.timer               # cpu class: starts at 02:00, no GPU wait
loginctl enable-linger "$USER"
```

Without systemd (a container whose PID 1 is not systemd, e.g. 9031898e6dc8): the same clone and nightly.env, then
`tools/nightly/start-loop.sh cuda` starts `when-idle.py --loop` detached with a clean environment (no session variables), a pid file and
its output in `$SHARPLIGHT_SCRATCH/nightly/`. It does nothing when the loop already runs; run it again after the host restarts.

macOS (launchd): the same clone and `~/.config/sharplight/nightly.env` (PATH with dotnet and `~/.mgent/bin`, `MGENT_SERVER`,
`MGENT_PROJECT`, `SHARPLIGHT_NIGHTLY_MEMORY_MAX_GB=12`), then
`cp tools/nightly/com.sharplight.nightly.metal.plist ~/Library/LaunchAgents/ && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.sharplight.nightly.metal.plist`
(starts at 01:00; output in `/tmp/sharplight-nightly-metal.log`). Installed on the Mac mini by #1366; Mac specifics:

- The plist sources nightly.env with bash (`set -a; . nightly.env`), so quote values with spaces: dotnetup's .NET 11 is in
  `~/Library/Application Support/dotnetup/dotnet` (`PATH="<that>:...:/usr/bin:/bin:/usr/sbin:/sbin"`, `DOTNET_ROOT="<that>"`). The PATH
  needs `/usr/sbin` (ioreg) because nightly.env replaces launchd's default PATH. The Mac was enrolled before the rename: credentials in
  `~/.multiclaude/credentials.json`, `mgent` in `~/.multiclaude/bin`. `python3` is the system's 3.9 (`/usr/bin/python3`); the nightly
  scripts and their tests run on it.
- Check the setup without waiting for the night: `env -i HOME=$HOME /bin/bash -c 'set -a; . ~/.config/sharplight/nightly.env; set +a;
  python3 "$SHARPLIGHT_REPO/tools/nightly/when-idle.py" --class metal --dry-run --now --idle-minutes 0.1 --poll 2'` (the launchd
  environment: no session variables). `launchctl print gui/$(id -u)/com.sharplight.nightly.metal` shows the agent; it lives in the
  GUI domain, so it needs the logged-in user session the agent runner uses too (`gui/$(id -u)`); the Mac mini never sleeps (`pmset` sleep 0), so 01:00 is not missed.
- The probe on the M6 (macOS 27.2): `ioreg -r -d 1 -w 0 -c AGXAccelerator` has `"PerformanceStatistics" = {... "Device Utilization %"=N ...}`
  as #1360 assumed. A busy compute loop that waits for each command buffer reads 30-40 %, an idle GPU 0; the value falls to 0 within
  2 s after the work stops, and a single poll can catch a short spike of another process (the 5 minutes in a row filter those).
- Disk: the work folder is `~/scratch/nightly/metal` (`SHARPLIGHT_SCRATCH=~/scratch`; `nightly` doesn't match disk-guard's issue scratch
  pattern, so the guard never deletes the worktree). Its builds stay between runs; disk-guard (`tools/infra/disk-guard.sh`, #1048) counts
  `~/scratch/nightly` as a workspace root, so below 40 GB free it deletes the worktree's `bin/` / `obj/` older than a day when no process
  holds the folder.

## Filing from the artifact store: tools/nightly/file-pending.py (#1360)

Every agent session runs `python3 tools/nightly/file-pending.py` at its start (CLAUDE.md "Test policy"). It lists
`nightly/new-failures/` (one `mgent artifact ls`, well under a second when nothing is pending) and prints each draft file that has no
`.filed` marker: per draft the `list_issues` query (the test's `Class.Method`), `title`, `priority`, `labels`, `requires` and `body`.
It claims what it prints (`<file>.claimed`, 30 minutes), so sessions starting at the same time don't file the same drafts twice.

The session then, per draft: `list_issues` with the query; when an open issue already covers the test, no new issue (mention it
in a comment there if the draft adds a new first bad merge); else `create_issue` with the draft's fields as they are. Finally
`python3 tools/nightly/file-pending.py --mark <file> --issues <numbers, new or existing>` uploads `<file>.filed`
(`--note "..."` when nothing was filed, e.g. a flaky duplicate). `--list` shows every unfiled file without claiming, `--json` is
machine-readable. Tests of the nightly scripts (no GPU, no .NET, a folder as the store): `python3 tools/nightly/test_nightly.py`.

Triage hint (#1660 / #1664 / #1668 / #1670 / #1673 / #1676 / #1677 / #1678 / #1679): an `InsufficientMemoryException` "Model does not fit: needs
N GiB … no fallback device" for a model far smaller than the GPU (e.g. 15 GiB on fedora-blackwell's 96 GB) means the GPU was shared that
night (the placement planner sizes against free VRAM), not a regression of the blamed merge. Since #1686 the runner files those as one
"on a shared GPU" memory-pressure draft per suite instead of blaming a merge; such a draft (or an older per-test issue) needs no GPU
session unless its occupancy list shows the GPU idle (foreign peak under 10 %). For a per-test issue with a placement OOM, first read
"GPU during the suite" in its body / the GPU column of the run's report.md: a high foreign peak means close it as flaky after a look
at the merge's diff; a low one means rerun the reproduce command on an idle GPU. "needs 0.00 GiB, group 'input' (0.00 GiB) has no room"
(a tiny-random model, #1673) is the same: no free VRAM at all.
A `DeviceOutOfMemoryException` "out of memory allocating N MiB … ErrorOutOfDeviceMemory" whose heap line shows a budget far below the
card (#1680: "device-local 97887 MiB, budget 4432.1 MiB, process usage 2096.1 MiB") is the same — the budget is what other processes left.
Several tests of one suite failing with the same message in one night (#1676 / #1677 / #1678: three MoshiTests, Moshi 7B "needs 14.22 GiB") point the
same way; #1677 ran the whole MoshiTests class on an idle RTX 5090 (CUDA; Vulkan does not start there): 15 passed, 2 skipped, 17.6 GB peak VRAM.
Agent sessions share fedora-blackwell's GPU with the nightly (vLLM benchmarks take ~90 % of it); since #1686 the runner records that.
#2158 (9031898e6dc8, 2026-12-07, the first night the real video models ran there): BatchBench of an agent session held 14.4 / 19.3 GiB of
the RTX 5090's 31.8 GiB during ImageGeneration's suite and probe, so LTX-Video 0.9.5 (needs 17.74 GiB) and HunyuanVideo did not fit, and in the
probe neither did Wan 2.1 / 2.2 — the same shared-GPU case. The draft named only LTX because `results()` keyed failures by `type.method`
and a theory's last failed case overwrote the others; since #2158 the cases of a theory share one entry (all names, every case counted
in the report; the message is a case's non-OOM failure if there is one, so a shared-GPU OOM never hides a real failure of another case).
#2159 (9031898e6dc8, 2026-12-07): BatchBench held 27.7 of the RTX 5090's 31.8 GiB (87 %) during TextToSpeech's suite, so MiniCPM-o
Token2Wav, Moshi 7B and Qwen2.5-Omni 3B Token2Wav hit placement / cuMemAlloc OOMs; the probe at head (the GPU free again, 2.6 GiB peak) passed
all six. Until #2159 a passing probe always gave the "failed only in the full run" draft (pointing at leaks and test parallelism); now
such placement OOMs on a shared GPU file as "on a shared GPU".
#2160 (same night, same BatchBench at 27.7 / 31.8 GiB): Sharplight.Vision.Tests' MiniCPM-o audio chat (2 cases) and Pi0Fast GPU tests
(3; "group 'input'" / "group 'layers.N'" has no room) passed in the probe at head (0.7 GiB foreign) — the shared-GPU case again, filed before
#2159 merged; with #2159 such a night files them under "on a shared GPU".
#2161 (same night, BatchBench at 29.8 / 31.8 GiB, 94 %): 5 Vulkan.Tests parents (AttentionInputBf16Tests / DeltaOutputBf16Tests
`*OnlyPrefillStepsChange`) failed with `FileNotFoundException` on their child runs' output files. The child test processes could not create a
CUDA context ("No usable cuda device: CUDA cuDevicePrimaryCtxRetain failed: out of memory (2)"), so they skipped, still reported
`Failed: 0`, and the parents read files nobody wrote (reproduced on an RTX 4090 filled to 250 MiB free after the parent opened its device).
Since #2161 every Vulkan.Tests child run goes through `ChildTestRun.Run`, which fails the parent with the child's reason when the child
could not open the device, and `: out of memory (2)` (any CUDA driver call's out-of-memory text) counts as a placement OOM, so such a night
files under "on a shared GPU".
#1679 (Qwen3-TTS 1.7B VoiceDesign, "needs 0.24 GiB, group 'input' (0.00 GiB) has no room") passed CPU + Vulkan on an idle RTX 4090; on fedora-ws
its checkpoint came from ModelScope (`uvx modelscope download --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local_dir
~/models/tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign`) because Hugging Face answered "not found" for that repo on 2026-12-05.

Where it runs:

- **fedora-ws, `cpu`, daily at 02:00** (+ up to 15 min random delay), installed by #1078.
  - Clone: `~/sharplight-nightly/repo`. Scratch and state: `~/scratch/nightly/cpu` (btrfs). Each run uploads `nightly/cpu-<date>-<host>.tar.gz` and, with new failures, `nightly/new-failures/<date>-cpu-<host>.json` (#1360).
  - `SHARPLIGHT_NIGHTLY_FILE_ISSUE` is unset (machines have no CLI for creating issues): the drafts go to the store and agent sessions
    file them with `file-pending.py`. The installed unit pulls the clone before each run, so it picks this up without a reinstall.
  - Logs: `journalctl --user -u sharplight-nightly@cpu`.

  First run (the baseline), main 1e969b0c7 on 2026-12-03: 79 min wall clock, about 4.5 min of it building 28 test projects, 21 GB peak RSS, beside a busy swarm.

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vision | 23.3 | Families | 7.3 | Speech | 2.5 |
  | Vulkan (code tests) | 20.5 | Embeddings | 4.2 | TimeSeries | 1.4 |
  | Studio | 11.1 | Serving | 1.1 | Metal (code tests) | 0.6 |
  | Import.HuggingFace | 0.5 | Extensions.AI, Import.Onnx | 0.4 each | the other 14 | ≤ 0.2 each |

  - Its 8 failures (11 cases) are on the board: #1103 (StorageWriters / OpenCodeTool), #1008 (compatible-models table), #1097 (live Whisper latency under load), #1128 (FIEMAP on btrfs), #1070 (MiniCPM mmproj ×4), #1129 (Pixtral-12B CPU placement).
  - About 2,350 cases skip because their assets aren't in fedora-ws's `~/models` (#1130): all of `audio-models`, most tiny image-generation references, several TTS checkpoints. The GPU rows skip as well, by design (GPUs hidden).
  - The big suites (Families, Vision, Speech, ImageGeneration) run in a `MemoryMax=24G` scope, which the CPU device reports as its total memory: models larger than that don't place on the CPU, and the Pixtral-12B CPU case (23.1 GiB of BF16 weights) skips with the memory figures (#1129).
  - The FIEMAP test only runs where the scratch dir is a real filesystem: agent sessions use the tmpfs `/tmp`.

  **Provisioning `~/models` for the cpu class (#1130, 2026-12-04; follow-up #1539).** Took about 120 GB, mostly anonymous Hub
  downloads at ~11 MB/s: the stored HF token is expired, so set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`; `HF_HUB_DISABLE_XET=1` if xet
  stalls. Use `snapshot_download(..., local_dir=<~/models path>, allow_patterns=[...])`.
  Effect in CPU-only re-runs (GPUs hidden):

  | suite | before (pass / skip) | after (pass / fail / skip) |
  |---|---|---|
  | Audio | 6 / 37 | 43 / 0 / 0 |
  | AudioModels | 5 / 140 | 70 / 5 / 70 |
  | TextToSpeech | 50 / 337 | 175 / 0 / 232 |
  | ImageGeneration | 91 / 675 | 271 / 3 / 492 |
  | Speech | 115 / 442 (2 failed) | 254 / 1 / 312 |
  | Embeddings | 62 / 161 | 149 / 0 / 158 |
  | Families | 447 / 1297 | 544 / 0 / 1272 |
  | Import.HuggingFace | 304 / 276 | 439 / 0 / 205 |
  | Serving | 761 / 42 | 946 / 0 / 42 |
  | TimeSeries | 33 / 51 | 59 / 0 / 25 |

  Most of the remaining skips are Vulkan / CUDA / Metal rows, the gated repos and the checkpoints over ~8 GB.
  - Artifact store first: `mgent artifact ls models/`, then `tar tzf` before extracting, because the tarballs don't share one
    layout. Extract with `--skip-old-files`. The tiny image-generation sets (issue-18, 721, 765, 784, 841, 842), tiny speech / TTS sets
    (961, 1028, 1043, 930, 1042, 737, 739, 821), the audio references (`refs/audio-models-refs-issue-17` and 862-865, 732) and the tiny
    dspark / zaya1 / exl3 / quant sets all come from there.
  - Generators, run on CPU (`CUDA_VISIBLE_DEVICES=`) from `~/venvs/diffusers-cuda`, which needed `peft gguf torchvision` added:
    - `tools/make-tiny-{wan,chroma,krea2,qwen-image,qwen-image21,qwen-image-edit,ltx,mochi,hunyuan-video,lora,lycoris,cogvideox-extras}.py`
      take the real tokenizer / processor folders, downloaded alone (e.g. `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` `tokenizer/*`).
    - `make-tiny-stable-audio.py` needs a t5-base tokenizer saved with `model_max_length=512`.
    - `make-tiny-stable-audio-3.py` reads `--tokenizer <stable-audio-3-small-music-base>/t5gemma-b-b-ul2`, because the Google repo is gated.
    - Audio references: `tools/audio-reference/*.py`.
    - Moirai references: a `~/venvs/uni2ts` venv. moirai-moe-1.0-R-base takes about 2 h, and MoiraiTests runs 25-38 min.
  - Extra venvs that reference tools need: `~/venvs/{qwen3tts,chatterbox,xtts,f5tts,tts-voxcpm,uni2ts,quant}`. Run reference
    tools with `python -I` from `/`: a stray `/tmp/dis.py` shadows the stdlib.
  - `gguf/quant-test/qwen3-0.6b-*.gguf`: made with llama-quantize b11177 (`--pure --imatrix`). The IQ1_S / IQ1_M pair is chaotic in the
    calibration text, and the files behind the original fixture exist on no machine. #1539 re-baselined their fixture entries for a pair made
    from a pinned calibration (artifact `models/quant-test-iq1-issue-1539.tar.gz`, with `imatrix-iq1.gguf` and `calibration-iq1.txt`).
    Extracted on fedora-ws (#1650; `tar xzf <artifact> -C ~/models --skip-old-files`): both pass the CPU comparison. IQ1_M's CPU-vs-Vulkan
    step gets the loose 0.3 bound (#1659: token 220 0.24 CPU / 0.13 Vulkan; llama.cpp's own CPU / CUDA / Vulkan give 0.023 / 0.017 / 0.49,
    and its IQ1_M kernels match the CPU oracle at the model's shapes, so it is rounding chaos, not a kernel bug).
  - Audio suite: `libsharplight_audio.so` is built locally and named by `SHARPLIGHT_AUDIO_LIBRARY` in `~/.config/sharplight/nightly.env`:
    `ZIG=$(bash native/sharplight_audio/install-zig.sh /tmp/audio_zig | tail -1) SLA_OUT=/tmp/audio_native bash native/sharplight_audio/build.sh linux-x64`,
    then copy it to `~/models/native-audio/`.
  - Left out:
    - Gated: stable-audio-open-1.0, cohere-transcribe-03-2026, gemma-2/3, pocket-tts (#739).
    - Over ~8 GB: VibeVoice-ASR / 1.5B, Dia, CSM, orpheus, musicgen-medium / large, stable-audio-3-medium,
      ace-step15, ColPali / ColQwen, Wan 14B / FLUX-dev / SD3 real checkpoints. (Voxtral came in #1539.)
    - No generator: kokoro-ref, snac-ref, orpheus-ref.
    - No published references: Fun-CosyVoice3-0.5B (`cosyvoice3-ref`), so its checkpoint was not downloaded either.
  - Added in a second pass: Qwen2.5-Omni-3B (12 GB) with the #869 / #870 / #1028 references from `refs/qwen25-omni-3b-*`,
    rwkv-6-world-1b6 Q8_0 (`latestissue/rwkv-6-world-1b6-gguf`), raon1-mini-steer `reference_efforts.json` (#124 artifact),
    bge-reranker-v2-m3 (HF + `gpustack` Q8_0 GGUF), opensearch-neural-sparse-encoding-multilingual-v1 and gliner-multitask-v1.0. Their
    CPU cases pass (the five Qwen2.5-Omni classes: 43 passed, 8 GPU skips, 33 min in a 24 GB scope). The Embeddings references are in-repo fixtures, so for those suites the checkpoint alone is enough.
  - Third pass (#1539, 2026-12-05). Artifacts: extract each into `~/models` with `--skip-old-files`.
    - `models/tiny-quant-checkpoints-issue-1539.tar.gz` holds 54 `hf/quant/tiny/tiny-llama-*` folders, each with
      `sharplight-reference/`: ct-*, awq-gemm/gemv(-fast), bnb-*, gptq-*, mlx-*, hqq-*, quark-*, quanto-*, autoround-*, eetq-int8, bf16.
      - Made by `tests/Sharplight.Families.Tests/tools/mk_tiny_quantized{,_formats,_formats3}.py` and `hf_quant_reference_formats3.py` on CPU.
      - Venvs: `~/venvs/quant` (amd-quark, hqq, optimum-quanto, mlx-cpu), plus `~/venvs/quant-llmc` for llmcompressor 0.15 / auto-round 0.17.
      - awq-gemm / gemv needed the GPU.
    - `models/families-tiny-random-issue-1539.tar.gz` holds the Families generators' output:
      - gemma4-assistant (+ target), qwen3.5, glm-4.5, aion-instruct, bailing-moe-v2, bailing-hybrid / minimax GGUF names,
        qwen3.8-flash-next-sparse (seed 8 reproduces the case ids), inkling GGUF (converter from `unslothai/llama.cpp` `inkling1-b12533`).
      - GGUFs: gemma-embedding2 and t5encoder (transformers references), and llama-server b11177 references for the tiny embed GGUFs.
      - Withheld: the neo-bert / llama-embed / modern-bert references miss on the 40-token input (#1649).
      - `models/families-real-embed-issue-1539.tar.gz` holds ModernBERT-base, EuroBERT-210m and jina-embeddings-v2-small-en.
      - Not made: mpt, hunyuan-v1-moe and mistral4 GGUFs.
    - `models/tts-refs-issue-1539.tar.gz` holds `tts/omnivoice-ref` (venv `~/venvs/omnivoice`, omnivoice 0.2.1), `tts/f5tts-ref`
      (f5-tts 1.2.0) and `tts/voxcpm2-ref/{zero,clone,ultimate}` (voxcpm 2.0.3, `tts/VoxCPM2` checked against the Hub sha256).
      - `make_f5tts_reference.py` has to run from a copy without `tools/stubs/`, whose `datasets` stub shadows the real package.
      - Held in `~/scratch/i1539/held` until their issues are fixed: `f5tts-ref` (#1643: F5 doesn't load since #1089) and
        `voxcpm2-ref/clone` (#1644).
    - Hub downloads, checked against the Hub's sha256:
      - Studio: `vision/{depth-anything-v2-small, vit-base-patch16-224, detr-resnet-50, trocr-base-printed, rtdetr_r18vd,
        sam2.1-hiera-tiny}`, each with a `sharplight-sample.png`.
      - Speech: `hf/Voxtral-Mini-3B-2507`, `hf/Voxtral-Mini-4B-Realtime-2602` (HF-format weights, without `consolidated.safetensors`).
      - Import.Onnx: the survey and zoo models (`bench/onnx/download_models.py` names), with onnxruntime 1.32 CPU references from
        `bench/onnx/make_survey_refs.py`, `scripts/make_zoo_refs.py` and `make_zoo_synth.py` / `make_dynamic_synth.py`.
        - The ssd-12-int8 reference was held back until #1646 merged; made since with ORT 1.32 on fedora-ws (#1675), it passes on CPU and Vulkan.
        - The `.work/onnx_ref` scripts don't exist anymore, and deit-tiny is gated.
    - CPU-only re-runs (24 GB scope, pass / fail / skip):

      | suite or classes | result |
      |---|---|
      | Import.HuggingFace | 501 / 0 / 144 (was 439 / 0 / 205) |
      | Families | 605 / 3 / 1233 (was 544 / 0 / 1272); the 3 are the withheld #1649 references |
      | Import.Onnx | 187 / 1 / 127; the 1 is ssd-12-int8 (#1646) |
      | Studio | 1307 / 2 / 36; both failures are unrelated (#1647 flaky, the live feed's smallest model) |
      | Speech Voxtral classes | 28 / 0 / 26 (GPU rows) |
      | TextToSpeech OmniVoice / F5 / VoxCPM2 | 20 / 4 / 14; the 4 are #1643 / #1644 |

    - Peak RSS: TextToSpeech's three classes 43 GB (file-backed weight pages; the 24 GB scope held), Voxtral classes 19.4 GB,
      Families 12.3 GB, Studio 18.5 GB.
  - Downloads: `huggingface_hub` and single-stream curl stalled at well under 1 MB/s here. Parallel 16 MB range requests against
    `https://huggingface.co/<repo>/resolve/main/<file>`, 16 at a time with a retry on slow chunks, reached the line rate.
    - SD 1.5 single files: the Hub ran at 1-2 MB/s.
  - Memory: these suites now load multi-GB models. Peak RSS per test class on fedora-ws: MusicGenTests 20.8 GB, MoshiTests 22.5,
    Qwen3TtsGgufTests 18.0, MiniCpmoTtsTests 12.2. With the default parallelism a whole run passed 24 GB and the kernel OOM-killed
    it. So run.py has AudioModels and TextToSpeech in `BIG_SUITES` (24 GB scope) and in `SERIAL_SUITES` (`-maxThreads 1`).
    Speech joined `SERIAL_SUITES` after the 2026-12-05 night (#1633): with the default parallelism its classes peaked at 24.2 GB RSS
    on 2026-12-04 (passed in 3 min) and were OOM-killed in the scope the next night (exit 137 after 1:09, no result XML, the GigaAM
    loads failing with "has no room" at 24.0 GB first).
    The fedora-blackwell `vulkan` night at 5c6d6c03e (#1682: exit 137 after 2:05, peak 24.69 GB, no result XML) predates that change
    (f256a499a is not in 5c6d6c03e). Serial, on main 13405ca28 under the 24G scope on an RTX 4090 (Vulkan):
    635 tests, 0 failed, 73 skipped, 42 min, peak RSS 20.2 GB. Its Parakeet Vulkan OOMs ("out of memory allocating 16.0 MiB") were
    the shared GPU (#1686).
    Vision joined after the same night (#1634): 24.05 GB RSS on 2026-12-04 (passed, 29:45, about the summed test time: its CPU cases each
    use every core, so the parallel classes saved nothing), then OOM-killed after 11:43 at 24.02 GB on 2026-12-05 during MiniCpmVVisionTests.

- **Mac-mini (M6, 16 GB), `metal`** (a board issue for the first run, #1241; the `com.sharplight.nightly.metal` launchd agent since
  #1366, installed 2026-12-04, first timer night 2026-12-05). Clone `~/sharplight-nightly/repo`, work folder `~/scratch/nightly/metal`
  (the first run used `/tmp/sharplight/nightly/metal`), baseline `nightly/state/metal-Mac-mini.json`, each run uploads
  `nightly/metal-<date>-Mac-mini.tar.gz` and new failures as `nightly/new-failures/<date>-metal-Mac-mini.json`. Logs:
  `/tmp/sharplight-nightly-metal.log`, `~/scratch/nightly/when-idle.log`.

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

- **fedora-ws (RTX 4090, 24 GB, Ada), `vulkan`**, the first run from a board issue (#1240; since #1360 the vulkan class runs on fedora-blackwell). The session's GPU only: `SHARPLIGHT_VK_DEVICES=<the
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

- **fedora-blackwell (RTX PRO 6000 Max-Q, 96 GB, Blackwell), `vulkan`**, `sharplight-nightly-gpu@vulkan.timer` since #1365 (installed
  2026-12-04, first timer night 2026-12-05). Clone `~/sharplight-nightly/repo`, work folder `~/scratch/nightly/vulkan` (disk),
  `CUDA_VISIBLE_DEVICES=0` (run.py pins Vulkan 0 by UUID), baseline `nightly/state/vulkan-fedora-blackwell.json`, each run uploads
  `nightly/vulkan-<date>-fedora-blackwell.tar.gz`. A KDE desktop runs on the same GPU, so nightly.env sets
  `SHARPLIGHT_NIGHTLY_IGNORE_APPS` (kwin_wayland, Xwayland, plasmashell, Chrome's GPU process: compute apps all day). Logs:
  `journalctl --user -u sharplight-nightly-gpu@vulkan`, `~/scratch/nightly/when-idle.log`.

  First run (the baseline, #1365, a `systemd-run --user` unit with `--now`), main e2a7634e1 on 2026-12-04: 157 min wall clock after
  the 5 idle minutes, about 1.5 min of it building 12 test projects, inside the session that held the GPU (no other GPU work).
  9,914 cases: 2,896 skipped, 15 failed, plus ImageGeneration.Tests OOM-killed (first run, so only the broken suite was drafted).

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vision | 44.0 | TimeSeries | 10.6 | AudioModels | 4.7 |
  | Vulkan | 43.2 | Embeddings | 6.3 | Families | 4.6 |
  | Speech | 17.7 | Import.Onnx | 3.9 | ImageGeneration (killed) | 3.2 |
  | TextToSpeech | 16.3 | Serving | 1.1 | Import.HuggingFace | 0.2 |

  - Its failures are on the board, grouped by cause: #1413 (ImageGeneration.Tests OOM-killed after 3 min in its 24G scope, so the
    suite has no baseline yet), #1414 (7 Vision CPU cases of 45-62 GiB models, Llama 4 Scout ×3 and InternVL3-38B-BF16 / 78B ×2 each:
    the CPU device reports the 24G scope as its memory, as in #1129, so they should skip), #1415 (InternVL3-38B Q4_K_M CPU text drifted
    from its llama-mtmd-cli reference, ×2), #1416 (nemotron-3.5-asr-streaming FrameWindowing repeats a word, CPU and GPU; its live
    test noted on #1044), #1417 (Serving ChatSpeechConversation word start 0.500625 vs 0.5), and the existing #1287
    (PagedAttention f8e4m3_b32, same numbers as on the 4090) and #983 (parakeet-ultra encoder 1.72e-4). The draft's log excerpt quoted
    Vision's output instead of ImageGeneration's: #1418.
  - #1413: the ImageGeneration kill was `CogVideoXTests.TextToVideoMatchesDiffusers(2b, vulkan)` (fedora-ws has no CogVideoX-2b/5b
    references). With 77 GiB free on the RTX PRO 6000 the 720x480 VAE decode runs full frames (no spatial tiles), and
    `CausalDecoderStream` copied its ~5.4 GB of causal-conv caches into new host arrays three times per chunk: 29.5 GB peak anon.
    Reusing the cache arrays brought it to 13.4 GB (2b and 5b still pass), and the suite then ran in its 24G scope on the
    fix's commit: 766 cases, 0 failed, 507 skipped, 12.6 min, peak RSS 26.3 GB (mapped weights included).
  - Memory: TextToSpeech.Tests (not in a scope) peaked at 79 GB RSS (mapped weights included), Speech 30.5 GB, Vision 27.9 GB; the
    baseline unit had `MemoryMax=48G` like the timer's service, and nothing outside the 24G scopes was killed.
  - Notable skips: 353 CUDA-only rows by design, 116 benchmarks (`SHARPLIGHT_BENCH`), 36 Metal-only matvec_mma rows, 18
    `SHARPLIGHT_TEST_LARGE` rows, and rows whose assets aren't in fedora-blackwell's `~/models`: most TTS checkpoints (MiniCPM-o
    token2wav prompt cache, Qwen3-TTS 0.6B, Dia, omnivoice, VoxCPM2, VibeVoice, CosyVoice3, pocket-tts, chatterbox), VibeVoice-ASR,
    gliner-bi-edge, tiny-random qwen3.5-mtp / cohere2-moe / arwkv7 / kimi-k3 / paligemma-vl, stable-audio-3.

GPU classes ran as daily board issues until #1360 (#1111's plan needed a server scheduler that does not exist; the first baselines
above came from such sessions: #1239, #1240, #1241). Since #1360 they run from timers through when-idle.py (above):

| class | machine | timer | GPU wait | baseline |
|---|---|---|---|---|
| `cpu` | fedora-ws | `sharplight-nightly@cpu.timer`, 02:00 | none | `nightly/state/cpu-*` (work folder state until #1360) |
| `cuda` | 9031898e6dc8 (RTX 5090, container) | `start-loop.sh cuda` (no systemd), window 01:00-07:00 | nvidia, GPU 0 | `nightly/state/cuda-9031898e6dc8.json` |
| `vulkan` | fedora-blackwell (RTX PRO 6000) | `sharplight-nightly-gpu@vulkan.timer`, window 01:00-07:00 | nvidia | `nightly/state/vulkan-fedora-blackwell.json` |
| `metal` | Mac-mini (M6) | `com.sharplight.nightly.metal` launchd agent, window 01:00-07:00 | metal | `nightly/state/metal-Mac-mini.json` (from #1241) |

Vulkan does not initialize in the 9031898e6dc8 container (docs/notes/machines.md), hence vulkan on fedora-blackwell.
9031898e6dc8's nightly.env sets `SHARPLIGHT_NIGHTLY_SUITE_TIMEOUT=240` (run.py's per-suite limit, default 90 min): its first cuda run
(main 306aa170a, started 01:06 on 2026-12-04 by the loop, idle wait 5 min) stopped Sharplight.Vulkan.Tests on CUDA at 90 min with no
result XML (the CPU references are slower per thread on the EPYC than on fedora-ws's 7950X, where the suite took 44 min), so that
suite's baseline is the next night's run; the other suites' baseline is this run. A new host's first
run is its baseline (failures in report.md, not filed). The installs on fedora-blackwell and the Mac mini are follow-up issues of #1360
(they need a session on that machine); the table names what they set up.

- **GPU pinning (#1288):** the GPU comes through `CUDA_VISIBLE_DEVICES` (nightly.env, or an agent session's), which Vulkan ignores (the tests
  default to the first discrete Vulkan device, `tests/Shared/TestGpu.cs`). For `cuda` and `vulkan`, when `SHARPLIGHT_VK_DEVICES` is
  unset and `CUDA_VISIBLE_DEVICES` lists GPUs, run.py maps each of them (index or `GPU-<uuid>`) to its Vulkan enumeration index by UUID
  (`nvidia-smi --query-gpu=index,uuid`, `vulkaninfo --summary` `deviceUUID`) and sets `SHARPLIGHT_VK_DEVICES` for every suite and
  bisect probe. The mapping is the first line of the output, run.log and report.md; "WARNING: Vulkan devices NOT pinned" means it
  failed (no vulkaninfo, unknown GPU): set `SHARPLIGHT_VK_DEVICES` by hand. A value set by the caller is kept. The pin is left out of
  the drafts' reproduce commands (another machine picks its own GPU).
- **Work folder:** `--workdir`, else `$SHARPLIGHT_SCRATCH/nightly/<class>` (`/tmp/sharplight/nightly/<class>`), holds the worktree, the
  builds and the runs. run.py warns (stderr, run.log, report.md) when it lies on a tmpfs; on fedora-ws `/tmp` is a small tmpfs, so
  nightly.env sets `SHARPLIGHT_SCRATCH` to a disk-backed folder.
- **Baseline per host:** `--state-store` keeps `state.json` in the artifact store as `nightly/state/<class>-<host>.json`. It is
  fetched before the run and put back after it, so the baseline survives a lost or moved work folder (the first baselines came from
  agent sessions whose work folders did not last). The baseline is per host, not per class, because the GPUs differ (an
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
- **9031898e6dc8, `cuda`, RTX 5090 (32 GB, sm_120, container)**, first run (the baseline, #1377): main 306aa170a on 2026-12-04,
  started 01:06 UTC by `start-loop.sh cuda` (idle wait 5 min), uploaded 02:59: 113 min wall clock, about 3 min of it building the 13
  test projects. Baseline: `nightly/state/cuda-9031898e6dc8.json`, run folder `nightly/cuda-2026-12-04-9031898e6dc8.tar.gz`. Only 8
  of the 13 suites have a baseline from it:

  | suite | min | suite | min | suite | min |
  |---|---|---|---|---|---|
  | Vulkan (provider cuda) | 90.0, stopped | Import.Onnx | 1.9 | Import.HuggingFace | 0.1 |
  | Cuda | 10.7 | Serving | 1.5 | AudioModels, TimeSeries | 0.0 each |
  | TextToSpeech | 4.4 | Embeddings | 0.7 | Families, ImageGeneration, Speech, Vision | 0.0, did not start |

  - Vulkan.Tests hit run.py's 90-min per-suite limit (exit 124, no result XML; RSS climbing 2.2 → 13.4 GB, the CPU references are
    slower per thread on the EPYC than on the 7950X, 44 min there). The host's nightly.env now sets `SHARPLIGHT_NIGHTLY_SUITE_TIMEOUT=240`.
  - Families, ImageGeneration, Speech and Vision exited at once with "Failed to connect to bus: No medium found": run.py wraps the big
    suites in `systemd-run --user --scope` whenever the binary exists, and the container has no systemd user bus. report.md shows them
    as 0 tests and "New failures: 0" (#1380: probe the scope and fall back, and report suites without results). Their baseline is
    the first run after #1380.
  - 3,000 cases in the 8 suites, 1,274 skipped, 13 not run, 2 failed (report.md's first-run list, not filed by the script), now on the
    board: #1381 (Cuda.Tests `BatchedDecodeRowsTests.DependentKernelsReadEarlierOutputsCoherently`: `ld.global.nc` loads in two
    dependent-launch kernels; the PTX check compiles a fixed sm_120 profile and passed on fedora-ws at 695f0c10e) and #1382 (Serving.Tests
    `PrefixCacheTests.ConcurrentPrompts_RecomputeASharedPrefix_WhenThatCostsLessThanWaitingAPass`, a timing race of the fake decoder:
    submits without pausing admission; passed in the cpu nightly at the same commit). None of #1289's out-of-memory failures: the
    suites where they showed on the 4090 (Speech, Vision; Embeddings passed here) did not run or ran with most assets missing.
  - Notable skips: assets not in this host's `~/models` (#1130): AudioModels 140 of 145, TextToSpeech 348 of 387, Embeddings 276 of
    305 (GLiNER, wikineural NER, Qwen3.5-0.8B), Import.HuggingFace 326, TimeSeries 77 of 94 (moirai), Serving's real-model cases.
    Cuda.Tests: 3 for cuBLASLt not installed (`Sharplight.Cuda.Blas`), 2 `NativeMmqMultiGemmMatchesItsMembers` rows (q6_k 200 rows,
    q8_0 160 rows: Blackwell takes the int8 MMA GEMM only for Q4_K / Q5_K / IQ4 / Q4Z), `StickyError_LosesTheGpuForTheProcess` not run.
    Vulkan.Tests: the Vulkan-internal cases skip (provider is cuda) before the timeout.
- The `cpu` class stays on fedora-ws's `sharplight-nightly@cpu.timer` (no GPU wait). Since #1360 its `--upload` stores the drafts,
  which agent sessions file with `file-pending.py` like the GPU classes'.

Try it without touching the real state: `--workdir <dir> --suites Sharplight.Core.Tests`, or `--dry-run` for the plan.
