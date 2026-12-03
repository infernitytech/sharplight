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
| a source file `Foo.cs` | the test projects that run its tests | test classes named `Foo*Tests` and, when at most 12 per suite, those using `Foo`; with none, the project's own suite whole if it takes ≤ 5 min |
| a shared layer: `Sharplight.Core/{Graph,Runtime,Tensors}/`, `Sharplight.Shaders` (not `Kernels/`) | + Core / Cpu / kernel suites | Core.Tests + Cpu.Tests whole, plus the GPU smoke filter (MatMul / Norm / Rope / Elementwise / FullAttention kernel classes) on one provider |
| GPU provider code (`Sharplight.{Vulkan,Cuda*,Metal}`), a kernel (`.slang`, `.cu`, `.metal`) | the kernel suite | the classes that use the type / name the kernel, on that provider only (`SHARPLIGHT_TEST_PROVIDER`); the smoke filter if none |
| `Directory.Build.*`, `Directory.Packages.props`, `Sharplight.slnx`, `global.json`, `version.json` | `Sharplight.slnx` | the nightly run |
| `catalog/`, `design/`, `api/`, `docs/migration.md` | | the CI check commands for them |

Runs without a provider hide the GPUs (`VK_DRIVER_FILES=/nonexistent.json CUDA_VISIBLE_DEVICES=`), so the mixed suites run only their CPU cases.
A plan wider than 6 suites keeps only the changed projects' own suites, the changed test files' suites and the shared-layer / kernel
suites; the notes list what the nightly run covers instead. The estimate adds up measured full-suite times on fedora-ws
(`SUITE_MINUTES`), scaled by the share of a suite's test classes a filter selects.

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
label `nightly` (for the GPU classes, `requires` = the class's capabilities). `--upload` puts the run folder into the artifact store as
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
  - `SHARPLIGHT_NIGHTLY_FILE_ISSUE` is unset (Q58 open), so an agent files `new-failures.json`.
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

GPU classes need the GPU to themselves while they run. The board hands GPUs to agent sessions exclusively, so pin the class's GPU with
`CUDA_VISIBLE_DEVICES` / `SHARPLIGHT_TEST_DEVICE` in the env file. Run it only where the runner leaves that GPU alone at night (fewer
runner slots), or as a board issue with `requires gpu` whose session runs `tools/nightly/run.py --class cuda` and files the drafts.
On macOS use a launchd agent with the same command (`StartCalendarInterval` hour 2).

Try it without touching the real state: `--workdir <dir> --suites Sharplight.Core.Tests`, or `--dry-run` for the plan.
