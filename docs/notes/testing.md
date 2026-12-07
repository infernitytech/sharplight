# Test assets and GPU test setup

Agent notes moved from CLAUDE.md (#1065). Tiny test-model artifacts, popularity sweeps (ModelSweep / ParitySweep), device selection in GPU tests, Vulkan.Tests memory. The test policy and the basics are in CLAUDE.md; asset layout in docs/handoff/README.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Tiny sparse-indexer / Kimi K3 / CogVLM test models (#268): artifact `models/tiny-sparse-indexer-cases.tar.gz` (extract into `~/models`):
  `hf/` + `gguf/` of minimax-m3, glm5-next, deepseek-v32, glm-moe-dsa (dense and `-sparse`), hy-v4(-sparse), kimi-k3(-f32), kimi-k31(-shared)-f32,
  cogvlm (+ mmproj). Regeneration commands and the recovered indexer seeds are in docs/model-support.md section 8.3.
  Their GPU cases pass on an RTX 4090 (#299; which suite on Vulkan / CUDA: section 8.3), so a failure there is a regression.

- Tiny Evo 1 / StripedHyena model (#1849): artifact `models/tiny-random-evo-issue-1849.tar.gz` (extract into `~/models/hf` with `-x`), from
  `tests/Sharplight.Embeddings.Tests/Fixtures/make_evo_reference.py --make-tiny` (seed 0; the fixture `evo-tiny-random-evo.json` belongs to this
  exact file — regenerate both together). Used by EvoReferenceTests and the recurrent-form suites (RecurrentRollbackTests, StepStateSnapshotTests,
  PrefixCacheParityTests) as the `ModalScan` case.

- Tiny Evo 2 / StripedHyena 2 model (#1850): artifact `models/tiny-random-evo2-issue-1850.tar.gz` (vortex `.pt` + evo2 YAML; extract into
  `~/models/hf` with `-x`), from `Fixtures/make_evo2_reference.py --make-tiny` (seed 0; regenerate it together with `evo-tiny-random-evo2.json`).
  Used by EvoReferenceTests and the recurrent-form suites as the HCS / HCM (`CausalConv1d` 7- / 128-tap) case.

- Tiny Stable Audio models (#1538): artifacts `models/tiny-random-stable-audio-issue-1538.tar.gz` and `models/tiny-random-stable-audio-3-issue-1538.tar.gz`
  (extract into `~/models/audio-models` with `-x`). The generators (`tools/make-tiny-stable-audio*.py`) draw random weights that differ per torch version, so
  never compare generated audio against in-source hashes: `SeedCompatibilityTests` rebuilds the 32-bit seeds' noise streams instead. Regenerating
  `-3` needs the gated `google/t5gemma-b-b-ul2` tokenizer (or `--tokenizer <local folder>`).

- Popularity sweeps (#24, docs/model-support.md sections 17, 19-21, 23, 33): rank with the Hub API, check with `bench/ModelSweep`
  (`HF_PYTHON=<python with transformers>` for the HF tokenizer check, `SWEEP_IDS=1` prints ids), compare with `bench/ParitySweep`
  + `tools/parity/`; verified models go into catalog/verified-models.json (`tools/catalog/Sharplight.CatalogTool resolve`, `docs`).
  ModelSweep fetches the small files of every folder holding a safetensors file, so composite models (a TTS codec in `audio_tokenizer/`) build
  their companion and report `ok <arch> (<kind>)`; a composite adapter's `ICompositeModelAdapter.DescribeMissingSources` gives the loader's error
  when the companion is missing (#194). OmniVoice fine-tunes without `audio_tokenizer/` take k2-fsa/OmniVoice's from the HF cache or the
  catalog companion; `SHARPLIGHT_OMNIVOICE` / `SHARPLIGHT_OMNIVOICE_REF` point `OmniVoiceTests` at another checkpoint and its references.

- GPU tests: `SHARPLIGHT_VK_DEVICES=<i>[,<j>]` restricts the Vulkan provider to those device indices — set it to the
  GPU(s) assigned to your session on multi-GPU machines.
  Without it the bench tools (`bench/Shared/BenchDevices.cs`, device printed on stderr) and tests take discrete GPUs first (#404).
  Vulkan on llvmpipe reports `DeviceKind.Cpu`, though it runs segments as device submissions: code that needs "is the native CPU
  provider" must not test `Info.Kind` (the planner asks `IComputeDevice.PublishesCountsAtSegmentEnd`, tests the provider name; #373).
  llvmpipe (8-lane subgroups, no compute-unit count) also stands in for RADV iGPUs (64 lanes) on machines without one: neither gets the
  32-lane flash attention kernels, so lowering paths of such devices show up there (#885: `VerificationRowInvarianceTests` with
  `SHARPLIGHT_VK_DEVICES=<llvmpipe index>`, about 10 minutes for the Qwen3-0.6B cases).

- One GPU test at a time (#1286): xunit runs several test classes at once (Speech at the default of one per core, Vision at 4), and every GPU
  test loads its model onto the same device. On a 24 GB card the models of the parallel GPU tests ran out of room ("Model does not fit ...
  no room") for cases that pass alone. Device memory traced after every test fell back to 0, so it was not a leak. `tests/Shared/GpuTestGateAttribute.cs`
  (`[assembly: GpuTestGate]`, linked by Speech and Vision) holds the GPU for one test from its first call to the suite's GPU accessor
  (`SpeechEnvironment.Device("vulkan")`, `Env.Vulkan()`) until the test ends, while CPU tests keep running in parallel. Another suite with
  the same symptom links the file, applies the attribute and calls `GpuTestGateAttribute.Enter()` in its GPU accessor. Don't open the GPU
  around the accessor. Models cached across tests (class fixtures, static caches) are outside the gate: keep them bounded (#1285's
  `LoadedModels`). `SHARPLIGHT_LIMIT_DEVICE_MEMORY=21800M` reproduces the RTX 4090's budget on a larger GPU.

- Sharplight.Vulkan.Tests in one process grows past 45-77 GB (#202, #430; `-maxThreads 4` hit a 45 GB cap, `-maxThreads 2` was at 65 GB after 10
  minutes): run it in batches of classes (`-list classes`, then `-class A -class B ...`; ten batches stay under 45 GB), each under a cap that
  protects the other agents: `systemd-run --user --scope -p MemoryMax=45G -p MemorySwapMax=0 dotnet <suite>.dll ...`.

- Child test runs in Sharplight.Vulkan.Tests (switches read once per process, `SHARPLIGHT_*_BF16` and the like) go through
  `ChildTestRun.Run(typeof(X), method, environment, total)`, never a hand-written `Process.Start` (#2161): a child that cannot open the
  device skips with `Failed: 0`, and the helper turns that into a failure with the child's reason ("No usable cuda device: ... out of
  memory (2)" when another process fills the GPU) instead of a later `FileNotFoundException` on the child's outputs. Skips for other reasons
  (a missing device feature) still pass the check: a parent that reads the child's outputs must expect only the cases the device runs.

## Models shared across test cases (#1285)

Test classes that reuse a loaded model across theory rows must not keep it in an unbounded static dictionary: a suite that runs
every model on a GPU then holds all of them (device buffers plus host copies) until it runs out of VRAM or is OOM-killed
(Embeddings.Tests under Vulkan: 49 GB RSS). `tests/Sharplight.Embeddings.Tests/LoadedModels.cs` is the pattern: an LRU of
2 models per device that disposes the evicted client and model and deletes the `.slm` package it converted. It relies on the
suite running one test at a time (CollectionPerAssembly). `tools/xunit-run.py` reports the RSS of the whole process tree
(the test host under `dotnet run` / a scope), not the wrapper's.

## Where a suite's device memory goes (#1289)

`SHARPLIGHT_TEST_MEMORY_TRACE=1` (stderr) or `=<file>` (appended) makes every test project that links `tests/Shared/TestGpu.cs` print,
after each test, the minutes since start, how many tests were running, the device memory the process holds (`UsedByUs`, the provider's own
allocation figure) and the device-wide usage of each device `TestGpu.Open` opened (`tests/Shared/DeviceMemoryTraceAttribute.cs`). Memory
that falls back to ~0 when few tests run is concurrency (several GPU tests at once on one device, as in Speech / Vision, #1286); memory
that climbs while one test runs at a time and never falls is a leak or a cache (Embeddings before #1285).
