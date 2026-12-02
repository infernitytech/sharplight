# Notes for Claude Code

Sharplight is an inference engine for LLMs, ONNX models and other model kinds (speech, image/video generation, vision,
audio, ...) in C# for .NET 11, with Vulkan, CUDA and CPU execution providers. Start with README.md and
docs/api-overview.md; docs/roadmap.md has the goals and open work, docs/model-support.md and docs/onnx-support.md the
model coverage, docs/studio.md the Studio app, docs/releasing.md the release process (Nerdbank.GitVersioning,
`release/vX.Y` branches).

Development runs through the MultiClaude board: one issue per branch `issue-<n>`, agent review, the server merges into
`main`. `docs/handoff/` is the pre-migration handoff (2026-11-15) of the earlier single-machine autonomous loop — its
workflow (memory restore via restore.sh, the `wip/*` queue, "push only when asked") no longer applies, but its
toolchain and model-asset notes are still accurate.

Branches: `main` is the unstable integration branch (`0.X-alpha`; its pushes publish the unstable Studio channel, the
prerelease NuGet feed (GitHub Packages; daily `0.X.0-alpha.<height>` on nuget.org, #1061), the verified catalog and the model feed); `release/vX.Y` carries each stable line. The old
`develop` branch was merged into `main` and retired (#47) — never target it.

## Test policy (#1064)

Machine time and GPU slots belong to new work, not to repeated runs. Complete suites run once a night per machine class
(docs/nightly-tests.md), so a single issue runs only what its change can break.

- **Start with `python3 tools/affected-tests.py`.** It reads the diff against origin/main (working tree included) and prints the build
  of the affected test projects (never `Sharplight.slnx`, unless a `Directory.*` file changed), the suites with `-class` / `-method`
  filters, the checks and a time estimate; `--run` runs them. Add the tests you wrote. Docs / CHANGELOG / comment-only changes need no tests.
- **Worker:** build the affected projects; run the affected tests and the new ones. A whole suite only when a shared layer changed
  (Core IR `Graph/`, `Runtime/`, `Tensors/`, the shader compiler and lowering in `Sharplight.Shaders`): then Core.Tests + Cpu.Tests whole
  and the GPU smoke filter, never every provider suite. GPU suites only when GPU code changed, and only on that provider
  (`SHARPLIGHT_TEST_PROVIDER`). In `complete_work`, list the commands you ran, the commit and the counts (passed / failed / skipped).
- **Reviewer:** read the diff and the worker's verification. Build, and run only the new or changed tests
  (`tools/affected-tests.py --head origin/issue-<n>` lists them). Run more only when the evidence is missing, doesn't match the
  diff or looks wrong. Never repeat a full suite the worker reported green on the same commit.
- **No follow-up issue just to re-run existing tests on another GPU or machine:** the nightly runs do that. File a hardware issue
  only for work the nightly can't do: a new reference, a benchmark, or a model the nightly machine doesn't have.
- Skipped tests are no evidence: a GPU case without a GPU, or a model case without its assets, skips. Say so instead of
  reporting it green.

## Build and test

- Requires the .NET 11 SDK (`net11.0`). On fedora-ws the SDK comes from dotnetup; non-interactive shells resolve
  `dotnet` to an SDK 10 install first, so run
  `eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)"` (or prepend
  `~/.local/share/dotnetup/dotnet` to PATH and set `DOTNET_ROOT` to it) before building. The eval itself exits
  nonzero (a harmless trailing `hash -d`), so don't chain it with `&&`.
- Build: the affected projects (`tools/affected-tests.py`, see "Test policy"); the whole solution is `dotnet build Sharplight.slnx -c Release`.
  Keep builds niced on shared machines (`nice -n 10`).
  The solution builds without compiler warnings (#852, #919): Directory.Build.props makes those kinds errors (ambiguous / unresolved crefs:
  write the overload's signature or the `M:` form; nullable CS860x: `!` where non-null is known). xUnit analyzer warnings remain (#1031).
  The bench tools (`bench/BatchBench`, `bench/SpecBench`, ...) are not in the solution: build them on their own
  (`dotnet build bench/BatchBench -c Release`) or they run stale engine DLLs.
- Tests are xunit v3 executables: `dotnet run --project tests/<Suite> -c Release --no-build` (or `dotnet test`).
  Memory (#430): run big suites in a scope, `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 dotnet <Suite>.dll`; a log without
  a summary line was killed (`journalctl -k`), and a pipe to `tail` hides the exit code. `Sharplight.Vulkan.Tests` runs serially
  (CollectionPerAssembly) whatever `-maxThreads` says. `tests/Shared/xunit.runner.json` (4 tests at once) is linked by the Vulkan, Cuda, Metal,
  Families and Vision suites; Families at 4 threads instead of 32: 32.4 -> 20.6 GB peak RSS, same time. Test weights: `tests/Shared/MemSource.cs`
  (pinned object heap; never pin with a GCHandle nobody frees).
- Scratch space (#1049): `SHARPLIGHT_SCRATCH` is the machine's scratch root (default `/tmp/sharplight`, `%TEMP%\sharplight` on Windows;
  point it at a disk-backed volume where `/tmp` is a small tmpfs, as on fedora-ws). Every test process compiles in `tests/Shared/TestScratch.cs`
  (Directory.Build.targets), which points its temp folder (`Path.GetTempPath()`, `Directory.CreateTempSubdirectory`, child processes) at
  `$SHARPLIGHT_SCRATCH/tests/<pid>` and deletes that at exit; the next test process deletes the folders of crashed ones. So in tests write
  temporary files under `Path.GetTempPath()` (never beside the test binaries or into `~/models`) and still delete large ones in `finally` /
  `Dispose`: the folder only goes away at the end of the run, and runs that leave more than `SHARPLIGHT_TEST_TEMP_REPORT_MB` (256) print their
  largest leftovers on stderr ("TestScratch: ... left N MB"). `SHARPLIGHT_TEST_KEEP_TEMP=1` keeps the folder. Bench scripts and agents put
  intermediates (converted packages, cut checkpoints, references, llama.cpp outputs) under `$SHARPLIGHT_SCRATCH/<issue or name>` too, not
  in ad-hoc `/tmp/<x>` folders. Before `complete_work`, delete your scratch outputs and, when large, your workspace's `bin/` / `obj/`;
  keep models in the shared `~/models` layout (download or extract there once) instead of private copies, and put results worth keeping
  in the artifact store. `tools/clean-scratch.sh [--days N] [--dry-run] [--bin-obj DIR]` deletes dead test folders, scratch entries older
  than N days (2) and old `sharplight-*` / `sl-*` / `tmp*.slm|gguf` leftovers in the temp folders; run it from cron / launchd on agent machines.
- Sharplight.Studio.Tests (#762): Avalonia's headless session runs one UI action at a time, so the window tests of all collections queue on one thread:
  a full run is ~5.5 min on the Mac mini with minutes of near-0 % CPU and no output (not a hang; `-longRunning 60` shows what is running).
  `HeadlessApp.RunAsync` fails an action after 180 s of its own run time (`SHARPLIGHT_STUDIO_UI_TIMEOUT_S`) and every later UI test at once.
  `HeadlessApp.WaitForAsync` gives up quietly after 40 render passes (4-20 s): assert the condition afterwards, a wait that never comes true wastes them.
- Studio *Settings > Coding tools* (#1003, `Services/CodingTools`, docs/studio.md): edits the real `~/.claude/settings.json`, `~/.codex/config.toml`,
  `~/.config/opencode/opencode.json` key by key and resets them from `coding-tools.json` (at exit / next start). Tests must build `CodingToolsService`
  on a temporary home (`TestServices.CodingTools` does); never `ForCurrentUser` in a test.
- Many suites need model assets under `~/models` (tiny-* test models, audio, whisper.cpp, sd, onnx) and skip without
  them; the layout table is in docs/handoff/README.md, tiny models are regenerable with `tools/make-tiny-*.py` /
  `tools/mk_tiny_*.py` / `tools/model-assets`. fedora-ws is provisioned (2026-11-26, issue #15): tiny hf/gguf models
  (including the tokenizer-source dirs the generators copy from — they skip the copy silently when the source dir is
  missing, leaving models without `tokenizer.json`), audio, whisper.cpp, sd (incl. full sd15-diffusers weights) and
  the onnx survey set, plus the small real checkpoints some suites load directly (distil-small.en,
  Qwen3-Embedding-0.6B, ERNIE-4.5-0.3B-PT, Llama-3.2-1B-Instruct); only the optional ~800 GB real-checkpoint parity
  models are absent (their tests skip). The stored HF token on fedora-ws is expired — set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
  when downloading public models there; `glslc` is at `~/.local/bin/glslc`. `$LLAMA_ROOT` (llama.cpp reference builds
  for the bench/ scripts) is `LLAMA_ROOT=~/.local/share/llama.cpp` with the b11177 `cuda12` and `vulkan` release builds (`LLAMA_CUDA_BUILD=cuda12`;
  the feed models are in `~/models/gguf/feed/`, #4 / benchmarks §137); a llama.cpp checkout at the pinned parity commit 8ca5a80 sits unbuilt in
  `~/scratch/llama.cpp`. On fedora-blackwell the b11177 release builds sit in `~/llama-ref/{cuda12,vulkan}/llama-b11177` (CUDA 12.8 build
  with its cudart libraries copied in; the CUDA 13.4 build needs a newer driver than 610.57; #97); run with `LD_LIBRARY_PATH` set to that folder.
- Tiny sparse-indexer / Kimi K3 / CogVLM test models (#268): artifact `models/tiny-sparse-indexer-cases.tar.gz` (extract into `~/models`):
  `hf/` + `gguf/` of minimax-m3, glm5-next, deepseek-v32, glm-moe-dsa (dense and `-sparse`), hy-v4(-sparse), kimi-k3(-f32), kimi-k31(-shared)-f32,
  cogvlm (+ mmproj). Regeneration commands and the recovered indexer seeds are in docs/model-support.md section 8.3.
  Their GPU cases pass on an RTX 4090 (#299; which suite on Vulkan / CUDA: section 8.3), so a failure there is a regression.
- NVIDIA Vulkan timings (#629, benchmarks §288): after ~3 s idle (a compile) the GPU is at P3 and the first ~0.2 s of steps run up to 1.7x slower; CUDA is not affected. `--bench` warms up
  for 1 s (`SHARPLIGHT_BENCH_WARMUP_MS`); other tools need enough warm-up. `SHARPLIGHT_BENCH_STEPS=1` prints the GPU time of every decode step.
- 68a2a82ba96a (RTX PRO 4500 container): `dotnet` is `~/.dotnet/dotnet` (not on PATH), the NVIDIA Vulkan ICD does not
  initialize, so GPU work runs on CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`, `bench/ParitySweep ... --cuda`, `SpecBench --provider cuda`; Vulkan suites skip).
  `LLAMA_ROOT=~/llama` holds the b11177 CUDA 12.8 release build with its cudart in `runtime.llama-b11177-cuda12` (#178; use
  `LLAMA_CUDA_BUILD=cuda12`; the CUDA 13.4 build needs a newer driver); Gemma 4 31B Q4_K_M is in `~/models/gguf/gemma-4-31B/`. ONNX GPU baselines (#70): `~/venvs/ort` has onnxruntime-gpu 1.32 + TensorRT 10.16 (`tensorrt-cu13-libs<11`); `source bench/onnx/env.sh` with `TRT_LIB=~/venvs/ort/lib/python3.12/site-packages/tensorrt_libs` for `ort-trt` (`bench/results/s213/trt.sh`). For the #24 sweep an upstream llama.cpp HEAD CUDA build was made with `cmake -B build -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` (`tools/parity/llama_reference.py` takes a
  `LLAMA_ROOT` folder holding `runtime.llama-<commit>-cuda13` → `build/bin`).
- Popularity sweeps (#24, docs/model-support.md sections 17, 19-21, 23, 33): rank with the Hub API, check with `bench/ModelSweep`
  (`HF_PYTHON=<python with transformers>` for the HF tokenizer check, `SWEEP_IDS=1` prints ids), compare with `bench/ParitySweep`
  + `tools/parity/`; verified models go into catalog/verified-models.json (`tools/catalog/Sharplight.CatalogTool resolve`, `docs`).
  ModelSweep fetches the small files of every folder holding a safetensors file, so composite models (a TTS codec in `audio_tokenizer/`) build
  their companion and report `ok <arch> (<kind>)`; a composite adapter's `ICompositeModelAdapter.DescribeMissingSources` gives the loader's error
  when the companion is missing (#194). OmniVoice fine-tunes without `audio_tokenizer/` take k2-fsa/OmniVoice's from the HF cache or the
  catalog companion; `SHARPLIGHT_OMNIVOICE` / `SHARPLIGHT_OMNIVOICE_REF` point `OmniVoiceTests` at another checkpoint and its references.
- Audio models beyond speech (#17, model-support section 16, `tests/Sharplight.AudioModels.Tests`): checkpoints in `~/models/audio-models/<name>`
  as downloaded from the Hub (`encodec_24khz`, `dac_44khz`, `mimi`, `clap-htsat-unfused` with its `pytorch_model.bin`, `musicgen-small`,
  `musicgen-medium` (`pytorch_model.bin`), `htdemucs` = KeighBee/demucs, `silero-vad/silero_vad_16k_op15.onnx` + `silero-vad/silero_vad` from
  the silero-vad wheel); references from `tools/audio-reference/reference_*.py` (venv with transformers, torch CPU, demucs, onnxruntime,
  silero-vad; `~/venvs/audioref` on fedora-blackwell) or the artifact `refs/audio-models-refs-issue-17.tar.gz` (extract into
  `~/models/audio-models`). `SHARPLIGHT_PARITY_REPORT=<file>` collects the measured numbers per provider.
  Demucs Hub layout (#863, `DemucsImporter`): `htdemucs_ft` / `htdemucs_6s` = adefossez/HTDemucs-ft / -6s as downloaded (bag yaml + `<sig>.safetensors`); a bag's
  models live under `models.{i}.` and run in one graph (`DemucsGraph`, `demucs.bag.weights`). Refs `reference_demucs.py htdemucs_ft htdemucs_6s` (synthetic music mix
  `demucs_mix_in.f32`, jfk alone leaves guitar / piano silent), artifact `refs/demucs-ft-6s-refs-issue-863.tar.gz` (into `~/models/audio-models/refs`).
  MusicGen large / stereo (#732): `musicgen-large` (sharded `pytorch_model-*.bin`), `musicgen-stereo-{small,medium}`; refs artifact
  `refs/musicgen-large-stereo-refs-issue-732.tar.gz`. Greedy MusicGen references flip at near-ties of the guided logits (stereo-small's default
  prompt: 4e-4 at frame 27); `reference_musicgen.py <model> "<prompt>"` writes `<model>_prompt.txt`, which `MusicGenTests` uses.
  CLAP fusion / larger_clap (#865): `clap-htsat-fused` (keeps both model.safetensors and pytorch_model.bin), `larger_clap_{general,music,music_and_speech}`
  (unfused) in `~/models/audio-models`; refs `reference_clap_fused.py` (deterministic crops: patches `np.random.choice` to the middle start of each third, which
  `AudioEmbedderClient.CropStarts` mirrors; a single input is always `is_longer` in transformers), artifact `refs/clap-fused-refs-issue-865.tar.gz`.
  EnCodec 48 kHz (#864): `encodec_48khz` in `~/models/audio-models` (fedora-blackwell); refs from `reference_encodec.py` (`encodec48_*`, a synthetic stereo
  clip whose last chunk is whole frames: transformers reflect-pads a partial chunk inside every conv, the client zero-pads it). Chunking / RMS scales /
  overlap-add live in `AudioCodecClient` (chunks stop at the one reaching the end: all whole but the last) (component config `chunkLength` / `chunkStride` / `normalize` / `channels`), the scales in `CodecCodes.Scales`.
  Artifact `refs/encodec48-refs-issue-864.tar.gz` (into `~/models/audio-models/refs`).
  MusicGen melody (#862): `musicgen-melody`, `musicgen-stereo-melody` (canonical `musicgen` + `musicgen.chroma.*`: conditioning rows prefilled into the step
  graphs' KV caches, host chroma `MelodyChroma`); refs artifact `refs/musicgen-melody-refs-issue-862.tar.gz`. The reference script prints the smallest guided
  top-2 margins: pick a prompt whose smallest is ≳ 7e-3 (CUDA flipped a 4e-3 one). torchaudio has no build for torch 2.15, so the script spells out the
  feature extractor's spectrogram with `torch.stft`.
- GigaAM-v4 (#195, model-support section 40): `GigaAmHfMapping` reads ai-sage's remote-code layout without running it → `conformer_asr` with
  `encoder.type` "zapformer" (`ZapformerEncoder`; `ConformerAsrAdapter` picks encoders through `ISpeechEncoderGraph`). Checkpoints in
  `~/models/hf/GigaAM-v4` (main = RNN-T) and `~/models/hf/GigaAM-v4-ctc` (the `ctc` branch); references
  `tests/Sharplight.Speech.Tests/tools/make_gigaam_fixtures.py` (fedora-ws venv `~/venvs/gigaam`). The Vulkan device of the speech tests
  sees every GPU regardless of `CUDA_VISIBLE_DEVICES`: without an assigned GPU, run with `VK_DRIVER_FILES=/nonexistent.json` so its cases skip;
  under memory pressure run the suites with `-parallel none` (otherwise CPU placement fails with "group 'input' has no room").
  On NVIDIA GPUs (#271) the f16 GEMMs' activations move the ctc revision's encoder by up to 3 % (ids / text exact, f32 products ≤ 1.1e-4).
  Kept by decision (#455): marking costs up to 45 % of the encoder pass and changes no CER; `MatrixPrecision.Full` gives ≤ 1e-4 on both providers.
  GigaAM-Multilingual-v2 (#270, section 40.1, `~/models/hf/GigaAM-Multilingual-v2`): the language is the encoder's `prompt` input (slot
  vector, `SpeechRecognitionOptions.Language`, mixes "ru-en"); fixture keys are `clip@language` (`make_gigaam_fixtures.py ... jfk.wav@en`).
  GigaAM-v3 (#279, section 41): the conformer checkpoints (`pytorch_model.bin`, `cfg.model.cfg`) map to `ConformerEncoder` with
  `encoder.subsampling.type` "conv1d" and `encoder.attention.position` "rotary" (`GigaAmHfMapping.Conformer.cs`); their stored window and
  filter bank are bf16-rounded, so the mapping rounds them too (`feature-extractor/window` attachment). Checkpoints `~/models/hf/GigaAM-v3-{e2e-rnnt,e2e-ctc,rnnt,ctc}`
  on 68a2a82ba96a and fedora-blackwell, references `tools/make_gigaam_v3_fixtures.py` (venv `~/venvs/gigaam` there; the remote code's import check needs a `pyannote` stub package).
  GPU checks (#278 CUDA, #489 Vulkan): every GigaAM checkpoint is token-exact; the default-precision GPU encoder bound is 5e-3 relative (5e-2 for v4-ctc),
  `GpuEncoderMatchesReferenceWithF32Products` (both classes) checks 1e-4 with `matrix_f16` disabled. `hf download --include config.json a b`
  skipped config.json there — fetch it with a separate `hf download <repo> config.json`.
- Whisper word timestamps / temperature fallback (#14, model-support section 13 "STT quality features"): `WordAlignment` ports openai-whisper's
  `timing.py` over the `align` graph (cross-attention scores of the alignment heads, fixed 1500 rows: only fixed-window pre-norm decoders get it).
  References `tests/Sharplight.Speech.Tests/tools/make_whisper_word_fixtures.py` (68a2a82ba96a venv `~/venvs/whisper`: torch CPU, transformers,
  openai-whisper; ~10 min per model on the CPU). Compare against transformers' tokens with openai's alignment on audio-padded features, not
  openai's own `transcribe` (other decoding rules, zero-padded log-mel).
- Frame recognizers on recordings over 30 s (#941, model-support section 13 "Recordings longer than a window"): `FrameWindowing` (quiet cuts,
  3 s context after each cut, next window starts at the cut, per-window features), words merged by start time in `FrameSpeechRecognizer.KeepWords`.
  Measure changes with `FrameWindowingTests.LongRecordingWer` (`SHARPLIGHT_LONG_SPEECH` = joined LibriSpeech chapters from
  `tests/Sharplight.Speech.Tests/tools/make_long_librispeech.py`; `_OUT` dumps the transcripts, `_FILES=n` takes the first n). parakeet-tdt-0.6b-v3
  skips whole sentences of windows that start mid-speech (transformers too): check a suspicious window against transformers' `ParakeetForTDT`
  (`~/venvs/audioref` on fedora-blackwell) before calling it an engine bug. fedora-blackwell has nemotron-3.5-asr-streaming-0.6b, parakeet-tdt-0.6b-v3
  and wav2vec2-base-960h in `~/models/hf`.
- Live transcription (#948, model-support section 13 "Live transcription"): `ISpeechRecognizer.TranscribeLiveAsync` is a default interface method
  (`LiveTranscription` re-decodes with local agreement, `LiveTranscriptionState` holds the logic; call it through the interface type), overridden by
  recognizers that stream natively (`MoshiSpeechRecognizer.LiveStream`; Voxtral Realtime: `CausalAudioSpeechRecognizer.Live.cs`, #1043, graphs
  `audio_encode_stem` / `audio_encode_stream` with per-layer K / V states, tiny model `tests/Sharplight.Speech.Tests/tools/make_tiny_voxtral_realtime.py` →
  `~/models/hf/tiny-random-voxtral-realtime`, artifact `models/tiny-random-voxtral-realtime-issue-1043.tar.gz`, `VoxtralRealtimeLiveTests`). A new wrapper of an `ISpeechRecognizer` must forward it, or it falls back to
  re-decoding. Tests: `LiveTranscriptionTests` (Core.Tests, scripted recognizer, paced source), `LiveTranscriptionRealTests` (Speech.Tests, whisper.cpp
  files), `MoshiSttTests.Live_transcription_gives_the_recordings_words`. HTTP (#958): `LiveTranscriptionApi` (WebSocket on `GET /v1/audio/transcriptions`)
  and the conversation WebSocket share `RealtimeAudioSession` (receive loop, PCM input, events, close) and the per-model gate `ClientSlots<TClient>`;
  WebSocket routes are mapped for `GET` and `CONNECT` (HTTP/2 extended CONNECT; a `MapGet` route answers HTTP/2 WebSockets with 405, #929, `AudioWebSocketHttp2Tests`);
  `stream=true` SSE in `AudioApi.StreamAsync`. Tests: Serving.Tests `LiveTranscriptionApiTests`, `AudioApiTests.StreamTrue_*`.
  Nemotron ASR streaming streams natively (#961): graph `encode_stream` (`ConformerEncoder.BuildStream`: per-layer attention-input / depthwise caches as
  inputs and row outputs, kept by `ConformerStreamEncoder`), loop in `FrameSpeechRecognizer.Live.cs`; tests `NemotronAsrLiveTests` (tiny model: artifact
  `models/tiny-random-nemotron-3.5-asr-issue-961.tar.gz` into `~/models/hf`, `tools/make_tiny_nemotron_asr.py`). An offline row count includes a last row
  completed by the subsampling's right padding (`CompleteRowsOf`).
  Hosted `speech-recognition` models get `slots` recognizer clients (#979, `TaskKindClients.ClientCount`, footprint activations per client); uploads run on
  the least busy one without taking it (`ClientSlots.Share`); tests `HostedSpeechRecognizerApiTests`, Hosting.Tests `TaskModelClientCountTests`.
  Studio's Transcribe page has a *Live* mode over it (#960, `TranscribePageViewModel.TranscribeLiveAsync`, docs/studio.md); tests `SpeechPageTests.TranscribeLive_*`
  (fakes) and `StudioSpeechPagesRealTests.TranscribeLive_TranscribesJfkFromTheMicrophone` (Kyutai STT + whisper tiny, jfk.wav as the fake microphone).
- Spoken chat answers (#998, docs/api-overview.md "Spoken chat answers"): `ChatAudioOutput` (AspNetCore) speaks `/v1/chat/completions` answers with a synthesizer
  (`audio.model` → `ChatSpeechModel` → default; lookup shared with `/v1/audio/speech` via `AudioApi.AcquireSynthesizerAsync`); streamed, `InterleaveAsync` merges
  chat events and per-sentence PCM chunks (`SpeakableSentences`, Core) and holds the finish event until the speech is done. Tests: Serving.Tests
  `ChatAudioOutputTests` (`FakeSpeechSynthesizer`, `ApiHost.Create(services:)`), Core.Tests `SpeakableSentencesTests`. MiniCPM-o's native voice is not wired in (#992).
- Graph log-mel front end (#752, model-support section 13 "Host"): `TaskLoadOptions.AudioFeatureExtraction = Graph` (toggle `SHARPLIGHT_AUDIO_FEATURES`)
  gives the speech recognizers `GraphLogMelSpectrogram` (`AudioFeatureExtractors.CreateRecognizerFrontEnd`; recognizers dispose it); other
  `AudioFeatureExtractors.Create` callers stay on the host. Whole-recording steps (Whisper clamp, per-channel norm) run on the host in
  `LogMelSpectrogram.Finish`; keep host and graph forms in step when adding log-mel options. Tests: `GraphLogMelSpectrogramTests` (no assets).
  Its power spectrum is one dense Mul of the [re, im] pairs into a mel MatMul over a column-doubled filter bank (#884, benchmarks §301.2).
  The GPU `Dft` (`GraphLowerer.Signal.cs`) is a direct f32 sum: keep its quadrant-reduced twiddle and Kahan sums, Metal misses Whisper's bound without either (#818, §301.3).
- Whisper on GPUs (#939, benchmarks §326): dense Conv1d from 16 output rows lowers to an im2col copy + the matmul kernels (`LowerConv1dGemm`,
  `SHARPLIGHT_CONV1D_GEMM_MIN_ROWS`; the direct kernel took 0.5 s of large-v3-turbo's encoder on the M6); weights of ≥ 2^16 elements from 1 row
  (#985, `Conv1dFewRowMinProduct`: ≤ 8 rows on the matmul's matvecs, then split-K; narrower convs keep the direct kernel below 16 rows); bidirectional / cross attention of ≤ 4
  query rows splits its keys like decode attention (`SplitFullAttention`, `SHARPLIGHT_ATTN_SPLIT_FULL=0`); audio encoders whose projections are
  not f32 (ggml / GGUF / f16 files) mark their self-attention `f16_products` (arch key `encoder.attention.f16_products`). Time transcriptions with
  `sharplight-transcribe --repeat N`; the Mac mini has transcribe.cpp (Metal) in `~/src/transcribe.cpp/build/bin` (cmake from `~/venvs/cmake`) and
  the handy-computer GGUFs in `~/models/whisper-gguf/handy-computer`.
  NVIDIA (#951, benchmarks §328): `sharplight-transcribe --provider cuda|vulkan` (CUDA registered after Vulkan); fedora-blackwell has transcribe.cpp
  `af4ea6d4` in `~/src/transcribe.cpp/build-{cuda,vk}/bin` (CUDA: nvcc `~/.local/cuda-13.2`, `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`), the same
  GGUFs, oxide-lab's files and the HF speech checkpoints. `BenchTests.Conv1dForms` (`SHARPLIGHT_BENCH=1`, twice: default and
  `SHARPLIGHT_CONV1D_GEMM_MIN_ROWS=0`) times the GEMM and direct Conv1d forms on the speech / codec shapes.
- Canary GGUF (#943, `CanaryGgufMapping`, `CanaryGgufParityTests`): transcribe.cpp's `canary` files share the FastConformer encoder / front-end mapping
  with `ParakeetGgufMapping` (its `internal static` helpers). The Mac mini has `~/models/speech-gguf/canary-{1b-v2-{F16,Q8_0},1b-flash-Q8_0,180m-flash-Q8_0}.gguf`
  and `~/models/audio/librispeech-1272-128104-0004.wav` (from hf-internal-testing/librispeech_asr_dummy); `transcribe-cli --backend cpu -l en` gives the reference
  text. NeMo's decoder position table (the GGUF's) interleaves sin / cos, transformers' concatenates them: same greedy ids on the test clips.
- Vision task models (#20, docs/model-support.md section 14): references from `tools/vision-reference.py <dir> <image>` (68a2a82ba96a: venv `~/venvs/internvl`,
  transformers 5.24 + scipy; checkpoints in `~/models/vision`). Fixed-canvas models whose output is sensitive to input noise (Mask2Former: transformers itself
  moves 3-8 % under 8-bit-sized noise) are compared on an image already at the processor size, since the host resize rounds to 8 bits per pass.
  transformers' `SwinBackbone` passes `always_partition` (windows and shifts also on grids not larger than the window); `SwinBackbone` (Core) follows it.
  Mask2Former instance / panoptic (#723): `IUniversalSegmenter` over graph `segment_queries`, host post-processing in `Mask2FormerPostProcessing` (a port of
  transformers' processor, including `compute_segments`' id reuse for fused classes); kind stays `image-segmentation-semantic` and `UniversalSegmenterFactory`
  (registered after `SemanticSegmenterFactory`; the provider searches factories last-first) also serves `ISemanticSegmenter` / `IObjectDetector` requests.
  References: `vision-reference.py` on the coco-instance / coco-panoptic folders with the ADE sample PNG (`UniversalSegmenterTests`).
  ResNet backbones (#790, `mask2former.backbone.type` `resnet` → Core `ResNetBackbone`, batch norms folded at import): no public checkpoint, so `tools/make-tiny-mask2former-resnet.py`
  writes random ones (artifact `models/tiny-mask2former-resnet-issue-790.tar.gz`, into `~/models/vision`). DiNAT: #971.
  OneFormer (#970, `OneFormerHfMapping` → canonical `oneformer`, built by `Mask2FormerAdapter`): the task token's 77 CLIP ids are tokenized at import (needs the repo's
  `vocab.json` + `merges.txt`); `segment_semantic` bakes in the semantic token, `segment_queries` takes input `task` (ids per task in the encoder's component config
  `taskInputs`, set by `UniversalSegmenterClient`). Its processor post-processes from the mask resolution (no resample to the input size) and its instances are
  `compute_segments` segments (`QueryOutputs.Direct`, `OneFormerInstances`). The Mac mini has `~/models/vision/oneformer-ade20k-swin-tiny` with the reference
  (`vision-reference.py` with `~/venvs/diffusers` on a 512 px image; artifact `refs/oneformer-swin-tiny-ref-issue-970.tar.gz`).
  PaddleOCR PP-OCRv5 (#725): `pp_ocr_det` / `pp_ocr_rec` (`PpOcrAdapter`; a detector loads only with its recognizer: auxiliary `text-recognizer`, auto-found as the
  sibling folder with `_rec` for `_det`; `PpOcrPairAdapter` merges both into one source so `DefinitionFor` rebuilds per size work). Graphs are rebuilt per detector input size
  and recognizer width bucket (`PaddleOcrRecognizerClient`). References `tools/paddleocr-reference.py <det> <rec> ~/models/vision/ppocr-refs` (`~/venvs/internvl` + torchvision +
  opencv-python-headless); `PaddleOcrTests`, `TextDetectionPostProcessingTests` (fixtures from `tests/Sharplight.Vision.Tests/tools/make_text_detection_fixtures.py`).
  Server detector (#804): `pp_ocr_det.backbone` `hgnet_v2` → LKPAN + PFHead in `PpOcrAdapter.DetectorBuilder`; the Mac mini has both server checkpoints in `~/models/vision` (`~/venvs/diffusers` has transformers 5.25 with `pp_ocrv5_server_det`).
  PP-OCRv6 recognizers (#859): `pp_ocrv6_{tiny,small}_rec` → `pp_ocr_rec` on `PpLcNetV4Backbone` (heads `svtr_v6` / `conv` by metadata `pp_ocr_rec.head`); weights and refs
  on the Mac mini (`~/models/vision/PP-OCRv6_*_rec_safetensors`, `tools/paddleocr-reference.py` with `~/venvs/diffusers` reuses the existing PNGs; artifact `refs/ppocr-v6-rec-refs-issue-859.tar.gz`, into `~/models/vision`). PP-OCRv6 small / tiny detectors (#860): `pp_ocrv6_small_det` → `pp_ocr_det` with `backbone` `pp_lcnet_v4` and `neck` `rse_fpn_dw` (`PpOcrHfWeights.LcNetV4Metadata` / `ValidateLcNetV4` are shared with the recognizer); their checkpoints and refs are on the Mac mini too (artifact `refs/ppocr-v6-det-refs-issue-860.tar.gz`). Medium (#861): `pp_ocrv6_medium_det` → `backbone` `pp_lcnet_v4` + `neck` `lkpan` (`PpOcrDetHfMapping.MapLkpan`, shared with the server)
  + `head` `db`; fedora-ws has the checkpoints and refs in `~/models/vision` (venv `~/venvs/ppocr`: transformers 5.25 + torchvision + opencv; artifact `refs/ppocr-v6-medium-det-refs-issue-861.tar.gz`).
  Text-line orientation (#806): `pp_lcnet` → `pp_lcnet_cls` (`PpLcNetClassifierAdapter`, weights `cls.*`), merged by `PpOcrPairAdapter` as auxiliary `text-line-orientation`
  (auto-found: a sibling `*textline_ori*` folder / HF cache repo); references `tools/paddleocr-textline-ori-reference.py` (Mac mini venv `~/venvs/diffusers` + torchvision).
  DPT variants (#724): `dpt-hybrid-midas` / `dpt-dinov2-small-nyu` ship only `pytorch_model.bin` on main; use the Hub bot's safetensors (catalog revisions).
  `vision-reference.py --size 518` for the DINOv2 DPT heads (it forces `do_resize`: they pad the unresized image in transformers). `tools/make-tiny-dpt-batchnorm.py` writes the fusion batch-norm case; references + tiny model: artifact `models/dpt-variants-refs-issue-724.tar.gz` (into `~/models/vision`).
  DPT on Swin-v2 (#793): `Swinv2Backbone` (Core; cosine attention, continuous position bias, post-norm, windows clamped by the grid, unlike `SwinBackbone`'s `always_partition`);
  references `vision-reference.py` without `--size`, artifact `refs/dpt-swinv2-refs-issue-793.tar.gz` (reference JSON + sample PNG per `dpt-swinv2-*` folder, into `~/models/vision`).
  GOT-OCR 2.0 (#726): `GotOcr2HfMapping` = Qwen2 + the SAM stage of `SamTowerGraph` with `sam.encoder` `linear` (projector only, no newline /
  separator rows), `sam.global_view` `stretch`, `max_tiles` 0; the release has no chat template, the importer writes GotOcr2Processor's prompt.
  References `tools/got-ocr2-reference.py ~/models/vision/GOT-OCR-2.0-hf` (Mac mini venv `~/venvs/diffusers`, transformers 5.25, ~20 s on the CPU).
  Studio (#803): chat models with `recognition.tasks` get `ModelCapabilities.TextRecognition` and serve `ITextRecognizer` from `EngineLoadedModel`
  as greedy chat requests on their engine (`EngineChatTextRecognizer`, not the engine's own-session `LanguageModelTextRecognizerClient`); the Vision picker
  offers them in OCR mode (`ModelPickerViewModel.Offers`). 68a2a82ba96a has `~/models/vision/GOT-OCR-2.0-hf` with the #726 references (`VisionRealModelTests`).
  Before load (#858): `ModelInspector` marks HF folders by config.json `model_type` (`HfRecognitionTasks`, the importer's own task table) and the tasks travel
  `InspectedModel` → `LibraryEntry` → `ModelLoadRequest.RecognitionTasks` → `EngineLoadedModel.RecognitionTasks`. GGUF GLM-OCR (#969, `GgufRecognitionTasks`): a `glm4` file with M-RoPE sections and "OCR" in
  `general.name` / basename / finetune / its file name gets the tasks at import and its `glm4v` mmproj as companion (ggml-org's files have no name);
  `ModelInspector` marks it when that mmproj is beside it. fedora-ws has `~/models/gguf/GLM-OCR-GGUF` (Q8_0 pair + the #858 refs; `GlmOcrTests.Gguf_pair_*`). The Mac mini
  has `~/models/vision-r10/glm-ocr` with references (artifact `refs/glm-ocr-refs-issue-858.tar.gz`, Georgia font: not the Linux refs' DejaVu image).
- Time-series models (Sharplight.TimeSeries.Tests, #25): Hub downloads `amazon/chronos-bolt-*` / `amazon/chronos-t5-*` in
  `~/models/timeseries/<name>`, references from `tools/timeseries-reference/reference_chronos.py <name>...` (venv with torch CPU +
  chronos-forecasting; writes `~/models/timeseries/refs/<name>.json`). fedora-ws has the four chronos-bolt sizes, all five chronos-t5 sizes (tiny/mini/base #119), refs for all of them and the
  venv `~/venvs/timeseries` (#118; the stored HF token is expired, so download public models with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN= hf download ...`). `ChronosBoltTests.Batch_speed` (explicit) measures 64 series one by one vs batched; see the output with `-showLiveOutput`. Chronos-T5 parity runs greedy (top-k 1); sampling is seeded, not torch-RNG equal.
  TimesFM (#89): `google/timesfm-2.0-500m-pytorch`, `google/timesfm-2.5-200m-pytorch` and `-transformers` in the same folder, references from
  `reference_timesfm.py` (venv with torch CPU, transformers >= 5 and the timesfm package from GitHub; fedora-blackwell has it in `~/venvs/timeseries`).
  Moirai (#90): `Salesforce/moirai-2.0-R-small`, `moirai-1.1-R-{small,base,large}` (config.json + model.safetensors), references from
  `reference_moirai.py` (uni2ts installed `--no-deps` from GitHub plus its imports, jax included for jaxtyping's PyTree; fedora-blackwell: `~/venvs/uni2ts`).
  Moirai 1.1 samples a mixture: parity is on the distribution parameters, sampled quantiles are compared in probability space.
  #108: `reference_moirai.py --auto <moirai-1.x>` writes `refs/<name>-auto.json` (uni2ts' `patch_size="auto"` validation losses); Moirai-MoE
  (`moirai-moe-1.0-R-{small,base}`, arch `moirai_moe`, detected by `encoder.centroid` in the safetensors header) references take ~15 min for the
  4000 torch sample paths (`MOIRAI_MOE_SAMPLES=20` for a quick parameter-only run). Spans inputs are (first row, row count), not (start, end).
  Chronos-2 (#91): `amazon/chronos-2`, references from `reference_chronos2.py` (chronos-forecasting >= 2.0; fedora-blackwell: `~/venvs/chronos2`);
  multivariate requests and covariates go through `ITimeSeriesForecaster.ForecastAsync(TimeSeriesForecastRequest)` (default implementation for univariate models).
  Moirai 1.1 / 2.0 multivariate (#112, model-support 29.1): graphs rebuilt with adapter dimension `variateColumns` (one-hot `variates` input carrying the
  variate attention bias); references `reference_moirai.py --multivariate <name>` → `refs/<name>-multivariate.json` (patches a uni2ts multi-target recursion bug).
  Moirai-MoE multivariate and 1.1 multivariate `AutoPatchSize` (#218, 29.2): `--multivariate moirai-moe-*` (fast with `MOIRAI_MOE_SAMPLES=20`), `--auto --multivariate` → `refs/<name>-auto-multivariate.json`; the refs are in artifact `refs/moirai-multivariate-issue-218.tar.gz`.
  HTTP (#92): `POST /v1/timeseries/forecast` (`TimeSeriesApi`, Sharplight.Serving.Tests `TimeSeriesApiTests` / `TimeSeriesRealTests`); independent series go through
  `ForecastBatchAsync` — Chronos-Bolt's graph has a symbolic series axis `S` (old `.slm` files keep the rank-2 graph, one series per pass).
  Chronos-T5 masks missing values (#93) through the encode graph's `key_bias` input (`encoder.key_bias`) and gives the cross-attention only the observed
  encoder rows; the fused `Attention` op's f32 mask combines with `position_bias` / ALiBi on GPU (kernels `main` / `fa`), not with causal or a window.
  Chronos-T5 sample paths decode batched (#116): `TokenPathBatching` rewrites the stored `decode` graph (KV caches in slot form, cross-attention states
  shared by up to N series); each path draws from its own seeded generator, so seeded paths don't depend on the pass grouping (`SamplePathsAsync(…, lanesPerPass)`). Lanes (≤ 256) and contexts (≤ 8) come from a state budget of 256 MiB, 1 GiB on a discrete GPU (#122).
- Image generation tiny assets (#18, docs/model-support.md section 15): `tools/make-tiny-{diffusion-models,sd3,zimage,flux,flux2}.py`, `make-tiny-lora.py`,
  `make-flux-controlnet-references.py`; FLUX.1 / SD3 tokenizers are gated, so pass `--tokenizers` a folder with `tokenizer/` (openai/clip-vit-large-patch14)
  and `tokenizer_2/` (google/t5-v1_1-xxl), FLUX.2 Klein's `--tokenizer` a folder with Qwen3-0.6B's tokenizer in `tokenizer/`. 68a2a82ba96a has the venv
  `~/venvs/diffusers` (diffusers 0.43, torch CPU, peft) and the assets; artifact `models/tiny-imagegen-lora-controlnet-issue-18.tar.gz` (into `~/models`).
  `ImageGeneration.Tests` run CUDA cases only with `SHARPLIGHT_TEST_CUDA=1`. FLUX ControlNets (`FluxControlNetCheckpoint`) take the control image's VAE
  latents (`DiffusionGraphs.ControlLatent`, component config `controlLatent`), UNet ControlNets its pixels. Union / XLabs / multi-ControlNet (#721):
  `tools/make-flux-controlnet-kinds-references.py` (writes `controlnet-{union,xlabs,multi}/` and a 3-dual-block `dev3/` next to `controlnet/`;
  `TinyFluxControlNetKindsTests`); further ControlNets come by roles `controlnet:2`, ... and live under `controlnet2.*` (`ControlNetHyperParameters.PrefixOf`).
  diffusers' FLUX multi pipeline with one net and several images needs per-image `control_guidance_start` / `_end` lists, else it runs only the first image.
  UNet multi-ControlNet (#841): `tools/make-tiny-multi-controlnet-references.py` writes `controlnet/`, `controlnet2/` and `controlnet-reference/` into
  `~/models/sd/tiny-random-sd` (seconds on the CPU; `TinyMultiControlNetTests`); the set's `denoise_control` takes [N, 3·K, H, W] / [N, K] (`controlPerRow`).
  SD3 ControlNets (#784, `Sd3ControlNetCheckpoint`, `TinySd3ControlNetTests`): `tools/make-sd3-controlnet-references.py` writes `sd3/controlnet-instantx/`,
  `sd35/controlnet-large{,2}/` and `sd35/controlnet-multi/` under `~/models/sd3/tiny-random-sd3` (fedora-blackwell has `~/venvs/diffusers` too). diffusers
  scales the control latents without the VAE shift and zeroes the ControlNet's pooled text when `force_zeros_for_pooled_projection` (default true).
  Inpainting ControlNets (#842, `extra_conditioning_channels` 1, `sd3/controlnet-inpaint/`, artifact `models/tiny-sd3-controlnet-inpaint-issue-842.tar.gz` into `~/models`): `control_latent` carries 16 latent + 1 mask channels; the
  request's Image + Mask are the condition (`DiffusionRun.ControlMask`); the inpainting pipeline always shifts and always zeroes pooled text.
  Real-weight checks (#719): 68a2a82ba96a has FLUX.1-dev (city96 Q8_0 GGUF + companions in `~/models/flux/gguf{,-dev}`, the dev folder without
  transformer weights), InstantX's Canny ControlNet, SD3.5 Medium, Z-Image-Turbo and FLUX.2 Klein 4B folders and `~/models/lora/<id>` (RealLoraTests);
  its HF token reaches the gated BFL repos, not stabilityai's (use the ungated SD3.5 mirror). `~/venvs/diffusers-cuda` (torch cu132, diffusers 0.43)
  writes the references on the GPU: f32 on the CPU is too slow (diffusers dequantizes GGUFs on every call) and the runner's cgroup caps RAM at 125 GB.
  The references (no weights) are artifact `models/imagegen-real-refs-issue-719.tar.gz` (into `~/models`).
- CogVideoX (#19, docs/model-support.md 18): tiny pipelines from `tools/make-tiny-cogvideox.py --variant 2b|5b` (~/venvs/diffusers; the T5
  tokenizer folder is copied from `~/models/video/CogVideoX-2b/tokenizer`, spiece.model only, as released), real-model references from
  `tools/make-cogvideox-references.py` (f32 on CUDA; ~35 GB host RAM for the 5B, so nothing big beside it). fedora-blackwell has CogVideoX-2b / -5b
  and their references in `~/models/video`. Graphs with branches that depend only on an input (the VAE's latent-derived norm maps) need
  `GraphBuilder.After` to keep the scheduler from computing them all up front (100 GB → 26 GB activations there).
  I2V / 1.5 (#765): `--variant 5b-i2v|1.5|1.5-i2v` (artifact `models/cogvideox-tiny-i2v-15-issue-765.tar.gz`; `--tokenizer` = any copy of the
  spiece.model folder, e.g. the tiny 2b's). The references replace diffusers' posterior sampling of the start image by its mean (the engine's
  choice); `make-cogvideox-references.py --device cpu` dry-runs on tiny folders. Vulkan on the Mac mini: build the test project with
  `-p:SharplightBundleMoltenVK=true`; `TinyCogVideoXTests` also has `metal` cases. Their flaky VAE decode (#827) was rows_split's GroupNorm reading
  its workgroup sum after a barrier on both Apple paths (fixed by #967 and the Metal keep-locals option).
  #767: `tools/make-tiny-cogvideox-extras.py` (after make-tiny-cogvideox.py) adds the single files (diffusers / ComfyUI / SAT names, GGUF), a
  `tiled/` folder whose VAE sample size gives 48 × 40 tiles and the dynamic-guidance / tiled references (no artifact needed: it runs in seconds).
  Spatial decode tiles are rebuilt per tile size through the adapter dimension `VideoDiffusionGraphs.DecodeTileDimension` (VAE graphs only,
  unclamped frames: diffusers blends tiles before clamping). Preview factors: `tools/fit-cogvideox-latent-rgb.py` (fits any VAE the same way).
  Wan / HunyuanVideo / LTX / Mochi previews use ComfyUI's factors unchanged (`VideoLatentRgbFactors`, #837: its `process_in` space is our
  model space); `VideoPreviewTests` checks one preview per latent frame on the tiny pipelines (tiny HunyuanVideo / LTX: `tools/make-tiny-hunyuan-video.py`
  with the tokenizers of hunyuanvideo-community/HunyuanVideo, `make-tiny-ltx.py --tokenizer <any T5 spiece folder>`, seconds each).
- Mochi 1 (#764, docs/model-support.md 18): tiny pipeline from `tools/make-tiny-mochi.py` (~/venvs/diffusers; `--tokenizer` = genmo/mochi-1-preview's
  `tokenizer/` folder, in `~/models/video/mochi-1-preview/tokenizer` on the Mac mini), real-model references `tools/make-mochi-references.py` (f32 on CUDA,
  ~45 GB VRAM / ~70 GB host). Mochi's scheduler is inverted: the `denoise` graph takes σ · 1000 and returns ε − x₀ (negated), so the generic flow
  Euler runs it. `DiffusersFolder.AddComponent` skips `.fp16` / `.bf16` variant shards when plain ones sit beside them.
- Pocket TTS (#16, docs/model-support.md 12.4): `kyutai/pocket-tts-without-voice-cloning` (public; the gated `kyutai/pocket-tts` 403s for our token) in
  `~/models/tts/pocket-tts` on 68a2a82ba96a, references `tools/make_pocket_tts_reference.py` (TextToSpeech.Tests; venv `~/venvs/pockettts`: pocket-tts 4.0.1 + torch CPU,
  run with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), artifact `models/pocket-tts-ref-issue-16.tar.gz` (into `~/models/tts`). Voices are KV caches written into the step graph's
  states through its `voice_k/v.{layer}` inputs (states belong to one compiled graph). A Mimi decoder slice needs ≥ 32 frames of context to equal a whole decode.
  llama.cpp's GGUF pair (#737, `PocketTtsGgufTests`): `~/models/tts/pocket-tts-gguf` (HEAD bf062c6 `convert_hf_to_gguf.py --outtype f32 [--mmproj]` in `~/venvs/diffusers`,
  `PYTHONPATH=gguf-py`) with `llamacpp-ref/` (`llama-tts --temp 0 -ctk f32 -ctv f32 -fa off`; an f16 KV cache alone moves temperature-0 audio by 0.5 relative RMS, so
  compare frame counts, first frames and loudness, not whole waveforms); artifact `models/pocket-tts-gguf-issue-737.tar.gz` (into `~/models/tts`). Speech gen projectors share `clip` with vision mmprojs: `ClipGgufMapping.ForLayout` routes them,
  `GgufImporter.FindCompanions` finds them beside the text GGUF (`s_genProjectors`; of several pairs in one folder, the projector name sharing the longest prefix).
- Qwen3-TTS GGUF pair (#821, `Qwen3TtsGgufTests`, docs/model-support.md 12): `~/models/tts/qwen3-tts-gguf` (0.6B CustomVoice + Base, b12774 `convert_hf_to_gguf.py
  --outtype f32 [--mmproj]`; the CustomVoice mmproj needs `tools/qwen3-tts-gguf/convert_qwen3tts_mmproj.py`, llama.cpp's converter expects a speaker encoder) with
  `llamacpp-ref/` (README there: llama-tts codes logged by a local patch); artifact `models/qwen3-tts-gguf-issue-821.tar.gz` (into `~/models/tts`). llama-tts's qwen3tts
  code predictor ignores `--temp` (samples at 1 from the top k): only `--top-k 1` is deterministic. Greedy 0.6B Qwen3-TTS without a built-in speaker settles into
  near silence in both engines — compare codes, not audio. The text GGUF's text rows are already projected (`qwen3_tts.text_rows.weight`); the mmproj's `codec.*`
  weights are split off into the codec source by `Qwen3TtsAdapter.Combine`.
  The 1.7B pairs (#926, `qwen3-tts-1.7b-{customvoice,base,voicedesign}-f32.gguf` + `mmproj-…`, not in the artifact store: converting one takes ~1 min from the HF
  release) are checked by `Qwen3TtsGgufTests` and `Qwen3TtsVariantTests`' `*-gguf` cases; references (qwen_tts 0.1.1 venv `~/venvs/qwentts` on fedora-blackwell):
  artifact `refs/qwen3-tts-1.7b-refs-issue-926.tar.gz` (`qwen3-tts-ref-1.7b-customvoice`, `qwen3-tts-variants-ref/{design-1.7b,base-1.7b-clone}`; into `~/models/tts`).
- Moshi / speech-to-speech (#21, docs/model-support.md section 45): kind `speech-to-speech`, `ISpeechConversation` (`MoshiImporter` → `MoshiAdapter` →
  `MoshiConversation`). On 68a2a82ba96a: `~/models/s2s/moshiko-pytorch-bf16` (15 GB), `tiny-moshi` (`tools/make-tiny-moshi.py`) and their references
  `moshiko-ref` / `tiny-moshi-ref` (`tests/Sharplight.TextToSpeech.Tests/tools/make_moshi_reference.py`; torch from `~/venvs/diffusers-cuda` with
  `PYTHONPATH=~/venvs/moshi-pkgs NO_TORCH_COMPILE=1`, the moshi package installed there `--no-deps`); `MoshiTests` in Sharplight.TextToSpeech.Tests.
  Mimi's encoder transformer looks 125 frames back: encode windows need ≥ 128 frames of context to give the streaming encoder's codes.
  Conversations have no frame limit (#872): `decoder.attention.sliding_window` 3000 + `LlmModel.CreateUnboundedSession` (window-only ring layout; the session's
  cache positions move back by one ring at the block table's end, `InferenceSession.WrapsCachePositions`, rotary positions go on). Long reference:
  `tools/make_moshi_long_reference.py` (artifact `refs/tiny-moshi-long-ref-issue-872.tar.gz`, into `~/models/s2s`). fedora-blackwell has `~/models/s2s/` (moshiko,
  tiny, refs) and the moshi package in `~/venvs/moshi-pkgs` (torch from `~/venvs/diffusers`). Streaming Mimi state: #955.
  Kyutai's delayed-streams STT (#875, section 45.1): folders with the package's `config.json` (`MoshiConfig`) import through `MoshiImporter`; `dep_q` 0 gives a
  `speech-recognition` model served by `MoshiSpeechRecognizer` (shared helpers in `MoshiStreams`). The Mac mini has `~/models/s2s/stt-1b-en_fr` + `stt-1b-en_fr-ref`
  (`tools/make_moshi_stt_reference.py`, moshi package in `~/venvs/moshi-pkgs`, torch from `~/venvs/diffusers`) and `~/models/audio/jfk.wav`; `MoshiSttTests`; refs artifact `refs/moshi-stt-1b-ref-issue-875.tar.gz` (into `~/models/s2s`).
  Kyutai TTS (#930, section 45.3): `model_type` `tts` folders give a `speech-synthesis` model (`MoshiTtsGraph` temporal step with cross-attention states, the depformer
  graphs with weight schedule / low-rank / demuxed text, Mimi decoder) served by `MoshiSpeechSynthesizer` (`MoshiTtsMachine` = the package's state machine); voices are
  kyutai/tts-voices files under the release's `voices/` (attachments `voices/<name>.f32`). Tiny model `tools/make-tiny-moshi-tts.py` → `~/models/s2s/tiny-moshi-tts`
  (Mimi hard-linked from `stt-1b-en_fr`), reference `tools/make_moshi_tts_reference.py` → `tiny-moshi-tts-ref`; `MoshiTtsTests` (`SHARPLIGHT_MOSHI_TTS` / `_REF`).
  Real CFG / audio-prefix voices / voice files by path (#1042, section 45.3.1, `MoshiTtsGuidanceTests`): models without a cross condition (tts-0.75b-en-public) get the Mimi
  encoder and take a recording as prefix (`ReferenceAudio`, WAV path in `Voice`, `VoiceProfile` `codes`); without a `cfg` condition guidance is real CFG on a second compiled
  temporal step. Tiny `tiny-moshi-tts-public` / `-nocfg` + refs: artifact `models/tiny-moshi-tts-guidance-issue-1042.tar.gz`; 9031898e6dc8 has the venv `~/venvs/moshi`
  (torch CPU + moshi 0.2.13) and `~/models/s2s/tts-0.75b-en-public`. The reference script needs `n_q` = the model's (it passes config `n_q`).
  Studio's *Converse* page (#871, `ConversePageViewModel`): live mic streaming through `IAudioRecorder.StartStream` (`CaptureStream`), fakes
  `FakeSpeechConversation` / `FakeAudioStream`; `ConversePageRealTests` runs `~/models/s2s/tiny-moshi` (a stream ends up to one frame before `RespondAsync`'s reply).
- 3D (`3d-generation`, #188): the task contract is `Sharplight.ThreeD.IMeshGenerator` → `Mesh3D` (triangles or a point cloud, vertex colours; `MeshFiles`
  writes PLY / OBJ / GLB and reads PLY), and Studio's 3D page (*Images* → *3D*, `ThreeDPageViewModel`, software `MeshViewer`) is done. TripoSR (#27,
  model-support section 36): `TripoSrImporter` (Import.PyTorch, `config.yaml` + `model.ckpt` in `~/models/3d/TripoSR`), `TripoSrAdapter` (graphs `triplane`,
  `triplane_density` per grid resolution via the adapter dimension `resolution`, `triplane_points`), `TriplaneMeshGeneratorClient` (host lattice sampling,
  `MarchingCubes`); references `tools/triposr-reference.py` (needs transformers 4.x: 5.x renamed the ViT modules; the 68a2a82ba96a and fedora-ws venvs are `~/venvs/triposr`; fedora-ws has the authors' checkout in `~/src/TripoSR`).
  The photo case (#288: BiRefNet matte → `ForegroundAlpha`) reads `~/models/3d/TripoSR/sharplight-photo/` (artifact `models/triposr-photo-reference-issue-288.tar.gz`) and `~/models/vision/BiRefNet`
  (`ZhengPeng7/BiRefNet`: config.json, model.safetensors and birefnet.py, which the importer reads the settings from; on fedora-ws and fedora-blackwell).
  Background removal (#231): callers pass a matte as `MeshGenerationRequest.ForegroundAlpha` (bytes); Studio's 3D page runs a resident
  `image-segmentation-semantic` matting model (BiRefNet / RMBG-2.0) first; the border-colour heuristic is only the fallback.
  RGBA input files (#287): `PngCodec.Decode(png, out alpha)` / `ImageFiles.Read(path, out alpha)` return the transparency (null when all-opaque;
  the platform decoders re-encode to PNG and keep it), `ImageInputViewModel.Alpha` holds it, and the 3D page passes it as `ForegroundAlpha`
  instead of running the background model.
  Hunyuan3D 2.0 / 2mini (#228, section 43): `Hunyuan3DImporter` (Import.HuggingFace), `Hunyuan3DAdapter` (graphs `shape_condition` / `shape_denoise` /
  `shape_decode` / `shape_query`), `ShapeDiffusionMeshGeneratorClient` (`ShapeVolume` refines the grid coarse to fine). Time-embedding period is 1000, not 10000.
  Weights in `~/models/3d/Hunyuan3D-2{mini,}/hunyuan3d-dit-*` (fedora-ws; license excludes the EU / UK / KR: never in the catalog or the artifact store),
  references `tools/hunyuan3d-reference.py` (fedora-ws venv `~/venvs/hunyuan3d`, checkout `~/src/Hunyuan3D-2`).
  2mv / 2.1 (#457): multi-view (`MeshGenerationRequest.Sides`, view embedding added on the host, denoiser rebuilt per view count via the adapter
  dimension `views`) and 2.1's `HunYuanDiTPlain` (`dit.type` `plain`: skips, `MoeBlock` experts; time embedding period 10000 on t in [0, 1]).
  68a2a82ba96a has `~/models/3d/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv` and `Hunyuan3D-2.1/hunyuan3d-dit-v2-1` with references, the venv `~/venvs/hunyuan3d`
  (`HUNYUAN3D_CUDA=1` for f32 references on the GPU) and both authors' checkouts in `~/src`.
  VGGT (#229, model-support section 42): multi-view reconstruction through `ISceneReconstructor` (an `IMeshGenerator` too; `MeshGenerationRequest.Images`,
  `MeshGeneratorCapabilities.MaxImages`), `VggtHfMapping` (config.json without model type: `img_size` / `patch_size` / `embed_dim`) → `VggtAdapter`
  (graph `reconstruct` rebuilt per view count / height / width via adapter dimensions), `MultiViewReconstructionClient` (host activations, cameras,
  point cloud). Weights in `~/models/3d/VGGT-1B` on 68a2a82ba96a and fedora-blackwell, references `tools/vggt-reference.py` (venv `~/venvs/triposr`, authors' checkout
  `~/src/vggt`), artifact `models/vggt-reference-issue-229.tar.gz` (into `~/models/3d/VGGT-1B`); Studio's 3D page adds *Add views…* for such models.
  Tracking (#448, section 42 "Tracking"): `TrackQueries` → `SceneReconstruction.Tracks`; feature maps as an extra `reconstruct` output (dimension `tracking`),
  the loop on the host (`MultiViewTracking`), graph `track_update` per view / query count. Low-confidence tracks are chaotic (the authors' CPU and GPU runs
  differ by up to 16 px): compare confident tracks only. References `--queries`, artifact `models/vggt-track-reference-issue-448.tar.gz`.
  Studio (#810): the 3D page's *Track points* (`ThreeDPageViewModel.PlaceTrackPoint`, `TrackDrawing`, `TrackPointsView`, `MeshViewer.Markers`); tests use
  `Fakes/FakeSceneReconstructor` (an `ISceneReconstructor` returning `Tracks`).
- Retrieval (#26, docs/model-support.md section 35): ColBERT (`multi-vector-embedding`, `IMultiVectorEmbedder`, also an `ITextReranker`) and
  SPLADE (`sparse-embedding`, `ISparseEmbedder`) on the encoder graphs; references from `tests/Sharplight.Embeddings.Tests/Fixtures/make_retrieval_reference.py`
  (fedora-ws venv `~/venvs/retrieval`: torch, transformers, sentence-transformers 5.3, pylate 1.6), models in `~/models/hf/{colbertv2.0,
  answerai-colbert-small-v1,GTE-ModernColBERT-v1,splade-cocondenser-ensembledistil,Splade_PP_en_v1}`. Studio's Search page indexes with
  either (#220: `ISearchEncoder` per kind, `.slsx` version 2 stores sparse pairs / f16 token vectors; ColBERT also fills the *Rerank* picker). Vulkan sees every GPU of the machine
  even with `CUDA_VISIBLE_DEVICES` empty: in a session without a GPU pin it to llvmpipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`).
  ColPali / ColQwen2 (#221, section 35.2): `VisualRetrievalHfMapping` (`vlm.*` through the PaliGemma / Qwen2-VL mappings), `IVisualDocumentEmbedder`,
  the `embed` graph with media inputs when `late_interaction.image_prompt` is set (no decode graphs). `VisualRetrievalTests`, references
  `make_visual_retrieval_reference.py` (fedora-blackwell venv `~/venvs/colpali`, models `~/models/hf/{colpali-v1.3-hf,colqwen2-v1.0-hf}`; a full ColPali
  reference run takes about a minute). transformers' ColQwen2 numbers image rows consecutively without `position_ids`; we use M-RoPE as trained.
  ColQwen2.5 (#529): `colqwen2.5-v0.2-hf` = Sahil-Kabir/colqwen2.5-v0.2-hf, bit-identical to `Fixtures/merge_colqwen_adapter.py` on vidore's base + LoRA
  (68a2a82ba96a: `~/venvs/colpali`, models in `~/models/hf`; fedora-blackwell has the merged folder too, Vulkan rows #562); one row of its page 0 hinges on the resampler (transformers itself: 0.49), so the test allows it.
  ColModernVBERT (#560): `ColModernVBertHfMapping` (release folder `colmodernvbert-merged` and, via `Fixtures/convert_colmodernvbert.py`, `colmodernvbert-hf`,
  which has the references; fedora-ws, venv `~/venvs/vlprep`). ModernBERT's embedding norm also applies to the image rows (`decoder.embedding_norm.media`).
  ColQwen3 (#561): TomoroAI's remote-code `colqwen3` (`tomoro-colqwen3-embed-4b` on 68a2a82ba96a) maps through `VisualRetrievalHfMapping` as `qwen3_vl`;
  the DeepStack blocks ride in the packed `embed` graph's media rows (`DecoderGraphBuilder.VisualDeepstackLayers`). Its reference rebuilds the remote code on
  transformers' `Qwen3VLModel` without running it (`ColQwen3Reference`). `qwen3_vl`-typed retrievers (#571, section 35.2.1: SauerkrautLM-ColQwen3,
  tomaarsen's ColQwen3-VL-Embedding, goodman2001/colqwen3-v0.2) are routed by `HfArchitectureMappings.Find(HfConfig)` (`IsQwen3VlRetriever`: a
  `MultiVectorMask` in modules.json or a `ColQwen3` architecture); sentence-transformers chat-template prompts are rendered at import (`HfMessagePrompts`).
  Their references need sentence-transformers ≥ 6 (installed in 68a2a82ba96a's `~/venvs/colpali`).
  Page images (#528): `{"image": ...}` items on both routes (`MultiVectorInputs`), Studio's Search page indexes image files
  (`ISearchEncoder.EncodesImages`; a chunk is an image when its file name is one) and, since #534, PDFs as one rendered page per
  chunk (`PdfPageRenderer`: own `LibraryImport`s of PDFium from the bblanchon.PDFium.<OS> package picked by `StudioPdfium`, one process-wide lock;
  `IndexedChunk.IsPageImage` / `SearchHitRecord.PageImage`, `.slsx` version 3 adds a flags byte per chunk; thumbnails and *Ask* render the page again). `sharplight-studio --pdf-check`
  (#720) checks the library next to the executable; studio.yml runs `packaging/smoke/studio-pdfium-check.sh` on every RID's publish output and packages. fedora-ws has colqwen2-v1.0-hf too.
  The packaged macOS Studio (#844, docs/studio.md "PDFium check") keeps only Mach-O files in `Contents/MacOS`: everything else lives in
  `Contents/Resources/app` behind symlinks (and links back to the Mach-O files), so `AppContext.BaseDirectory` there is `Contents/Resources/app/`, not the
  executable's folder: find files beside the app through it (never `Path.GetDirectoryName(Environment.ProcessPath)`) and never write into the bundle.
  *Ask* attaches page images to vision chat models (#533: `AnswerPrompt.Build`, `ILoadedModel.CountImageTokensAsync` loads the model and counts exactly).
  HTTP (#222): both on `/v1/embeddings` (sparse `{indices, values}`, ColBERT per-token arrays; `RetrievalApi`), ColBERT also on Jina's
  `/v1/multi-vector` and as a `reranker`; hosted `embedding` models without `task` auto-detect the kind. `RetrievalKindsApiTests` (fakes),
  `RetrievalKindsRealTests` (the two real models on the CPU; fedora-blackwell has colbertv2.0 and splade-cocondenser-ensembledistil too).
  More sparse models (#223, section 35.1): DistilBERT, RoBERTa `lm_head`, ModernBERT MLM heads (`SparseHead`), sentence-transformers Routers
  with inference-free queries (`sparse_query.weight`, `SparseEmbeddingOptions.Query`) and Linkup SparseUp (per-token top-k pooled on the
  host). `make_retrieval_reference.py MODELS OUT name...` runs only the named models (no pylate needed for SPLADE); 68a2a82ba96a has the
  venv `~/venvs/retrieval` (sentence-transformers 6.3, no pylate) and all the test models in `~/models/hf`.
- LLM architecture bring-up: tiny remote-code checkpoints come from `tests/Sharplight.Families.Tests/tools/mk_tiny_remote_code.py`
  (references: `hf_greedy_reference.py`); architectures llama.cpp added after the 8ca5a80 pin go in `LlamaCppAdditionsFamilyCases.cs`
  and docs/model-support.md section 26. A CPU-only build of llama.cpp HEAD (`cmake -B build -DGGML_CUDA=OFF`, target
  `llama-completion`) takes a few minutes and is the reference for architectures the pin lacks; fedora-blackwell has one in
  `~/scratch/llama.cpp-up` (#22). `llama-completion` refuses GGUFs whose tokenizer adds EOS (ZAYA1: `GGML_ASSERT(!add_eos)`, and a prompt
  ending in an EOG token stops at once); `llama-simple -m X -n N "prompt"` tokenizes like transformers (BOS and EOS added) and is the reference
  there, `--override-kv tokenizer.ggml.add_eos_token=bool:false` makes `llama-completion` usable for chat prompts. ZAYA1 tiny models come from
  `tools/mk_tiny_zaya1.py` (#82; transformers resets the skip expert's class bias to -1 on load). The pre-mainline fork's `zaya` GGUFs (80 blocks, #120) load through `ZayaGgufMapping`; tiny ones come from
  `tools/zaya1-gguf-to-zaya-fork.py <llama.cpp checkout> <zaya1.gguf> <out.gguf>`. Raon-1 mini tiny models come from
  `tools/mk_tiny_raon1.py` (#84; copies KRAFTON's remote code from `~/models/hf/Raon-1-mini`); llama.cpp b12798 refuses KRAFTON's official
  Raon-1-mini GGUFs (reasoning-effort steering tensors `ffn_effort_steer` it doesn't know), so compare on a copy without those tensors.
  Per-request reasoning effort (#124): graphs with `InputRole.SteeringScale` (per-row f32 factor) need it bound by every caller
  (`InferenceSession.SteeringScale`, `SequenceInput.SteeringScale`, default = `ReasoningEffortSteering.DefaultScale`); the engine folds a
  non-default factor into the request's `CacheSalt`. Effort references: `tools/raon1_effort_reference.py` (`Raon1EffortTests`).
  Raon-1 nano (#123): `TINY_VARIANT=nano tools/mk_tiny_raon1.py` (copies the remote code from `~/models/hf/Raon-1-nano`, writes a random MTP
  block to `mtp/`); its GGUF arch `raon1nano` only exists in KRAFTON's fork (github krafton-ai/llama.cpp, branch `raon-1-nano`; fedora-ws has a CPU
  build in `~/scratch/llama.cpp-raon`, convert with `PYTHONPATH=gguf-py python convert_hf_to_gguf.py --no-lazy`, lazy mode fails on torch 2.15).
  MTP reference drafts: `tools/raon1_nano_mtp_reference.py`. The real-model cases need `SHARPLIGHT_TEST_LARGE=1`.
  Architectures without a transformers class (Hy4-flash, #83): write the tiny checkpoint directly with the released tensor names
  (`tools/mk_tiny_hy_v4_flash.py`), convert it with `tools/convert_tiny_gguf.py <llama.cpp HEAD> <dir> <out.gguf>` and take greedy ids /
  logits from `tools/llamacpp_greedy.c` (built against HEAD's `libllama`; usage in the file); fedora-ws has a HEAD build in
  `~/scratch/llama.cpp-up` too (cmake from `uv tool install cmake`). llama.cpp's CPU `top_k` breaks exact score ties in no defined order:
  give tiny indexers enough heads that pools do not score exactly 0.
  Real-checkpoint greedy comparisons (#126): `sharplight <model> --chat -p ... --trace out.json` writes prompt ids, ids and per-step
  runner-up gaps plus the rendered prompt text (`text`), which `llamacpp_greedy <gguf> @prompt.txt N` reads back (env `LLAMA_GREEDY_CTX`,
  `LLAMA_GREEDY_NGL` for a GPU build, `LLAMA_GREEDY_THREADS`, `LLAMA_GREEDY_REPACK=0` keeps big GGUFs mapped on the CPU); fedora-blackwell
  has HEAD in `~/scratch/llama.cpp-up/build` (CPU) and `build-vk` (Vulkan) and AtomicChat's Hy4-flash IQ2 GGUF in `~/models/gguf/Hy4-flash-AD/`.
  Cuts of huge MoE releases (#85, Inkling-2-Small): `tools/truncate-hf-remote.py --select-layers 0-5,42-47 --layer-index REGEX=OFFSET` and
  `tools/truncate-gguf-remote.py --select-layers ... --experts E` keep chosen layers renumbered (so one cut covers every expert format of the
  release) and the first E experts. A quantized GGUF moves log-probabilities by more than the engine's error; compare it with transformers in
  float32 on exactly the file's weights (`tools/inkling2-gguf-to-hf.py` writes them as a checkpoint) rather than with the safetensors
  reference or llama.cpp's own (8-bit activation) numbers. `llamacpp_greedy.c` takes `f32` as 5th argument for an f32 KV cache.
  Community GGUFs can carry a fork converter's key names (unsloth Inkling 2: `qk_clip_threshold`, `d_rel`, ...): read them as fallbacks.
  DFlash drafters on real targets (#193): `SpeculativeDecodingTests.DflashDrafter_RealCheckpoint_*` with `SHARPLIGHT_TEST_DFLASH_TARGET` /
  `_DRAFTER` (GGUF file or HF folder), `SHARPLIGHT_TEST_PROVIDER=cuda` on 68a2a82ba96a, `-diagnostics` prints the acceptance. There:
  `~/models/gguf/Inkling-2-Mini-ggml/Inkling-2-Mini-IQ4_NL.gguf`, `~/models/hf/Inkling-2-Mini-DFlash2`, the DSpark GGUFs in
  `~/models/gguf/Inkling-2-Mini-dspark/`. llama.cpp HEAD (`~/scratch/llama.cpp-head`: `src/models/dflash*.cpp`, `dspark.cpp`,
  `conversion/qwen.py` DFlashModel / DSparkModel) is the reference for both drafter forms.
  DSpark (#512): `DflashDraftHead` with a Markov head (`WellKnown.DraftMarkovHead`; five more input columns, block rows carry the last
  observed position's taps); tiny drafter + Qwen3 target + numpy reference from `tools/mk_tiny_dspark.py` (needs `~/models/hf/Qwen3-0.6B`
  for the tokenizer and the llama.cpp checkout's converter), artifact `models/tiny-dspark-issue-512.tar.gz` (into `~/models`).
  #558: anchor sampling (`dflash.sample_from_anchor`, GGUF default true as llama.cpp; `WellKnown.DraftSampleFromAnchor`: the pending row drafts,
  n rows = n drafts), the confidence head (second logits column, `BlockDraftSpeculator.MinConfidence` / hosted `draftMinConfidence`) and d2t
  (the chain reads `markov.w1_draft.weight` = w1 at the draft tokens, added by both importers via `DflashDraftHead.MarkovDraftRows`);
  HF `Qwen3DSparkModel` / speculators `DSparkDraftModel` load through `DflashHfMapping` (`transformer_layer_config` is flattened by `HfConfig`).
  Tiny case `DSPARK_VARIANT=anchor tools/mk_tiny_dspark.py` (reuses the existing target), artifact `models/tiny-dspark-anchor-issue-558.tar.gz`.
  The tiny Qwen3 target's greedy text has sub-0.01 ties (one prompt's step 26: 1e-4), which GPU verification passes may flip (#879, RTX PRO 4500 CUDA):
  `Matches_NonSpeculativeDecoding` on a GPU compares a sequence only up to a flip to the plain run's runner-up below `GpuNearTie` (0.01); the CPU stays exact.
  Real checkpoints on 68a2a82ba96a: `~/models/hf/dspark-real/` and their Q8_0 GGUFs in `~/models/gguf/dspark-real/` (convert with
  `--target-model-dir ~/models/hf/Qwen3-0.6B`), target `~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf`.
  A CUDA build of that llama.cpp HEAD (bf062c6, `llama-speculative-simple`) is in `~/scratch/llama.cpp-head/build-cuda` (#741).
  #880: block drafters (DFlash / DSpark, not latent / hyper-connection) also have `WellKnown.DraftContextGraph` (`DflashDraftHead.BuildContext`:
  context K / V + cache writes only), compiled by `MultiSequenceDecoder.Create(contextGraph:)` in the draft model's state scope
  (`CompiledModel.StateScope` → shared cache buffers, ordered runs; single device only); `BlockDraftSpeculator` feeds runs of more than
  `ContextFeedRows` observed rows through `StepContext`. `SHARPLIGHT_DRAFT_CONTEXT=0` = old path. On fedora-blackwell the real checkpoints are in
  `~/models/{hf,gguf}/dspark-real/`, Qwen3-8B Q8_0 in `~/models/gguf/Qwen3-8B/`, a CUDA llama.cpp (15fcfc735) in `~/scratch/llama.cpp-up/build-cuda`
  (nvcc `~/.local/cuda-13.2`, `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`, rpath to its lib64).
  #740: Mistral Large 4's DSpark backbone (`dflash.mla.*`, stages on `LatentAttention` with `causal: false`); tiny case
  `DSPARK_VARIANT=mistral4 tools/mk_tiny_dspark.py` (artifact `models/tiny-dspark-mistral4-issue-740.tar.gz`). Cross-check a numpy drafter
  reference against llama.cpp without writing C: `llama-server -m <target> -md <drafter> --spec-type draft-dspark --spec-draft-n-max 3 -ngl 0
  -ngld 0 --device none -devd none -v` logs every proposal's `draft candidate 0` per position (the Mac mini's b12774 build has it).
  #813: DSpark's DeepSeek-V4 / V4.1 backbone (`hyper_connection.count`; `DflashDraftHead.HyperConnectionStages`: `StreamHyperConnections`,
  `CompressedKvAttention` at ratio 0 with `causal: false` and one K = V cache row per position, `MoeBlock` with clamped SwiGLU; V4.1 =
  `hyper_connections.lagged_collapse`). DSpark windows count from the block's last row and are widened for full blocks; a speculator with
  shorter blocks trims them (`WellKnown.DraftBlockWindowRows`, `LlmModel.ShortenBlockWindows`). V4 (`graph_dsv4`) uses llama.cpp's per-row
  mask instead (#888): CachedAttention `row_window` (`StandardOps.RowWindowAttribute`, `DflashDraftHead.RowWindow`): a row's window counts
  from its own position (runs table: first position + row − first row), later rows of its run stay visible; CPU `AttentionOp`, attention.slang
  `ROW_WINDOW` in `main` / `decode` / `decode_combine` / `fa_mqa` (the native CUDA decode kernel and flash kernels don't take it; split plans
  get no `SingleRange`); `RowWindowAttentionTests` (Vulkan.Tests). Both tiny drafters' windows (10) are shorter than the test contexts (11-37).
  Tiny cases `DSPARK_VARIANT=dsv4|dsv41`, artifact `models/tiny-dspark-dsv4-issue-888.tar.gz` (#813's had window 64 on dsv4); their references report a
  quarter of the smallest expert-routing margin as the gap: f32 engines flip routing near-ties (margins ~0.01) that the float64 reference keeps.
  #890: deepseek-ai bundles these drafters into the target checkpoint (DeepSeek-V4-Flash/Pro-DSpark, DeepSeek-V4.1-Flash-1017: `mtp.0..2.*` + `dspark_*`
  config keys); `DeepseekV4DsparkHfMapping` opens them as `<target>/mtp.safetensors` (V4: stages counted from the shards, its num_nextn_predict_layers
  is 1; target ids + 1; V4.1: ids as-is, `dspark_n_routed_experts`). `tools/mk_tiny_dspark_dsv4_hf.py` writes the tiny dsv4 / dsv41 GGUFs in that form
  (`~/models/hf/tiny-random-dspark-dsv4{,1}`, artifact `models/tiny-dspark-dsv4-hf-issue-890.tar.gz`, into `~/models/hf`).
  #814: the same drafter in Mistral's native form (`params.json` + `consolidated*.safetensors`, `MistralDsparkHfMapping`; the importer takes the
  `params.json` file or a folder without `config.json`); `tools/mk_tiny_dspark_mistral_format.py` writes it from the mistral4 GGUF and converts it with
  llama.cpp's own `--mistral-format --dspark` (no mistral_common needed: the script patches the tokenizer step); artifact `models/tiny-dspark-mistral4-native-issue-814.tar.gz`.
  #877: the target from HF (`LatentDecoderHfMapping.MistralLarge4.cs`): the release ships only native consolidated shards, which its config.json names
  (`transformers_weights`), so the mapping reads native names (`layers.N.attention.wq`, `experts.E.w1`, `lerope.alpha`) like transformers' ones. Tiny
  assets `tests/Sharplight.Families.Tests/tools/mk_tiny_mistral_large4_hf.py` (Mac mini `~/venvs/diffusers`, transformers 5.25; writes both forms, the
  transformers reference and llama.cpp's `--mistral-format` GGUF), artifact `models/tiny-mistral-large4-hf-issue-877.tar.gz` (into `~/models`).
  A folder without config.json (#928): params.json with `mtp.dspark` = the drafter, without it = the target (`HfConfig.ToMistralLarge4Transformers`
  writes the transformers config from it, then the normal path runs). Pixtral tower (#927): `Mistral3VisionHfMapping` with `nativeNames` (native q / k rows
  are interleaved already); the script also writes images + `reference-<image>.{json,bin}` and llama.cpp's mmproj (fedora-ws: `~/venvs/ppocr` has
  transformers 5.25 + torchvision, `~/scratch/llama.cpp-up`); the tiny vocabulary keeps tekken's special ids ([IMG] 10, [IMG_BREAK] 12, [IMG_END] 13);
  `TinyMistralLarge4VisionTests` (Vision.Tests). Artifact `models/tiny-mistral-large4-hf-issue-927.tar.gz` (supersedes #877's). Tiny
  indexers need enough heads (16 there): with 4, ReLU'd scores tie at exactly 0 and torch's top-k breaks the ties differently from llama.cpp.
  #878: speculators' YaRN drafter for Mistral Small 4 (shanjiaz/dspark-mistral-small-119b: `DSparkDraftModel`, qwen3 layer config, 5 sliding
  layers, YaRN 128) goes through `DflashHfMapping`, which sets `rope.attention_scale` for YaRN as the GGUF path does; tiny copy + llama.cpp conversion
  `tests/Sharplight.Families.Tests/tools/mk_tiny_dspark_speculators_yarn.py`, artifact `models/tiny-dspark-speculators-yarn-issue-878.tar.gz` (into `~/models`).
  Kolibri 1.1 (#192, docs/model-support.md section 37): the reference is transformers main's native `kolibri1_1` (venv `~/venvs/kolibri11` on
  68a2a82ba96a) and llama.cpp PR 32891 (CPU build in `~/scratch/llama.cpp-k11`). Run `llamacpp_greedy` with `LLAMA_GREEDY_FA=0`: CPU flash
  attention rounds the queries to f16, which the NVFP4 key / value rounding amplifies. The sparse layers' `IndexerTopK` rows are
  [rounded | raw] keys (`nvfp4`), so block means follow transformers (the mean of raw keys), not llama.cpp. Tiny assets: artifact
  `models/tiny-kolibri11-issue-192.tar.gz`.
  On a GPU (#259) the tiny Kolibri 1.1 models are fragile under f16 GEMMs: NVFP4 rounding steps amplify them into flipped indexer picks in
  prompt-sized passes (1.2 logits on a 37-row pass, 1e-3 with `matrix_f16` off), so `ExtendedFamilyServingTests` runs them with f32 GEMMs.
  Real-model GPU checks: teacher-force the GPU on the CPU trace's ids (`SHARPLIGHT_TRACE_IDS` + `SHARPLIGHT_TRACE_LOGITS`, deficit of the CPU's token).
  GigaChat4 (#191, docs/model-support.md section 34): tiny models from `mk_tiny_remote_code.py gigachat4` (stage the repo files in
  `$TINY_SOURCE_DIR/gigachat4/` where the HF token is expired) and `mk_tiny_gigachat4_gguf.py`; real-weight references by cutting the GGUF
  (`truncate-gguf-remote.py <local dir> main <file> <out> 0 --select-layers ... --experts E`) and `tools/gigachat4-gguf-to-hf.py` (streams f32
  tensors; /tmp on fedora-ws is a quota-limited tmpfs, write to ~/scratch). A model larger than MemAvailable runs on the CPU mapped: the planner
  counts weights the CPU uses in place from a mapped file (`IComputeDevice.UsesMappedWeightsInPlace`) against the physical RAM, copies and
  states against MemAvailable, and `PlacementPlan.Describe` warns when decoding will page (#154); `--gpu-mem` on the CPU caps all bytes.
  The GPU variants of `HubSweepFamilyServingTests` and `RecurrentRollbackTests` run on CUDA with `SHARPLIGHT_TEST_PROVIDER=cuda` (#200).
  The NextN draft head (#201): `mk_tiny_gigachat4_mtp.py <tiny-random-gigachat4> <out>` adds the MTP layer and its reference drafts (the
  remote code builds none); the tiny assets are artifact `models/tiny-random-gigachat4-mtp-issue-201.tar.gz`.
  Its GPU speculative case runs one slot (#284): steps of several sequences round differently on tensor-core GEMMs and flip near-ties of the
  sparse indexer (repeated prompt tokens give nearly equal scores), even between plain runs with other slot counts. Such a flip shows as a
  token with a healthy margin either way; find the tie in transformers' top-k margins before bisecting kernels.
- A tiny random checkpoint that passes on the CPU but misses its GPU logit check by a lot on both NVIDIA providers may just be fragile:
  router / indexer top-k near-ties that f16 GEMM inputs flip. First run `tests/Sharplight.Families.Tests/tools/f16_robustness.py <dir> <n>`
  (transformers with f16-rounded Linear weights and inputs). If its `rel` is large, pick another `TINY_SEED` / `TINY_WEIGHT_STD`. Vulkan on
  llvmpipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`, f32 GEMMs, no tensor cores) runs the GPU lowering without a GPU.
  A real-weight cut whose greedy reference has one sub-0.01 margin: list that step in the case's `GpuNearTies`. The GPUs then check it
  teacher-forced, and the step may pick a token within 0.01 of the top (#219). To find such a step, `--trace` with `SHARPLIGHT_TRACE_IDS`
  prints every step's gap. Small f32 matmuls (MoE routers) switch from the SIMT GEMM to split-f16 by the rows per pass, so `--batch` /
  `MaxBatchTokens` can move a near tie.
- `IModelImporter.Format` must be unique: `ModelImporterCatalog` keeps only the last importer per format name (#851: a second "gguf" importer
  dropped `GgufImporter` from every host). Importers sharing a container claim files through `Priority` + `CanOpen`, under a name of their own.
- Vision towers (mmproj): `ClipGgufMapping` maps each `clip.projector_type` onto the canonical `VisionParameters` keys that
  `VisionTowerGraph` / `VisionPreprocessor` / `Qwen35Multimodal` interpret; a new projector is usually a table entry plus a few keys.
  Without `LlmLoadOptions.ImageTokens.MaxTokens` the image bound is the tower's `max_pixels` where that is below 1024 tokens, else 1024
  (`VisionEncoder.TokenBound`, #145); tests that pin a token count against a reference processor need no explicit limit for such towers.
  Tiny VL checkpoints are compared with transformers in `TinyQwenVlImageTests` (references written by the tools scripts named in
  docs/model-support.md 8.3; the GGUFs come from llama.cpp HEAD's converter, which stores some projector weights in f16 regardless of
  `--outtype`, so round them in the reference too — but check the converted file's tensor types first: LFM2-VL's projector stays f32).
  Bidirectional attention over an image's rows (Gemma 3, mmproj key `image_attention`; #98) goes through CachedAttention's `lookahead` input
  (`InputRole.AttentionLookahead`, symbol `A`: 1 = no row looks ahead, plain kernels; T = the pass has image rows: `fa` / `fe` / Metal `fm` (#718) / the native CUDA
  prefill kernel with the per-row key limit where the plain pass would run flash, else the per-(head, query) kernel; #106, `LookaheadAttentionTests`);
  every caller of a graph with that input must bind `A`. `bidirectional_sliding` (Gemma 4 12B / 26B-A4B / 31B, set per file by the gemma4v
  mapping from the projection width; #104) gives the lookahead to the sliding-window layers only, the full layers stay causal.
  `gemma4uv` (#867, Google's QAT GGUF mmproj) has no blocks: `PatchScale` 3 (48-pixel patches), `vision.patch_input_norm` on the raw patch rows;
  reference `tests/Sharplight.Vision.Tests/tools/gemma4uv_reference.py`, real-file test `Gemma4UnifiedVisionTests` (files in `~/models/gguf/gemma-4-12b-it-qat-q4_0` on 68a2a82ba96a, fedora-blackwell and the Mac mini; Metal: #881).
  Its audio half `gemma4ua` (#882) is chat audio input from the same mmproj (no encoder: 640-sample frames, RMS norm, projection; tower `waveform-frames`):
  `DecoderAdapter` takes a chat audio tower from the `mmproj` source too; `AudioPromptLayout` (keys `audio.chat.*`) gives its `<|audio>` rows `<audio|>` layout,
  template-rendered `<|audio|>` markers and causal audio rows (explicit `PromptLookahead`); `Gemma4UnifiedAudioTests`, refs artifact `refs/gemma4ua-audio-reference-issue-882.tar.gz`.
  Its greedy text has sub-0.2 near ties (#894: step 10 "The" / "a" is -0.0016 on AVX-512 VNNI, +0.062 on the `avx512` tier, 0.12 on AVX2, 0.19 with f32
  activations; #897: bit-identical across processes, the "+0.06 in some runs" were `SHARPLIGHT_CPU_ISA=avx512`, which drops VNNI), so it checks
  libmtmd's ids teacher-forced (deficit ≤ 0.3) and the free-running text only up to a divergence at such a tie.
  PaliGemma (`paligemma` HF import, #105): `image_attention` `prefix` puts the images first and makes the whole prompt one block through an
  explicit per-row lookahead (`MultimodalPrompt.Lookahead` → `SequenceInput.Lookahead` / `GenerationRequest.PromptLookahead`; the block's tokens
  and media key its cached KV blocks). transformers' sdpa path attends over the whole prompt when `token_type_ids` are missing — take causal
  references from the eager path. A block is never split (#148): prefix models get `LlmModel.PrefixPassRows` rows per pass (image + 512),
  the engine takes a block whole or waits, longer prefixes fail; with a window a block's rows still see the whole block (`look_back` in the
  kernels). Tiny models: `mk_tiny_paligemma.py paligemma-vl|paligemma2-vl` (`TOKENIZER_DIR` = a local copy of the ungated
  fal/paligemma-3b-mix-224), references `siglip_vl_reference.py`; real model `paligemma_reference.py` (needs pillow). Towers whose views differ in size
  (LFM2-VL tiles + thumbnail) go through `VisionPreprocessor.PatchifyViews`; the `hybrid` adapter (LFM2) takes a tower like `decoder`.
  `siglip_vl_reference.py` for LFM2-VL needs torchvision in the venv (`uv pip install torchvision` matching the torch build).
  `siglip_vl_reference.py` also writes each greedy step's runner-up and top-2 margin (`greedy_runner_up`, `greedy_margins`); the tiny image
  tests accept the runner-up at a near tie (margin < 2× the logit tolerance) and stop comparing there (#158). Older reference files without the
  fields compare strictly; regenerate them when a GPU flips a tie.
  LFM2-VL safetensors (`lfm2_vl`, #110) import into the same canonical tower as the mmproj; a learned position table resampled with
  dense weights (`bilinear_antialias`) must be imported as f32 (the resample is a MatMul with the table as activation; bf16 fails on the CPU).
  Pixtral / Mistral 3 (`pixtral`, #87): llama.cpp HEAD's mmproj converter drops every `language_model.*` tensor before it can copy the
  `[IMG_BREAK]` embedding of an HF-format checkpoint (`convert_tiny_mmproj.py` lets it through); the separator after every row but the last is
  `merger.row_separator.last` false, the rotary layout `interleaved`. HF `mistral3` towers (#132, `Mistral3VisionHfMapping`) permute q/k rows into
  that layout and resize like transformers (`resize.mode` `longest_edge`), not like llama.cpp. `llava` + pixtral (pixtral-12b, #206,
  `LlavaPixtralHfMapping`) reuses that tower; its config.json omits class defaults (`PixtralVisionConfig` / `MistralConfig` fallbacks in
  `Mistral3VisionHfMapping` / `HfConfig`). Real-checkpoint references: `pixtral_hf_reference.py` (f32 activations on bf16 weights), `PixtralHfVisionTests`. GGUFs without `tokenizer.ggml.add_bos_token` take
  their BOS default from the pre-tokenizer preset (`PreTokenizerPreset.DefaultAddBos`), which must match llama-vocab.cpp's per-pre `add_bos`
  (ggml-org's pixtral-12b lost its BOS before #132 and flipped a token).
  Hy4-flash (`hy_v4_flash` mmproj, #127, or HF `vit.*`: `HyV4FlashVisionHfMapping`, #480; model-support section 7): the `latent_decoder` takes towers with hyper-connections / Engram and runs
  M-RoPE (`rope.sections` + `rope.sections_interleaved` + `rope.sections_extra_time`: positions [T, 4], the 4th axis rotates by time as in
  llama.cpp's graph); image rows skip Engram and enter the later rows' n-grams as the image placeholder id (`engram.media_token`, #483: as
  transformers PR 50903, vLLM and SGLang; llama.cpp hashes the pad id). The sliding window counts cache rows, as in transformers, vLLM and SGLang;
  llama.cpp counts M-RoPE time positions. So libmtmd is the reference for the image embeddings only (`TinyHyV4FlashVisionTests`;
  tools/mtmd_image_embeddings.c), greedy ids come from tools/hy_v4_flash_vl_hf_reference.py `--hash-image-ids` (#477; 68a2a82ba96a has its venv
  `~/venvs/hyv4flash`: torch CPU + transformers at eb1d5db4).
  Real Hy4-flash tower / image chat (#481): `HyV4FlashVisionTests`, artifact `models/hy4-flash-mmproj-issue-481.tar.gz`; AtomicChat's GGUF needs
  `rope.dimension_sections` (`tools/gguf_add_int_array.py`; the copy on fedora-blackwell is `~/models/gguf/Hy4-flash-AD-mrope`). Image-prompt greedy traces:
  `sharplight ... --image F --trace out.json` against `mtmd_greedy` (`MTMD_GREEDY_*` env, teacher forcing as `SHARPLIGHT_TRACE_IDS`).
  Pooled indexer keys rotate at their first token's M-RoPE positions (#478): sparse layers of M-RoPE models keep `layers.N.indexer_position_cache`
  (f32 [ctx, 1, 4]) next to the indexer keys, read by `IndexerTopK` with `pool_rope_sections`; the reference script's `--index-topk 8 --suffix TEXT`
  gives the sparse regime (`Sparse_indexer_pools_rotate_at_their_M_RoPE_positions`).
  On 68a2a82ba96a a CPU build of llama.cpp HEAD bf062c6 is in `~/scratch/llama.cpp-head/build-cpu`.
  InternVL (`internvl`, #100): tiled towers with a class token run the trunk on S = patches + one class row per view (`trunk_order` /
  `patch_rows` inputs, symbol `S`); `resize.pass_order` `pillow` mirrors Pillow 11+'s pass order (torchvision is always horizontal first); set for the PIL-referenced towers (internvl, minicpmv, gemma3, idefics3, #139), not LFM2-VL. Gemma 3 vs llama-mtmd-cli (#253, `SiglipVlVisionTests`): llama.cpp letterboxes into the 896 square, transformers and the engine stretch, so compare on a pre-letterboxed image (identical text) — the stretched image diverges after 23 tokens by design. For
  real-model references use the GGUF files' own weights (`internvl_reference.py --gguf --mmproj`): ggml-org's files differ from the -hf release by
  f16 rounding, which InternViT amplifies to ~10 % in the embeddings. Chat templates that don't render image parts (string-only chatml, as in the InternVL3 / MiMo-VL GGUFs; probed by
  `ChatTemplate.TakesImageParts`) get the parts flattened into text with the tower's `ImageToken` by `ModelService` (#136).
  InternVL safetensors (`internvl` HF import, #137) give the same canonical tower; the -hf references (`internvl_reference.py` without
  `--gguf`) use the checkpoint's own weights, and images are always tiled (InternVLProcessor's defaults override `crop_to_patches` false).
  Releases (#138): `InternVlReleaseTests` in `~/models/gguf/internvl/<model>/`; InternVL 2.5 has no -hf repo, so `internvl_hf_config.py` writes the
  config dir from the GGUFs; 6B-ViT releases get `--vision-only` references (the tower in float32 needs ~35 GB RAM, the text model doesn't fit).
  InternLM2-text InternVL 2.5 (2B / 26B, #147): llama.cpp's converter fails on OpenGVLab's checkpoints, use
  `convert_internlm2_internvl.py`; big GGUFs on the CPU need llama-mtmd-cli `--no-repack` (repacking copies Q4_K weights into anonymous memory).
  Text models larger than MemAvailable (InternVL3-78B Q4_K_M, InternVL3-38B BF16 split files in `InternVL3-38B/BF16/`, #151) load on the
  plain CPU slot (#154); with ~40 GB available both engines stream the 65 GB BF16 weights from disk (~25 min per image in llama.cpp, ~15 in the engine).
  MiniCPM-V 4.6 (`minicpmv4_6`, #101): the ViT merger after one trunk layer halves the grid (symbol `P`, inputs `vit_merger_spans` /
  `merged_window_spans`; patches nested by 4×4 then 2×2 window); NaViT position buckets (`position_embedding.interpolation` `bucket`); llava-uhd
  slices, overview first. References: transformers' AutoProcessor takes the torchvision image processor once torchvision is installed (its resize
  differs from Pillow's) — pass the PIL one (`minicpmv_reference.py`); llama-mtmd-cli turns `enable_thinking` on, so force it off in a template copy
  (`--chat-template "$(cat file)"`) to compare with the engine's default.
  Its safetensors (`minicpmv4_6`, #142, `MiniCpmV46HfMapping`) import into the same canonical tower as the mmproj (`MappingTests` checks the tiny
  ones bit for bit); `downsample_mode` 4x in config.json drops the ViT merger (the test loads a symlinked copy with that config).
  On a real GPU the 16x tower amplifies the f16 activation copies of the tensor-core GEMMs on 896×448 (1.9e-2 vs transformers; transformers
  itself moves 1-2e-2 with f16-rounded Linear inputs, `minicpmv_f16_sensitivity.py`), so that case allows 3e-2 (#260, model-support "MiniCPM-V 4.6 on a real GPU").
  MiniCPM-V 4.7 (`minicpmv4_7`, #140): 4.6 plus canvas M-RoPE positions (`image_positions` `canvas`, `MiniCpmVCanvasPositions` mirrors
  transformers' `get_rope_index`, torch's float32 linspace included). llama.cpp HEAD positions the separators and following text differently, so
  transformers is the reference (its 4x text diverges from llama.cpp's); the tiny GGUF needs the converter's `--no-mtp`.
  4.7 safetensors (#258) go through `MiniCpmV46HfMapping` too (model type → `image_positions`); real-model references and a tiny
  Qwen3.5-MoE-text checkpoint (the 35B-A3B layout) are artifact `models/minicpmv47-hf-assets-issue-258.tar.gz`. On an RTX 4090 the Vulkan tower's f16 GEMMs flip one near tie of
  the 16x 448×448 text (step 36), allowed by `MiniCpmVVisionTests.GpuTie` (#296).
  LFM3-VL (`lfm3vl`, #109): convolution layers read their 3×3 neighbours through the `conv_neighbors` input (patches stay in merge-window order).
  Real-model references come from the release's own remote code (`lfm3vl_reference.py`): transformers 5.24's native `lfm3` drifts by ~0.1 logits
  past the 256-row sliding window (llama.cpp and Sharplight match the release code), and HF `generate` applies generation_config.json's
  repetition_penalty, so take plain greedy from argmax of forward passes. Tests rendering a chat template must pass the tokenizer's BOS string to
  `ChatTemplate` (templates that write `bos_token` themselves, LFM3) as the serving path does; `""` silently drops it.
  LFM3-VL safetensors (`lfm3_vl`, #155, `Lfm3VlHfMapping`) give the same canonical tower; the release keeps its image processor settings only in
  `processor_config.json` (`image_processor`), and the test assets (tiny checkpoint, moon image, references) are artifact `models/lfm3-vl-assets-issue-109.tar.gz`.
  Inkling 2 (`inkling2v`, #129): unresized images padded with pixel −1 (`resize.mode` `pad`), the class row through the trunk-order inputs
  (`ClassRowPerView` also covers an untiled tower without output layout), `rope.layout` `pairwise`. Tiny mmproj files may lack `clip.use_gelu`,
  so a projector's `DefaultActivation` must be the checkpoint's own. llama.cpp's f16 / bf16 matmuls round activations (3e-3 / 1.3e-2 relative
  rms on this tower): compare towers with transformers in float32 on the mmproj's weights (`inkling2_vision_reference.py`) and with libmtmd's
  embeddings (`mtmd_image_embeddings.c`) only loosely. A 12-layer cut of the text model gives no usable text with an image, in llama.cpp neither.
  Kimi (`kimivl` / `kimik25` / `kimik31`, #131): image rows into `latent_decoder`; `resize.mode` `navit` (navit towers compile for twice the token
  limit, `PaddedTokenBound`), `rope.layout` `alternating` for Kimi-VL (llama.cpp's converter leaves its q / k unpermuted, and llama.cpp's own kimivl
  graph is wrong there and in its grid resampling: compare Kimi-VL with its remote code, not llama-mtmd-cli). Tiny checkpoints: `mk_tiny_kimi_vl.py`
  writes the published layouts from transformers' native `kimi_k25` (whose `save_pretrained` does not reverse the weight conversion correctly).
  K3.1's prompt (#167, `image_prompt` `kimi_k31`): the template's plain-text placeholder is swapped for `image_token` in the prompt text
  (`VisionParameters.WithImageTokens`) and the layout writes `image WxH` (original size) through `MultimodalContext.EncodeText`; compare layouts with
  `mtmd_prompt_ids.c` (libmtmd chunks, image rows as -1).
  Real K2.5 / K2.6 / K3.1 towers (#169, `KimiVisionTests.Kimi_real_tower_matches_references`): tower only, next to a 1-layer width-7168 stub text
  GGUF (`mk_kimi_stub_text_gguf.py`); assets in artifact `models/kimi-real-towers-issue-169.tar.gz`. libmtmd is 3e-3 to 1.4e-2 off on these towers
  (f16 GELU table, outlier tokens on K3.1): the float32 references are `kimi_k25_gguf_vision_reference.py` / `kimi_k31_gguf_vision_reference.py`.
  Kimi safetensors (#168, `KimiVisionHfMapping`): published `wqkv` rows are `alternating` as stored; native `kimi_k25` q / k rows are un-permuted
  (`PermuteForRope` inverse). `mk_tiny_kimi_vl.py --native` writes the native-name K2.5 copy and the K3.1 tower paired with the K2.5 text model
  (artifact `models/tiny-kimi-vl-hf-issue-168.tar.gz`).
  Llama 4 (`llama4`, #130): the engine follows transformers, not llama.cpp HEAD (its pixel shuffle transposes each view's tokens, tanh GELU,
  no tile separators, llava-uhd tiling); HEAD's converter writes the blocks' `post_attention_layernorm` as `attn_post_norm` (read as ln2).
  Scout end to end (#166, `Llama4ScoutTests`): the full 65 GB Q4_K_M runs mapped on the CPU (text decoder token-identical to llama.cpp,
  image descriptions pinned); the image path is checked on a 4-block / 2-expert cut (`truncate-gguf-remote.py ... 4 --experts 2`) against
  `llama4_scout_reference.py` (transformers f32 on the cut's dequantized weights). Cut, PNGs and references: artifact
  `models/llama4-scout-cut-issue-166.tar.gz` (its files belong in `~/models/gguf/Llama-4-Scout-17B-16E-Instruct/`).
  Llama4ImageProcessor needs torchvision (`~/venvs/llama4` on fedora-blackwell: torch 2.11 CPU + torchvision 0.26 + transformers 5.24) and
  computes the resized side in a float32 tensor when the canvas is smaller than the image (one pixel less at times; `Llama4Canvas` mirrors it).
  Real towers whose text model is too big are tested tower-only (`Llama4VisionTests`: `GgufImporter.Open(mmproj)` → `VisionTowerGraph.Build`
  → `VisionEncoder.Create`) against `llama4_reference.py` on the mmproj's weights.
  MiniCPM-V perceiver resampler (`resampler`, #141; 2.5 / 2.6 / 4.0 / 4.5, `MiniCpmVResamplerTests`): the engine follows the HF processor
  (`<image_id>i</image_id>` for minicpmv_version ≥ 3, which llama.cpp omits; 2.5's Idefics2 tower reads packed views as one patch row:
  `bucket_row`, llama.cpp uses 2-D buckets), so compare end to end with `mtmd_greedy.c` (raw prompt text with the image id before `<__media__>`),
  not llama-mtmd-cli. MiniCPM-V 4.0's image rows are scaled by the text embedding scale (`embeddings.text_scaled`). openbmb's remote code runs in
  `~/venvs/minicpmv` on fedora-blackwell (torch 2.6 CPU, transformers 4.51), sandboxed (`env -i … HF_HUB_OFFLINE=1`); MiniCPM-V-2_6 is gated, the
  MiniCPM-o-2_6 code has the same processor and tower code (its placeholder ids equal V-2.6's). The Mac mini has the o-2.6 GGUF pair, its references, the remote
  code (`~/scratch/minicpmv-stage/MiniCPM-o-2_6`) and the venv too (#779); the CLI's `--trace` with `--image` needs `--mmproj` for openbmb's `mmproj-model-f16.gguf`.
  Their safetensors (`minicpmv`, #172, `MiniCpmVResamplerHfMapping`): text model by config `version`, image rows unscaled (`text_scaled` false, unlike
  the GGUF); `MappingTests` checks the tiny ones against the mmproj bit for bit (artifact `models/tiny-minicpmv-resampler-assets-issue-172.tar.gz`).
  Real-checkpoint references: `minicpmv_resampler_hf_reference.py ... --cache` (68a2a82ba96a venv `~/venvs/minicpmv`: torch 2.6 CPU, transformers 4.51, + soundfile /
  librosa / torchaudio for MiniCPM-o; MiniCPM-V-4 / -4_5 / Llama3-V-2_5 / MiniCPM-o-2_6 in `~/models/hf`, refs artifact `refs/minicpmv-hf-references-issue-773.tar.gz`).
  MiniCPM-o 2.6 (`minicpmo`, #773) imports through the same mapping, `tts.*` skipped; its `apm.*` / `audio_projection_layer.*` map onto the pooled
  Whisper tower (#780, `MiniCpmVResamplerHfMapping.Audio.cs`; tower-only test assets: artifact `models/minicpmo26-audio-tower-issue-780.tar.gz` into `~/models/hf`).
  MiniCPM-o audio (#171, model-support section 7 "MiniCPM-o audio tower"): openbmb's audio GGUF shares `general.architecture` `whisper` with whisper.cpp
  files; `IGgufArchitectureMapping.ForLayout` lets `WhisperGgufMapping` hand it to `MiniCpmoAudioGgufMapping` (use the same hook for other shared names).
  Chat audio input (#777, model-support section 7 "MiniCPM-o audio chat"): the audio GGUF is the `audio` auxiliary source (`AuxiliaryRoles.Audio`, auto-found by
  `GgufImporter.FindCompanions` in `audio/` or as `*audio*.gguf` beside the text GGUF); `DecoderAdapter` merges its keys / filter bank / `audio.*` weights and adds the
  `audio_encode` graph, `LlmModel.CreateAudioPrompts` → `AudioPrompts` (an `IMediaEncoder`), `ChatPart.FromAudio` / OpenAI `input_audio`. openbmb's `chat(do_sample=False)` is
  3-beam search with repetition penalty 1.2: greedy references need `num_beams=1, repetition_penalty=1.0` (`minicpmo_audio_chat_reference.py`).
  Front ends (#846): CLI `--audio` (one-shot via engine + `ModelService`, `AudioChat`) / `--audio-tower`, `run --audio` and `/audio FILE`, `serve` key `audio=`;
  Studio `ModelCapabilities.AudioInput` + WAV attachments (`AudioCompanion`); `ServingChatClient` maps `audio/*` `DataContent`; Hub selects `audio/*.gguf`
  (`ModelSelection.AudioPath`). Part order is text then recordings (the checked `chat` layout).
  MiniCPM-o 4.5 token2wav (#781, model-support section 12.5): `MiniCpmoToken2WavImporter` opens openbmb's `token2wav-gguf/` set as `minicpmo_token2wav`
  (a decode-only `IAudioCodec`; the voices are prompt caches in `voices/<name>/*` attachments). Graph inputs with a symbolic axis must be time-major (only the
  outermost dim may be symbolic), so the cache K / V are passed as [rows, heads, 128]. `RelativeAttention` needs as many queries as keys: queries go first,
  padded with the cached keys, then a shifted distance table and a Gather of the first T rows. The Mac mini has the GGUFs and `assets/token2wav` in
  `~/models/gguf/MiniCPM-o-4_5/`. References: `tests/Sharplight.TextToSpeech.Tests/tools/make_minicpmo_token2wav_reference.py` (`~/venvs/diffusers` + einops /
  onnx / onnxruntime; the minicpmo-utils sdist src, with stepaudio2 imported without its `__init__`); artifact `refs/minicpmo45-token2wav-ref-issue-781.tar.gz`.
  `AudioTowerLayers` applies `p.Activation` to the encoder MLP: towers whose projector activation differs (MiniCPM-o: ReLU) pass `p with { Activation = "gelu" }`.
  Qwen2.5-Omni (#869, model-support section 7 "Qwen2.5-Omni thinker"): `Qwen25OmniHfMapping` (thinker only; talker / token2wav skipped) with the chat audio
  tower `whisper-chunked` (`ChunkedWhisperAudioEncoder`: 2-s chunks in 204-frame slots, ≤ 15 per pass). `audio.chat.marker` may be several special tokens,
  and `AudioPrompts.WithAudio` keeps M-RoPE `PromptPositions` of an image request (shifts later rows). References `tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py`
  (Mac mini `~/venvs/diffusers`, fedora-blackwell `~/venvs/audioref` (needs Pillow + torchvision for the processor); `--bf16` runs the 3B in ~9 GB, the 7B in ~22 GB),
  checkpoints `~/models/hf/{Qwen2.5-Omni-3B,Qwen2.5-Omni-7B,tiny-random-qwen2_5-omni}` (both real ones on fedora-blackwell, #965; artifacts in section 7).
  Video (#964): `VideoInput` (decoded frames + fps + optional audio track) → `VisionPreprocessor.ProcessVideo` (one slice per 2 frames) → `Qwen35Multimodal`
  (vision keys `video.*`; `IMultimodalArchitecture.Assemble` with videos: `ImageIndex` counts images, then every video's slices); audio in video leaves
  `<|AUDIO|>` rows that `AudioPrompts.WithVideoAudio` fills, and transformers' chunking can split a slice (`ImageMedia` sub-ranges). Reference
  `qwen25_omni_reference.py ref ... --video-frames N [--audio-in-video]` (fedora-ws `~/venvs/ppocr`), artifact `models/tiny-random-qwen2_5-omni-issue-964.tar.gz`.
  Its token2wav (#870, section 45.2): open the release folder's `spk_dict.pt` (`Qwen25OmniToken2WavImporter`) → decode-only `IAudioCodec` `Qwen25OmniToken2Wav`
  (DiT flow + BigVGAN; voices from `spk_dict.pt`, whose `bos_token` ints the importer does not read yet). References `tests/Sharplight.TextToSpeech.Tests/tools/make_qwen25_omni_token2wav_reference.py`
  (`~/venvs/diffusers`; `make-tiny` writes `tiny-random-qwen2_5-omni-speech`), artifacts `models/tiny-random-qwen2_5-omni-speech-issue-870.tar.gz` / `refs/qwen25-omni-3b-token2wav-refs-issue-870.tar.gz`.
  openbmb's remote code pieces run without loading the model (`tests/Sharplight.Families.Tests/tools/minicpmo_audio_remote_check.py` execs the classes).
- DeBERTa-v2 / v3 (#196, docs/model-support.md section 38): disentangled attention is an optional last `Attention` input (f32 [T, H, 2W] c2p | p2c
  rows plus the `disentangled_index` attribute, `DisentangledAttention`; checked on RTX 4090 Vulkan + CUDA, #273). It runs on the CPU's tiled attention, which
  takes packed spans since #275 (`SHARPLIGHT_CPU_NO_TILED_SPANS=1` = the general path), and on GPU `fe` (`DIS_BIAS`, spans since #397; `SHARPLIGHT_ATTN_FE=0` = `fa`,
  `SHARPLIGHT_ATTN_DIS_FLASH=0` = `main`; CUDA and NVIDIA Vulkan, benchmarks §221, §225). `DebertaTests.Throughput` (explicit; GPU row alone: `-preEnumerateTheories
  -displayName '*vulkan")'`; `SHARPLIGHT_VK_PROFILE=2` prints GPU times, use them on a loaded host). Token
  classifiers get the `classify_tokens` graph. References: `Fixtures/make_deberta_reference.py` (Embeddings.Tests; fedora-blackwell venv
  `~/venvs/llama4`, transformers 5.24), real models in `~/models/hf/{deberta-v3-base,deberta-v3-xsmall,DeBERTa-v3-base-mnli-fever-anli,EdgeCoder-31M}`,
  tiny ones in artifact `models/tiny-deberta-v2-issue-196.tar.gz` (into `~/models/hf`); the conv-layer / split_by_punct tiny models and
  deberta-v2-xlarge (safetensors) of #276 in `models/deberta-v2-conv-issue-276.tar.gz`; its legacy (non-zip) `pytorch_model.bin` loads too since #772
  (`MaxPickleBytes` bounds only the legacy pickles, read from a growing window of the file start; storages through the mapped view, no 2 GB cap).
- Classification (#274, docs/model-support.md section 39): `ITextClassifier` / `IZeroShotTextClassifier` / `ITokenClassifier`
  (`Sharplight.Llm.Classification`) over `classify` / `classify_tokens`, scored and aggregated like the transformers pipelines; token offsets
  are found by matching decoded tokens in the text (`TokenOffsets`; the tokenizers have no offset mapping). References:
  `Fixtures/make_classification_reference.py` (Embeddings.Tests, `~/venvs/llama4`), which also writes the tiny
  `tiny-random-{bert,roberta,modernbert}-ner` models (tokenizers from `~/models/hf/{wikineural-multilingual-ner,roberta-base-go_emotions}`
  and `~/scratch/tok/modernbert`); assets in artifact `models/classification-issue-274.tar.gz`. Checked on RTX PRO 6000 Vulkan + CUDA (#281). HTTP `/v1/classify{,/zero-shot,/tokens}`.
- GLiNER (#771, docs/model-support.md section 44): `GlinerImporter` (gliner_config.json folders, DeBERTa backbone through `DebertaV2HfMapping`,
  the backbone tokenizer from a sibling folder / the HF cache) → `encoder` + `GlinerSpanHead` (`extract_entities`, one text per pass, 64 type rows)
  → `IEntityExtractor` / `POST /v1/classify/entities`. References `Fixtures/make_gliner_reference.py` (68a2a82ba96a venv `~/venvs/gliner`:
  gliner 0.2.30, torch CPU; `--tiny` writes the tiny models); models in `~/models/hf/gliner`, artifact `models/gliner-issue-771.tar.gz`.
  #833: catalog entries for the four v2.1 releases install the backbone's config.json + spm.model as a `besideVariantFolder` companion (sibling folder
  named like its repository; `ModelPuller`), Studio's Classify page has an *Entity extraction* mode, hosted `task` models without `task` detect
  `entity-extraction` / `token-classification` by graph (`TaskKindClients.DetectTaskKind`). The Mac mini has gliner_medium / _large + backbones in
  `~/models/hf/gliner` and gliner 0.2.30 in `~/venvs/gliner-pkgs` (`PYTHONPATH=~/venvs/gliner-pkgs ~/venvs/diffusers/bin/python make_gliner_reference.py ...`).
  Token-level models (#831, `span_mode` `token_level`, knowledgator gliner-multitask-*): `GlinerSpanHead.TokenScores` (output [W, 3·64]) and the
  host `TokenDecoder` port `EntityExtractorClient.DecodeTokens`; the Mac mini has `gliner-multitask-large-v0.5` and `tiny-random-gliner-token`
  (`make_gliner_reference.py --tiny-token <tiny-random-deberta-v2-v3>`) in `~/models/hf/gliner`, artifact `models/gliner-token-issue-831.tar.gz`;
  fedora-ws has both too (the full Hub snapshot with `model.{bf16,fp16}.safetensors` beside `pytorch_model.bin`: `GlinerImporter.CheckpointFile` picks one file).
  Bi-encoders (#832, section 44.1): label encoder in the checkpoint → `gliner.labels.*` weights + metadata, graph `encode_entity_types`,
  `extract_entities` takes `type_embeddings` [64, D]; no LSTM for bi-encoders (gliner never runs it); `IEntityExtractor.PrepareEntityTypesAsync`
  caches type embeddings. fedora-blackwell has the venv `~/venvs/gliner` too; run the reference script from `~/models/hf/gliner` (the tiny
  bi-encoder names its label encoder by folder); gliner-bi-small-v1.0 needs `all-MiniLM-L6-v2` as a sibling folder.
- AQLM stays codebook-quantized (#186, benchmarks §243): `WeightInfo.Codebook` (codes / codebooks / scales) next to the dense fallback bytes;
  `GraphBuilder.MatMul` emits `CodebookMatMul` for such weights (CPU `CodebookMatMulOp`, GPU `codebook.slang`: one kernel per tile of 1-8 rows, no branch per row, rows byte-equal to single-row products, #518 §243.4; from 9 rows `codebook_decode` writes the dense f16 weight into arena scratch for the dense GEMMs (`MatMulPlan.GemmOnly`), CPU from 24 rows panels through `MatMulOp`'s `WeightRowDecoder`, #519 §243.5. Never round through `f16tof32(f32tof16(v))` in a kernel: RADV drops it, use `cb_round`). Views that change the shape,
  row slices, stacks and concatenations drop the form (dense products); a new `new WeightInfo { ... }` copy of an importer weight must carry
  `Codebook` like `InputOrder`. The dense bytes come from `CodebookWeight.ToDense` (`CodebookWeightSource`); packages store such weights only as the
  codebook form (`WCBK` section, #521), so use `ModelDefinition.WeightBytes` / `PackageInfo.ParameterCount` instead of summing `Weights`. `SHARPLIGHT_AQLM_DENSE=1` = dense only. CPU (#520, §245): `CodebookKernels` decodes in registers up to 4 rows (row by row: verification steps must equal single rows), scratch above; f16 vectors load as value x 2^-112 and the activations carry 2^112. With more than two L3s (EPYC, #530, §245.1) decode products first read the codebooks once per L3 (64 KiB slices per cache counter) and split rows per cache; `SHARPLIGHT_CPU_CODEBOOK_WARM=1|0` forces it. Tests: `AqlmCodebookTests` (Families; synthetic checkpoints from
  `tools/mk-tiny-aqlm.py`, 68a2a82ba96a venv `~/venvs/aqlm`).
- Quantized HF formats decoded at import (AQLM, HIGGS, VPTQ, EXL2, EXL3, FP-Quant, SpQR) are checked bit for bit against `tools/*-reference-dense.py`
  (written to `<model>/sharplight-reference/dense.safetensors`) and end to end by `DequantizedCheckpointParityTests` (perplexity within 3 % of
  `tools/dequantized-parity.py <mode>-dense`; runs on CUDA with `SHARPLIGHT_TEST_PROVIDER=cuda`). SpQR (#23): spqr_quant JIT-builds its CUDA
  extension on import (needs `nvcc` and the venv's `ninja` on PATH); synthetic checkpoints: artifact `models/spqr-synth-issue-23.tar.gz` (into `~/models/hf/quant/`).
  EXL3 (#183): exllamav3 builds from source on fedora-ws in `~/venvs/exl3` (torch 2.11 cu130, `CUDA_HOME` = the 13.3 toolkit in `~/.infernity/vendor/toolchain/cuda-13.3.1`, `CC/CXX=gcc-15/g++-15`, `CPATH` = the venv's `nvidia/cu13/include` for cusparse, `-Wno-template-body`); its checkpoints and cuts: artifacts `models/exl3-checkpoints-issue-183.tar.gz` and (modules padded to 128, #412) `models/exl3-padded-cuts-issue-412.tar.gz` (into `~/models/hf/quant/`).
  exllamav3 renames modules (#419): fused expert banks become per-expert `experts.{e}.{gate,up,down}_proj` (gpt-oss with a bias each: `HfMoeFamilyMapping` stacks
  per-expert biases into `mlp.experts.{kind}.bias`), wide MLPs `X.slice.i` (joined in `HfExl3Weights`, widths `HfExl3Padding.TrimSlices`); the Gemma 4 cut: artifact `models/exl3-expert-cuts-issue-419.tar.gz`.
  #763: DeepSeek-V4 `attn.wo_a.slice.g` (older files `wo_a.g`) join by rows; quantized token embeddings (`X.trellis` + `X.signs`) and n-gram tables
  (`X[.shard_i].trellis` + `head_bias` / `head_offsets`, exllamav3's own shard count) decode in `HfExl3Tables` (exllamav3 `ngram_codec.py`, bit-exact,
  references `tools/exl3-reference-tables.py <exllamav3 checkout> <dir>`, torch CPU); Hy4's Engram tensors come joined (`key_proj`, `norm_key` [S, H], ...).
  The n-gram tables are in `ngram_embedding.safetensors`, outside the index: `truncate-hf-remote.py --extra-file ngram_embedding.safetensors`. turboderp's
  `sc_*` branches bundle Inkling 2's DSpark drafter (vLLM's `mtp.safetensors` form, config `mtp_config`: top-level `fuse_weight`, `mask_embed`, `norm.weight`,
  `markov_head.*` rnn_hidden head, `layers.N.*` with `k_proj_ctx` / `v_proj_ctx`; exllamav3 `inkling2_loop_mtp.py`); `Inkling2HfMapping` skips it for
  the target, Hy4's `model.dfly_layers.*` were skipped already. Cuts: artifact `models/exl3-table-cuts-issue-763.tar.gz`; the Inkling 2 cut with
  the drafter kept: `models/exl3-inkling2-sc-drafter-cut-issue-822.tar.gz` (`Exl3TableTests.Inkling2BundledDrafterImports`).
  #918: the drafter opens as `<target dir>/mtp.safetensors` (also when the file does not exist and the drafter is bundled in the shards) and maps
  to canonical `dflash` in `Inkling2DsparkHfMapping` as llama.cpp's `convert_hf_to_gguf.py --dspark` does: softmax'd `fuse_weight` rows as
  `layers.N.context.mix` / `markov.context_mix`, `mask_embed` tiled to block-1 rows, w1 cut to `unpadded_vocab_size`, `hidden_out` folded into the
  target's unembed as `markov.w2` (+ bias; ~2 s at Inkling-2-Mini size), target `embed_norm` as `embedding_norm`, `target_layers` = layer-visit ids.
  Tiny case: `mk_tiny_inkling2.py ~/models/hf 3 wide` (hidden 192: llama.cpp's DSpark graph asserts `2 + 2*64 <= n_embd`), then
  `mk_tiny_inkling2_dspark.py` (mtp + bundled folders, llama.cpp's GGUF) and `inkling2_dspark_reference.py <llama.cpp b12774 bin>` (llama-server -v
  proposals); artifact `models/tiny-inkling2-dspark-issue-918.tar.gz` (into `~/models`). The wide target damps by sqrt(64/HIDDEN) and uses seed 3:
  undamped / other seeds it is chaotic and transformers, llama.cpp and the engine diverge.
  `tiny-random-inkling2-small` has a 3.3e-5 greedy tie (5-token prompt of `InklingFamilyServingTests`, step 1: 470 / 953) that NEON flips between
  batched and single runs (#984): that test stops comparing a sequence at a flip to the runner-up below 5e-3, like the GPU near-tie checks.
- Marlin / AWQ exllama references (#184): `mk_tiny_quantized_formats3.py` / `hf_quant_reference_marlin.py` / `hf_quant_reference_exllama.py`
  need vLLM's CUDA ops; act-order Marlin only exists up to vLLM 0.11 (0.34 dropped `desc_act`). 68a2a82ba96a has `~/venvs/vllm-actorder`
  (vllm 0.11.0 + autoawq 0.2.9 `--no-deps`, works on sm_120) and `~/venvs/vllm` (0.34). The tiny checkpoints with references: artifact
  `models/tiny-marlin-exllama-issue-184.tar.gz` (into `~/models/hf/quant/`). `QuantizedImportTests` / `QuantizedFormatsImportTests` run their GPU
  cases on `SHARPLIGHT_TEST_PROVIDER` (tests/Shared/TestGpu.cs), so `=cuda` checks them where Vulkan is unavailable.
- Re-quantizing packages (#44, #245): `sharplight-convert quantize <slm> -t q4_k` (`PackageQuantizer`, rows by `CpuWeightRequantizer`) is
  byte-identical to `llama-quantize --pure --allow-requantize`; `-t Q4_K_M` (mix names, `--mix` for names that are also types such as
  q6_k / q2_k / iq4_xs) applies `llama_tensor_get_type`'s rules (`QuantizationMix` / `QuantizationMixRules` on canonical names) and
  `--imatrix` (llama-imatrix GGUF or `.dat`, `ImportanceMatrixFile`) ggml's importance-weighted encoders. Checked byte for byte against
  llama.cpp HEAD's llama-quantize on Qwen3-0.6B Q8_0 (Q2_K..Q6_K mixes, IQ4_XS, imatrix Q4_K_M / Q3_K_M / Q4_0 / Q2_K / IQ4_XS; #308: the IQ1 / IQ2 / IQ3
  mixes with imatrix, type plans of all mixes, the 70B rule on an 80-layer Llama-3-70B-shaped checkpoint; #320: per-architecture rules and
  `tensor_allows_quantization` exclusions (`QuantizationExclusions`) keyed on `general.source_architecture`, plans of all mixes on the tiny
  GLM-5-Next models and Raon-1-mini-preview Q4_K_M; #339: NextN blocks `mtp.layers.N` are llama.cpp's `blk.<trunk + N>` (`LlamaLayer`,
  `Layers` = trunk + MTP = `n_layer_all`), checked on tiny glm4moe GGUFs from `tools/parity/make_glm4moe_nextn_gguf.py`; compare with `tools/parity/quantize_plan_compare.py <llama-quantize --dry-run log> <--dry-run --list log>`; #340: f32 rows that fit no block nor fallback become f16 as in llama.cpp, bf16 stays bf16; #346: the sparse indexer's key projection (GGUF `indexer.attn_k`) is attention k as in llama.cpp's substring match;
  compare the mixes whose names are also types with `-t q2_k --mix` — plain `-t q2_k` is `--pure`). The grid formats (iq1_s .. iq3_s) are
  encoded by `Quant.QuantizeRow` only (`IsGridFormat`; iq2_xxs / iq2_xs / iq1_s need importance, `RequiresImportance`), tested by `GgmlQuantizeIqTests`
  (`make_quantize_reference.c --iq`); iq1's tie order follows glibc ≥ 2.39's stable qsort. `Quant.Quantize`
  holds the ggml encoders (reference + `_impl` with importance; `Quant.QuantizeRow` is llama-quantize's call: iq4_nl without weights
  searches scales, unlike `quantize_row_iq4_nl_ref`), checked by `GgmlQuantizeTests` / `GgmlQuantizeExtTests` (fixtures from
  `tests/Sharplight.Cpu.Tests/Fixtures/make_quantize_reference.c [--ext]`, built against ~/scratch/llama.cpp's ggml-quants.c).
  `PplBench --provider cpu` measures perplexity without a GPU. CUDA and Vulkan prompt steps agree with it on every target type (#246 / #452, benchmarks §220 / §255; int-dot decode steps move it by up to 0.44 %); to
  compare quantized packages across providers, run the CPU with `SHARPLIGHT_CPU_INT_DOT_EXCLUDE=. SHARPLIGHT_CPU_INT_GEMM=0`, because its
  default 8-bit activations move small models' perplexity by up to 0.5 %.
  `sharplight-convert imatrix <slm> -f text.txt` (#319, `ImportanceCalibration`) is llama-imatrix on the engine: `DeviceOptions.MatMulInputStatistics`
  on a CPU device makes the lowering add a `MatMulInputStatsOp` before every MatMul / MatMulId (f32 sums in llama-imatrix's order; nothing
  is added without it), `ImportanceMatrixFile.Save` / `ToGgufName` write llama.cpp's GGUF imatrix; `quantize --calibrate text.txt` runs it in
  process. On Qwen3-0.6B Q8_0 (40 chunks of `~/scratch/i245/calib.txt`) the counts equal llama-imatrix's, layer 0's first products match to
  6e-7 and deeper ones drift (median 5e-4) with the two engines' 8-bit activation rounding; llama-quantize reads the file and gives the same
  IQ2_M bytes as `quantize --imatrix` with it.
  GPUs (#338): `imatrix` / `quantize --calibrate` take `--device cuda:0|vulkan:0`; the shared lowering (`GraphLowerer.InputStatistics.cs`,
  `input_stats.slang`: one thread per column, rows in order, so only the activations differ) adds a launch before every collected product
  into per-weight `BufferKind.State` buffers (`KernelProgram.InputStatistics`, no `StateDefinition`, untouched by state resets), which
  `MatMulInputStatistics.Flush()` (also segment dispose) downloads, adds and zeroes — call it before reading `Entries`. With collection on,
  `ReadersUseCopy` is false and the MoE sorted f16 store is off, so producers keep writing the f32 rows the stats read. Metal collects too (#569; sums read in place from shared storage).
  Device buffers cost 8 E K + 4 E bytes per weight (large for big MoE banks; the placement does not count them). Checked on CUDA
  (RTX PRO 4500, Qwen3-0.6B Q8_0 and granite-4.0-h-tiny Q8_0, 8 chunks): counts equal the CPU's and llama-imatrix's (MoE: routing near-ties
  move ~0.3 % of expert items, as CPU vs llama-imatrix), with f32 GEMMs on both engines values agree to a median 2e-5, by default ~2e-3
  (the providers' activation rounding); IQ2_M from the GPU file differs from the CPU file's in 0.34 % of bytes, as CPU int-dot vs f32 does.
  Vulkan (#400, RTX PRO 6000, same two packages): the same result (Qwen3: counts equal, median 2e-3; granite: 0.34 % of expert items moved,
  totals equal, plain tensors median 2e-3, per-expert means 3e-2 with the moved items;
  f32 paths on both engines: Qwen3 1.7e-5, granite 1.4e-4 with 0.013 % moved; the tests also pass on RADV).
  Recurrent / hybrid names (#401): `GgufLayerNames` inverts the recurrent mappings' per-layer tables by
  `general.source_architecture` (`ssm_in` / `ssm_out`, LFM2 `shortconv.*`, RWKV `time_mix_*`, delta-net `ssm_*` / `attn_qkv`; `linear_attention.out`
  is `ssm_out` in Qwen3.5 / GigaChat4, `attn_output` in Kimi-Linear-style hybrids); `quantize --imatrix` maps entries through the package's own weight
  names (`ToCanonical(values, weightNames, arch, …)`). On granite-4.0-h-tiny Q8_0 the 368 entry names equal llama-imatrix b11177's.
  Fused tensors (#408): the GGUF importer records the per-layer tensors it split in `general.source_fused_tensors`
  (`CanonicalKeys.SourceFusedTensors`, `GgufFusedTensor`; per file, since Qwen3.5 files come fused and unfused), `Save` merges parts with equal
  statistics into the fused entry, `ToCanonical` gives it to each part without one of its own. Packages without the record: only the always
  fused qwen3next `ssm_ba` and plamo2 `attn_qkv` / `ffn_up` are merged. Names equal llama-imatrix's on tiny Qwen3-Next, PLaMo-2, Qwen3.5-0.8B (both forms).
  Non-recurrent mappings with tables of their own (#409) are in `GgufLayerNames.SpecificTables` too: decoder families' `LayerOverrides` (Grok's dense
  `ffn_*` = `mlp.shared.*`), Gemma 3n / 4 extras, the latent decoder's per-arch tables (`ArchitectureLayerTensors`), Zaya1, Inkling / Inkling 2, DeepSeek4;
  a new mapping with its own per-layer table belongs there and in `GgufLayerNamesTests.Architectures`.
  The pre-mainline `zaya` fork renumbers blocks (#413, `GgufLayerNames.BlockGgufNames` / `BlockCanonicalName` → `ZayaGgufMapping`): layer i's
  attention is `blk.2i`, its MoE `blk.2i+1`; `attention.v` is written under both `cca_val_proj1` / `cca_val_proj2` (same input), both read back into it.
- Sharplight.Video.Tests (BundledFfmpegTests) needs the bundled FFmpeg libraries in `native/ffmpeg/out/<rid>/` (gitignored, so needed
  once per checkout): without any of them it skips, but fails in CI (`CI` set) or with `SHARPLIGHT_REQUIRE_BUNDLED_FFMPEG=1` (#377). Fastest route for linux-x64:
  `multiclaude artifact get builds/sharplight-native-ffmpeg-9.0.2-linux-x64.tar.gz native/ffmpeg/out -x`
  (built by `native/ffmpeg/build.sh`; rebuild and re-upload when the FFmpeg pins in third_party/sources.json change).
  To build it yourself (~10 min): `ZIG=$(native/sharplight_audio/install-zig.sh ~/.local/share/sharplight/zig | tail -1)
  native/ffmpeg/build.sh linux-x64 --jobs 16` (needs cmake, ninja, a host cc (for nasm), pkg-config, python3-venv).
- CPU tiers: `SHARPLIGHT_CPU_ISA=scalar|v128|avx2|avx512|...` caps the kernels' tier (`CpuIsa`; `avx512` is AVX-512 *without* VNNI, the Zen 4 / 5
  default is `avx512vnni`, and the tiers' int-dot products round differently: check the CPU device's `isa` / `isa_detected` capabilities, the CLI's
  "capped by" note or `--trace`'s `devices` before calling a logit difference nondeterministic, #897); on these Zen hosts v128
  still has FMA3 and VEX encoding. To emulate a real pre-AVX x86 (unfused mul + add), run with `DOTNET_EnableAVX=0`.
  Run Sharplight.Cpu.Tests under `v128` and `scalar` too when changing CPU kernels.
  Paired-row kernels must sum each row exactly as their single-row form (`Simd.Dot4x2` = two `Dot4`s, `SimdDotTests`): callers pair rows and run an odd
  one alone, so a mismatch makes a row's product depend on its place in the pass (#916: split MoE banks were 1 ulp off on AVX-512 / NEON only).
  Helpers called per element / vector from an `AggressiveOptimization` kernel need `AggressiveInlining` (no PGO there, so the inliner skips
  mid-sized ones), else they are calls, into tier-0 code for a process's first few dozen runs (#884, §301.2). `System.Numerics.Complex` is
  `Complex<double>` in .NET 11 and its `*` is never inlined: write the product out (`FftPlan.Mul`). `DOTNET_JitDisasmSummary=1
  DOTNET_JitStdOutFile=f` lists what runs at tier 0; `DOTNET_TieredCompilation=0` shows whether a short benchmark is warm-up bound.
  `IFloatLanes.Max` is the IEEE form (`Vector256.Max`: NaN / signed-zero handling, several instructions); hot max loops use
  `MaxNative` (one `maxps`; channels-last pooling, #65 / benchmarks §153).
  Decode attention (T ≤ 2, #369 §194) splits by key range over all KV heads (`AttentionOp.Positions.cs`: contiguous `[hkv, d]` position
  rows, four positions per `Dot4x2` / `Axpy4`, one range per thread, parallel merge; `SHARPLIGHT_CPU_ATTENTION_BY_HEAD=1` = the old
  per-KV-head tasks). The single-op micro bench keeps K / V in L2 / L3; time decode attention as a model sees it (DRAM) with
  `BenchTests.AttentionThroughputLayers` (28 layers' caches).
  Tiled attention (#303, §171): prompt passes over an f16 cache convert the visible K / V rows to f32 once per pass
  (`SHARPLIGHT_CPU_NO_ATTENTION_CONVERT=1` = per task, as before); NEON runs by-lane `fmla` score / PV kernels (`AttentionOp.Neon.cs`;
  `SHARPLIGHT_CPU_ATTENTION_LANE_FMA=0` off, `=emulate` with `SHARPLIGHT_CPU_ISA=v128` runs them on x86). Bit-identical either way. On by default for every case: on
  N2 / M1 they win at T = 512 (1.3-1.8x over `=0`) and in the encoder, and tie at T = 1 (#337 table in §171).
  In `IFloatLanes` kernels write `TL.FmaBroadcast(a, p, c)`, not `TL.Fma(a, TL.Broadcast(*p), c)`: only the former folds the load into
  the FMA (`vfmadd231ps …{1to16}`); the struct broadcast costs a `vbroadcastss` per FMA (~30 % of the tiled attention kernels, #305 §176).
  At 512 bits its tasks hold up to two lane groups (32 query rows, `TwoLaneGroups`: 1.1-1.3x on Zen 5, #331 §237; `SHARPLIGHT_CPU_ATTENTION_LANE_GROUPS=1|2`).
  Op timings of < 100 µs move ±6 % with the JIT's code placement alone; compare several process forms before believing a small-case difference.
  Softmax probabilities use `VectorExp.ExpNonPositive` (arguments ≤ 0, ≤ 3e-7 relative, about half of `Exp`'s instructions); so does SiLU
  (`UnaryVectorLoops.SiluV`: e = e^-|x|, x / (1 + e) or x e / (1 + e); #376 §193.1, ~1.9x the old `Exp` form). The SiLU op, the MoE gated
  activation and the GEMM epilogue all go through `SiluV` and must stay bit-equal: change the three loops (`Silu`, `SiluTail`, `SiluRows`) together.
- CPU quantized matmuls: with `DeviceFeatures.IntDot` (8-bit activations) `MatMulOp` runs the int-dot rows below
  `MatMulOp.IntGemmMinRows` (16 on x86, 5 on the `sdot` tile, #351 §188; `SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS`) rows and the integer GEMM (`IntGemm/`, #80, benchmarks §150: quantized activation tiles x decoded
  u8 weight panels, VNNI / pmaddubsw tiles on x86 avx512vnni .. v128, a 4x8 `sdot` tile on Arm64 `neondot` (#293, signed codes; check it on x86 with
  `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1`, an SSSE3 emulation; on CI it runs 2-2.3x the f32 GEMM's prefill, §182, and macos.yml's `int-gemm-sweep` notices time it by rows; symmetric formats store centered codes so their chunks have no offsets, Q6_K sums int32 sub-block scales per 32 values: `IntGemmChunkLayout`, `IntGemm.LayoutOf`, #343)) from there; without int-dot, on `neon` / scalar and with
  `SHARPLIGHT_CPU_INT_GEMM=0` prompt-sized matmuls take the f32 GEMM (dequantized weight panels; from `IntDotGemmMinRows` = 32 rows with int-dot). `MatMulIdOp` (MoE experts) runs
  experts with ≥ 8 items on the same integer GEMM (#224, benchmarks §162; `SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS`, `MoeIntGemmTests`: bit for bit
  equal to a plain MatMul of the expert's rows), fewer on the int-dot rows (grid formats 5-15 items on the f32 path). Both MoE paths take the rows quantized once per token (`QuantizeItems`; GEMM tiles via `IntGemm.PackQuantized`); `PackB` decodes 4 rows and interleaves them with 4x4 int32 transposes (#290, `IntGemmTests.PackBMatchesScalarInterleave` pins its bytes, `PanelPackVersusTiles` times it; benchmarks §169), full Q8_0 / Q4_K panels skip the scratch and pack straight from the blocks (`IntGemm.PackDirect.cs`, #321 §178; `SHARPLIGHT_CPU_INT_GEMM_DIRECT_PACK=0` off); the MoE GEMM threshold is 8 items on every tile (#309, §174; `MoeIntGemmTests.ItemThreshold` times both paths per item count). The GEMMs' fused epilogues run per stored tile through `OutputEpilogue.ApplyTile` (SiLU as one loop over the tile, `UnaryVectorLoops.SiluRows`, bit-identical to the per-row form; #368 §193: per-row dispatch made the gate projection 1.41x the up on Arm64; 1.06-1.10 after #376, the rest is SiLU's own arithmetic, §193.2). `IntGemmTests.MicroKernel` (`SHARPLIGHT_BENCH=1`) times the tile; random bytes in its float areas are denormals. `SHARPLIGHT_CPU_PROFILE=1`
  prints separate decode (T=1) and prefill (T>1) op tables; `=min` prints per-op minima (in an LLM `--bench` these are decode-step times).
  Decode-sized rows use `IntDot.FusedDot` (decode in registers, no scratch row) where `HasFusedDot`: AVX2 grid formats / MXFP4 / Q4_K / Q6_K;
  Arm64 `neon` / `neondot` Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K (#302, `IntDot.FusedNeon.cs`) and Q4_1 / Q5_1 / Q5_K / IQ4_NL / IQ4_XS (#328,
  `IntDot.FusedNeonExt.cs`: 32-value formats through `ISdotBlock32`, mins from the activation group sums, IQ4 codebook by `IntDot.Lookup16` = `tbl`; generic over `IIntDotSdotOps`; on x86 run them with
  `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT=1`, and `IntDotSdotTests` calls the SSSE3 emulation directly; Q5_0's fifth bit comes from the register form `Q5SpreadCompare` on the `sdot`
  forms and the 2 KiB offset table `Q5SpreadTable` on `neon` (#326 / #342 §181.1: each the faster one there on the N2 and the M1);
  Q5_1's by the same rule (#348 §184.2: `neondot` cmtst 1.06-1.08x on the M1 in three runs, 0.90-1.04x on the N2; #396 had it on the table from N2 data alone); `SHARPLIGHT_CPU_Q5_SPREAD=table|cmtst` forces one
  for both (one- and two-row dots alike)).
  `IntDot.FusedDot2` (two rows per activation pass, bit-identical to two `FusedDot`s; AVX2 Q4_K / Q6_K, every sdot format) drives
  `MatMulOp`'s decode rows in pairs on the sdot tiers only (#327 §183: off on AVX2, where the 8-thread decode is memory bound and the
  lm_head was slower; on Arm64 only the `IntDot.PrefersFusedDot2` formats, i.e. not `neon`-tier Q5_0 / Q5_1 nor Q5_1 on the table spread, slower in pairs on the N2, #344 §183.1; Q5_1 with the cmtst spread (`neondot` default) pairs again, N2 1.02-1.06x / M1 1.16-1.21x, #350 / #550 §184.4; decode tok/s gains nothing from pairs on the N2, unresolved on the noisy M1 VM, #349 §183.2; `SHARPLIGHT_CPU_INT_DOT_ROW_PAIRS=0/1` overrides) and `MatMulIdOp`'s single MoE items at K ≤ 512 (`PrefersFusedDot2` formats).
  `SHARPLIGHT_CPU_INT_DOT_EXCLUDE=<regex>` keeps f32 activations for matmuls whose weight name matches, for bisecting int-dot drift.
  Int-dot logits drift about 0.09 RMS from f32 on Raon-1-mini, which is less than llama.cpp CPU's own q8_K drift (0.115; #125). A CPU-only flip at a
  margin below ~0.3 is a near tie, not a bug. To compare runtimes on one history, the CLI `--trace` takes `SHARPLIGHT_TRACE_IDS=<id,...>`
  (teacher forcing) and `SHARPLIGHT_TRACE_LOGITS=<file>` (raw f32 logits of every step); `tools/parity/step_logits.py` compares them with
  `llamacpp_greedy.c`'s logits JSON.
- ONNX CPU benchmarks (#74, benchmarks §152): `bench/results/onnx-cpu-1128/ab.sh` runs this build, another build's `OnnxBench.dll` and ORT CPU
  pinned to the same cores (a venv with the `onnxruntime` CPU wheel is enough for `ort_latency.py ... cpu`). The onnx wheel ships no
  backend node test data: write it with `onnx.backend.test.case.node.collect_testcases(None)` the way `backend-test-tools generate-data`
  writes model cases, into `~/models/onnx/backend-node-<version>` (found by Sharplight.Import.Onnx.Conformance). GEMMs on prepacked f32
  weights are L2 row-blocked (`MatMulOp.GemmBlockedBody`; `SHARPLIGHT_CPU_NO_GEMM_L2=1` for the old order, bit-identical either way).
  When their packed operands exceed half the L3 (`CpuTopology.LastLevelCacheBytes`), they run in K chunks with the next chunk's activations
  packed under the current one (#304, §172; `SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1` off, also bit-identical; `MatMulOp.CacheBytesOverride` for tests).
  `CpuOp.Detail` of Concat / Copy prints operand layouts (`Layout.Describe`: `cl`, `clv`, `d` or strides; #236, §161). Concat and unary ops on
  inputs with non-contiguous rows keep the input's stride order (`CpuCompiledSegment.Permuted.cs`), like channels-last values: readers that
  need row-major data copy it themselves.
  Ops that may write their output over a dying input call `OfferInPlace(x, y, otherInputs)` after `AddStep` (ScatterElements / ScatterND,
  #233 §163); `ShareInPlaceBuffers` merges the buffers before the arena is packed when no later step touches the input's buffer, so the
  op must handle `x.P == y.P`.
  Channel concats are written in place (#291, §168): `PlanConcatsInPlace` gives each concat input (or C2f Split source) a slot before lowering,
  and producers call `PlaceInConcat(value, y)` on their fresh channels-last output, which turns it into a view of the concat's buffer (pixel
  stride = the concat's C). A new channels-last producer must write through `ChannelsLast.OutputPixelStride(y)`, not `y.Dims[1]`, before it
  calls that. A Split source may also take the concat's channels that non-slice inputs overwrite (PSA, #341 §185) when
  its descendants run before the concat; an overlapping producer then writes in place only if all readers of the views it covers are
  lowered (`OverlappedReadsDone`), else the concat copies it. `SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1` turns it off. An Add after a channels-last conv's activation (C2f `x + SiLU(conv)`, or an addend
  whose strides differ from the output's) is `OutputEpilogue.Shortcut`, read at its own pixel stride (#310, §179); `ChannelsLastConvOp` /
  `WinogradConvOp` apply it (`AbsorbEpilogue(..., shortcut: true)`), and `ChannelsLastDepthwiseOp` (`stridedShortcut: true`, any rank-4
  addend strides, e.g. PSA's NCHW attention output; #330 §180); other ops must not be handed one. Without an activation, a residual whose
  output has a concat slot becomes the shortcut too, so that output is written into the concat. GELU's vector erf is f32 (`ScalarMath.ErfFastV`, ≤ 1e-6 GELU error); the Erf op keeps the double form.
  The survey's R-CNN inputs give 0 detections (the mask head never runs): `bench/onnx/make_photo_refs.py <image>` (venv with onnxruntime +
  pillow, `~/venvs/ort` on fedora-blackwell) writes `survey/{fasterrcnn,maskrcnn}-12-photo.json` from a real photo (#289, §165;
  `bench/results/onnx-cpu-289/ab.sh` uses them). Winograd `auto` runs on AVX-512 from batch 16 (Mask R-CNN's mask head, ResNet-50 ≥ b16),
  on any topology since #318 (§177): on several L3s its tasks are split into one contiguous range per L3 (`CpuParallel.For(n, body, caches)`,
  `CpuThreadJob` starts each thread in the range of its CPU's cache, `CpuTopology.LastLevelCaches` / `CurrentLastLevelCache` from Linux sysfs;
  `SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1` off). Task scratch bound: 192 KiB with AVX-512 (Zen 4 / Zen 5, §177 / §236), 448 KiB on AVX2 / below at ≤ 16 threads (#333, §235;
  `SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=n` for sweeps). On 68a2a82ba96a (EPYC 7663) the runner's cgroup caps a process at ~48 CPUs (`/sys/fs/cgroup/cpu.max`):
  the default thread count there is 48, not 112, and more threads get throttled (112 threads halve TinyLlama decode, #615 §285; best-of-N op timings hide it). `CpuThreadJob` adds to its completion count once per range, not per claim (#615: per-claim adds cost ~12 µs per 1024-item loop at 56-112 threads); `CpuParallelTests.LoopOverheadTime` / `BroadcastReadTime` time the bare loop. `SHARPLIGHT_CPU_PIN=core|cache` (#622, §285.1, Linux, off) pins pool worker i to one CPU / L3 (round robin over the L3s): 15-30 % on 30-500 µs codebook products at 48 threads, no decode gain, and `core` loses when the host's other containers take its cores. On the 2-CCD Ryzen 9950X (#625, §285.2) `core` costs 10-32 % of Q8_0 / AQLM decode and `cache` gains nothing clear. Under the swarm's load, compare CPU kernels by per-op minima (`SHARPLIGHT_CPU_PROFILE=min`,
  `bench/results/onnx-cpu-318/perop.sh`) with the direct convs of the same run as a noise control; model minima move by ±30 %. The channels-last conv prefetches its next
  weight chunk into L2 (`SHARPLIGHT_CPU_NO_CONV_PREFETCH=1` off).
  A cross-step weight prefetch (#306: thread-pool claims prefetching later steps' packed conv weights) was measured and removed
  (§175, #317): no gain on Zen 3, 5-10 % slower on the Zen 5 9950X with AVX-512 (also with plain loads); don't re-add it without a new idea.
- Segment workers (#57, benchmarks §214): `WorkerSession` runs each compiled segment's requests in order on a lane (thread) of its own,
  compilations on lane 0; abort numbers are global, per-lane reply / scratch buffers. A CUDA segment waits for another's pending execution
  only within its `StateScope` (`CudaDevice.PendingOf`): anything new that segments of *different* compiled models share on a device must
  bring its own ordering. `SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0` = one thread per connection.
- Engine lanes (#56, benchmarks §217): `InferenceEngine(IReadOnlyList<IBatchDecoder>, …)` runs one scheduler per decoder (decode
  micro-batches over a pipeline; `ChatModelOptions.MicroBatches`, hosted `microBatches`, `serve --micro-batches`). The first lane is the
  engine callers hold; its `_lanes` lists the others, which share its `EngineMetrics` and request ids. Scheduler code must use the lane's own
  `OwnContextLength` / `_slots`, not the engine-wide `ContextLength` / `SlotCount`. `PipelineBench --engine N --gen G` measures serving;
  `MinTokens` there would sample on the host (EOS mask) and return full logits rows. GPU stages (#442, §274: one GPU each, `CUDA_VISIBLE_DEVICES`
  per process; `bench/results/s442/run.sh`, `OUT=` for a rerun's folder): lanes pay only with ≥ 16 slots each (2 lanes of 8 still 0.93x
  after #599's 5-8-row fix, §274.1), so `microBatches` defaults to 0 = automatic (#602, `ChatModelOptions.AutomaticMicroBatches`):
  min(stages, slots / 16) lanes; stages (`ChatModelOptions.ConcurrentStages`) = every device with a remote segment worker (provider
  "remote"), else the distinct local non-CPU devices (two GPUs in one process gain alike, #618 §286; `PipelineBench --devices 0,1`); an explicit count wins.
- cuBLASLt library GEMMs (`CudaBlas`, only with `native_gemm_f16` disabled: the hand-written f16 GEMM wins wherever both exist) use a
  32 MB workspace that no launch's `Writes` lists: in a captured graph a barrier batch's library GEMMs run on one stream
  (`CudaSegment.BatchLanes`, #606; a gate / up pair is such a batch), and `LaunchWithEdges` chains them. The workspace is one per sharing scope
  (compiled model) on the device, taken by the segments with library launches (`CudaSegment.AcquireBlasWorkspace`, shared arena, counted in
  `DeviceMemoryBytes`), since segments of different models run side by side (#607, `CudaCodeTests.LibraryGemmsOfTwoModelsRunConcurrently`).
- Multi-node RDMA (#58, docs/multinode.md "Transport"): `RdmaSegmentTransport` binds rdma-core verbs by P/Invoke with hard-coded ABI
  offsets (`VerbsNative`; re-check with `tools/rdma-layout-check.c` against new headers). No machine has an RDMA NIC or root for
  Soft-RoCE, so the tests run on the in-process `FakeRdmaProvider`; `RealDeviceCarriesFrames` skips without a device. `IsSupported` also creates a probe queue pair: GitHub's hosted runners have
  a verbs adapter with an active port whose `ibv_create_qp` fails (EOPNOTSUPP), and the handshake treats that as no device (#384). Headers/libs without
  root: `apt-get download libibverbs-dev libibverbs1 libnl-3-200 libnl-route-3-200` + `dpkg-deb -x` (then `LD_LIBRARY_PATH`).
- macOS / Arm64 (docs/macos.md): the fleet's Mac mini (Apple M6, `requires: macos, gpu`) runs Metal work directly; CI (`.github/workflows/macos.yml`) runs on GitHub's `macos-15` and
  `ubuntu-24.04-arm` runners for main pushes touching `src/Sharplight.{Metal,Vulkan.MoltenVK,Cpu}` and weekly (#31). MoltenVK is opt-in (#661):
  `Sharplight.Vulkan` does not reference it; an executable gets `libMoltenVK.dylib` only with `SharplightBundleMoltenVK=true`
  (`Directory.Build.targets`; Sharplight.Vulkan.Tests sets it on macOS, macos.yml's CLI builds pass `-p:`), so plain CLI / Studio
  builds on a Mac list Vulkan as unavailable (`VulkanLibrary.MissingOnMacOS`). NEON code paths can
  only be exercised there; locally, `SHARPLIGHT_CPU_ISA=v128` runs the same `Vector128` code where a kernel gates it on `Use128`.
  CPU against llama.cpp CPU on both runners (#242, docs/macos.md "CPU against llama.cpp"): `bench/arm64/cpu_vs_llama.py`; the local `gh`
  token is expired, so read results with `bench/arm64/read_ci_results.py` (anonymous check-run annotations of the public mirror);
  `--tests` prints the suites' counts and failed tests, which `tools/xunit-annotations.py` annotates in the "Failed tests" steps (#261); test steps run through `tools/xunit-run.py <name> <command>`, which annotates a non-zero exit with its code and console tail ("xunit-exit <name>", #392: xunit v3 exits 1 with 0 failed tests when its runner throws, and that is printed only to the log), also when the step timeout cancels it, and a green suite's `[Long Running Test]` lines as "xunit-slow <name>" notices (#393).
  M1 CPU micro-benchmark notices come from `macos-bench`, the MoltenVK suites from `macos-arm64` (core) and `macos-vulkan` (the rest); keep each job's step `timeout-minutes` below its job timeout: a job that times out can lose every annotation (#549). `xunit-run.py --timeout` stays 3-5 minutes below the step's box: a step timeout itself leaves no `xunit-exit` (#551). A green "Save the kernel cache" step can have failed: look for `cache-warning` in `--tests`. The next step looks the entry up and saves again under `-retry` (#572). xUnit's "Foreground threads were left running" (exit 1, 0 failed) only means that the process still lived 11 s after the runner returned: slow `ProcessExit` work (disposing a leaked Vulkan device, its pipeline cache save) triggers it too; `DeviceTeardown` (assembly fixture of Sharplight.Vulkan.Tests) disposes open devices before that (#576); its time over 1 s is a "device-teardown <name>" notice in `--tests` (#578; 5-67 s on MoltenVK with the stored driver cache, and no "Foreground threads" exit since, #579). MoltenVK compiles every library of a pipeline cache blob when it loads it, so the driver cache stays in memory there (`SHARPLIGHT_VK_PIPELINE_CACHE=store|memory|off`, #581; measured in #582: a 238 MB seed cost 9-10 of MMQ's 11 min, `off` is no faster than `memory`; the core and rest jobs delete the stale `vulkan/pipeline_cache` entry after restoring their kernel cache); "vulkan-pipelines <name>" notices have the creation times. Every `xunit-run.py` suite prints an "xunit-trace <name>" notice (#580): first failed tests in order (m:ss, first message line), the first line of each driver-error kind (`[mvk-error]`, `VK_ERROR_*`) with the 8 lines after it, and the test process RSS (peak, per 10 min with macOS swap). A GPU hang on MoltenVK (`kIOGPUCommandBufferCallbackErrorHang`) breaks Metal's compiler for the rest of the process (every later pipeline: "Error code 2"), so the Vulkan tests' `Gpu` reopens a lost device only on other drivers and fails later tests at once there (#588). The hang is not one kernel's: each hanging case passed in a fresh process, and core hung after ~6000 pipelines in whichever test ran there, so MoltenVK core runs in three processes (#594; the loss line prints the pipelines held then). Confirmed in 46597367975 (#596): all three green (1107 / 1106 / 0 / 1; 4800 / 1848 / 563 pipelines; 7:37 / 4:07 / 1:11). Live pipelines vs. another per-process resource is not separated, RSS is ruled out; keep every MoltenVK test process below ~5500 pipelines (split row invariance first). An int32 mismatch in `Diff.Check` appends " | rows: ..." (differing entries/rows, the whole failing row on both devices, the same row of the other int32 outputs); `xunit-annotations.py` keeps such messages to 900 characters, and its counts list xunit's "not run" (explicit tests, #591).
  MoltenVK-only wrong results (Metal provider fine) are usually SPIRV-Cross mistranslations: dump the MSL with `MVK_CONFIG_DEBUG=1` and the
  kernel with `SHARPLIGHT_DUMP_KERNELS`, and work around them in `SpirvPortability` (docs/macos.md; #967: workgroup loads forwarded past barriers, which also
  broke the MiniCPM-V resampler's cross-attention, 0.2 relative rms, #843).
  Slang's own MSL emitter folds a once-used local into its use past a barrier too (stores stop it, barriers and calls do not; CUDA C++ is fine), so
  native Metal kernels are compiled with Slang debug information, which keeps named locals in place (#827, `DiagnosticSwitches.MetalKeepsLocals`,
  `SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0` off; `MetalBarrierOrderCodeTests`). To find which op of a graph is nondeterministic, add temporary
  `GraphBuilder.Output`s of the intermediate values and compare repeated runs (`SHARPLIGHT_MTL_SERIAL=1` rules out launch ordering).
  The CI's M1 VM can pass races the M6 shows: run the MoltenVK suites on the Mac mini too.
  The M1 VM's decode moves 20-40 % between runs of the same build (sd 8-9 % within a run): compare decode on the N2 (`linux-arm64`)
  or within one run (`cpu_vs_llama.py --ab-env` interleaves the variants' decode runs, #385); the anonymous API limit is per IP and shared by the swarm's machines (#329, benchmarks §170.2).
  Metal submission (#624, #683): executions return once committed (asynchronous, the default since #683: neutral on the M6 in warm interleaved runs, the
  GPU suite passes with it; benchmarks §297); `SHARPLIGHT_MTL_ASYNC=0` waits (macos.yml's extra suite step runs that mode). Apple GPU decode speed drifts by
  up to 25 % between runs (after cold compiles, heavy runs): compare modes interleaved with the order rotated, never one run each. Any new CPU
  access of a Metal segment's shared-storage buffers must call `_pending.Wait()` first.
  `MetalProvider.QueryMemory` (#684) reads the system `MTLDevice` without opening it (working set less this process's `currentAllocatedSize`,
  bounded by the host's free memory via `MacMemory`, linked as source from Sharplight.Cpu: no assembly reference). An opened device's `GetMemoryInfo()`
  takes the same host bound (#801: Budget = usage + min(budget left, host free), exact), but its `AvailableMemory` (placement, hosting admission via
  `IMemoryDomain.PlacementAvailable`, the fit planner's capacity) stays the working set: on unified memory a CPU fallback frees nothing. `MetalDevice.CommandBufferFailure` (test hook) fails a real execution's command buffers; never fault the shared GPU in a test.
- Android (#32, docs/android.md): `OperatingSystem.IsLinux()` is false on Android; code reading `/proc` / `/sys` or calling Linux
  syscalls must test `CpuTopology.HasLinuxKernel` (or `IsLinux() || IsAndroid()`). On Arm64 big.LITTLE hosts the CPU default thread count is
  the performance cores (`CpuTopology.PerformanceCpus`, `CpuParallel.DefaultThreads`). No device run exists yet.
  Android build (#708, docs/android.md "Build", `.github/workflows/android.yml`): the C API as NativeAOT `linux-bionic-arm64|x64`
  (`RID=linux-bionic-arm64` with tools/aot-check/publish.sh and the NDK's llvm bin on PATH; there `IsLinux()` is true, `IsAndroid()` false);
  shipped (#799) as release assets and `Sharplight.Native`'s `runtimes/linux-bionic-*/native` through c-api.yml's `android` job, which calls android.yml
  (`workflow_call`, `packages-only`: build + container only; its build job uploads `c-api-<rid>` for c-api.yml's nuget / publish jobs);
  .NET for Android apps use the net11.0 packages as is. Never call `SHA256` / `IncrementalHash` in engine libraries: bionic NativeAOT has no
  OpenSSL and the first hash aborts the process; use `Sharplight.Runtime.Sha256` (managed there). Locally, bionic programs run in Android's user
  space through `tools/android-check/bionic-run.sh` (termux-docker via podman; arm64 with `BIONIC_QEMU` / `BIONIC_ROOTFS`); fedora-blackwell has the
  SDK / NDK r27d in `~/Android/Sdk` and the android workload, but its emulator (37.1) segfaults on the 7.1 kernel.
  First CI runs (#797, #851): bionic-run.sh runs programs in a prepared copy of the termux image (its files are readable by uid 1000 only; own entry
  point, termux's needs `id`); the C smoke test fails on any stderr line, so engines there without a log callback log from Warning up;
  `linux-bionic-x64` is compiled for x86-64-v2 (the emulator's CPU has no AVX2), so desktop comparisons need `DOTNET_EnableAVX=0`
  (`tools/android-check/desktop-tier.sh`); the arm64 build runs on the x86_64 emulator through `libndk_translation` (`isa=neon`).
  Every CI job that builds a project (also `dotnet run`) needs `fetch-depth: 0`: Nerdbank.GitVersioning fails on a shallow checkout (#1004).
  NativeAOT programs take `MathF.Exp` / `Math.Sin` / ... from the C library's libm, so bionic versions and glibc may round them differently: the
  x64 container's greedy ids parted from the desktop's at the same tier, the emulator's did not (#1014). AndroidCheck writes a `libm`
  fingerprint and compare.py reports its differences (termux-docker's bionic: `expf` 1 ulp off glibc for ~10 % of inputs, #1019). So CPU
  kernels call `VectorExp.Exp(float)` / `VectorActivations.Tanh(float)`, never `MathF.Exp` / `MathF.Tanh` (`PlatformMathTests` scans for them).
  Sample app (#709, docs/android.md "Sample app"): `samples/android/Sharplight.AndroidSample` (net11.0-android, not in the slnx: needs the android
  workload); android.yml builds the APK and runs its logcat self-test on the emulator (`tools/android-check/sample-app.sh`). bartowski's SmolLM2-135M-Instruct
  GGUF (the C API smoke model) is no chat model (repeats ChatML prompts, in llama.cpp too): chat samples use unsloth's file.
  Vulkan mobile (#710, docs/android.md "Vulkan mobile profiles"): `vulkan:android-*` known profiles (`VulkanMobileProfiles`), `AndroidProfileTests`
  checks every kernel's SPIR-V against them without a device; no Slang on Android (#798): `KernelCompiler.IsAvailable` false → only stored kernels
  run, others fail with `KernelCompilerUnavailableException` naming `--profile vulkan:android-*` (`SHARPLIGHT_KERNEL_COMPILER=off` emulates it;
  checked end to end on lavapipe, CLI and C API, #848: kernels depend on `--ctx` / `--slots`, so precompile with the load's sizes; repeated
  `precompile` runs merge their code-tier sets, so one package can hold several sizes, #857; the CLI tools print the
  exception as `error: ...` through `CommandRunner.Guard`); a new kernel must fit 16 KiB of shared memory / 512 threads where the profile says so
  and declare no `Float16` without the fp16 feature: `f16tof32` / `f32tof16` are fine (without fp16 `SlangCompiler.SpirvWithoutFloat16` rewrites them
  to `UnpackHalf2x16` / `PackHalf2x16`, `SpirvHalfConversions`, #746; the pack's rounding is the driver's, RADV truncates, so the rewrite
  rounds to nearest even with integer ops first, #980), `half` arithmetic, loads or vectors only behind `DeviceFeatures.Float16`. Driver bugs go into `VulkanDriverWorkarounds.All`, not into lowering vendor checks.
  `AndroidProfileDeviceTests` (#748) runs them live on llvmpipe / RADV with mobile limits; Vulkan device settings `subgroup_size` / `max_shared_memory`
  pin another subgroup size of the driver's range / cap shared memory (diagnostics). llvmpipe at `LP_NATIVE_VECTOR_WIDTH=512` (subgroup 16) aborts in Mesa's `lp_build_pack` before Mesa 27 (fix 06cfd2aee, not in 26.3.1; #761); the test skips such drivers, `tools/android-check/build-lavapipe.sh` builds Mesa main's lavapipe without root.
- Largest buffer (#758 / #766, docs/macos.md "Weight splitting under a largest buffer"): weights, the activation arena and Metal's wrapped mapped-file
  runs are each one buffer of at most `IComputeDevice.LargestWeightBuffer`; weights split at placement, automatic rows per pass shrink to fit the arena
  (below the 512-row floor pass `--batch`), `MappedWeightRuns.Plan` caps runs. Emulate a phone with `SHARPLIGHT_LIMIT_MAX_ALLOCATION`.
- macOS native heap (#809, docs/c-api.md "Native heap (macOS, #809)"): macOS 27's xzone malloc ignores `malloc_zone_pressure_relief` (`NativeHeap.Trim`
  is a no-op there) and keeps freed memory in the footprint until system pressure; only `MallocSpaceEfficient=1` in the process environment at start
  returns it (prepare footprint 550 → 25 MiB). Metal frees unloaded GPU memory asynchronously (seconds): measure idle footprints after a settle
  (`SHARPLIGHT_SMOKE_SETTLE_MS`; `SHARPLIGHT_SMOKE_SMAPS` dumps zones / VM tags on macOS, `vmmap` hangs for the agent account).
- Metal causal prompt attention (#656, docs/macos.md "Causal flash attention on 8x8 fragments", benchmarks §295): `fm` in attention.slang
  (`GraphLowerer.Frag8Flash`, 8x8 simdgroup matrices within 32 KiB, head sizes up to 512); `fa` needs 48 KiB from head size 256. MSL constructs
  Slang's `CoopMat` lacks (element access) go through `__intrinsic_asm` helpers in a `__target_switch { case metal: }`; `thread_elements()`
  returns vec<T, 64> storage on current compilers (reinterpret its first two entries). On M5/M6 llama.cpp uses Metal 4 tensor ops: compare
  the simdgroup path with `GGML_METAL_TENSOR_DISABLE=1`. The Mac mini has llama.cpp b12774 in `~/src/llama.cpp-b12774/build/bin` and a
  `slangc` in `~/src/slang/bin` (`-target metal -entry fm -stage compute`); there is no offline `xcrun metal`, compile MSL at run time.
  Greedy parity there (#676): build `llamacpp_greedy.c` against that build (`-Wl,-rpath,<build/bin>`) and use `LLAMA_GREEDY_NGL=99` for Metal; the
  CLI apphost (`samples/Sharplight.Cli/bin/Release/net11.0/sharplight`) needs `DOTNET_ROOT="$HOME/Library/Application Support/dotnetup/dotnet"`.
  Gemma 4 12B QAT q4_0 is in `~/models/gguf/gemma-4-12b-it-qat-q4_0/`, and the run scripts and traces are in `~/scratch/i676`. Metal and llama.cpp Metal are 0.003 RMS apart there.
  Metal 4 tensor ops (#717, docs/macos.md "Metal 4 tensor operations"): `DeviceFeatures.MatrixTensorOps` (GPU family ≥ 10 + Metal 4 + a probe
  compile, `MetalTensorOps`); `gemm_sg` `GEMM_TM` multiplies on `matmul2d` through a `__requirePrelude` helper, accumulators carried in a thread
  array between K steps (as fast as a held cooperative tensor). Sources naming MetalPerformancePrimitives compile at language 4.0. Pass
  groupshared arrays to such helpers as parameters (`&(*($0))[0]`), never by name. `SHARPLIGHT_GEMM_TM=0` / `SHARPLIGHT_MTL_TENSOR_OPS=0|1`.
  The M6 reports `MTLGPUFamilyApple11`.
  `fm` on tensor operations (#854, docs/macos.md "Causal flash attention on tensor operations", benchmarks §315): `FM_TM` (8 SIMD-groups,
  16-key tiles, scores / softmax in threadgroup memory, above head size 256 f32 queries from device memory, `FM_TQD`); `SHARPLIGHT_ATTN_FM_TM=0`,
  `_CFG=bq,bk[,qdev]`. Prelude templates deduce sizes from Slang's emitted array types (`array<array<T, B>, A>`; Slang spells a `T[A][B]`
  parameter `T[B][A]`); `$G` generic splicing crashes slangc. Size thread arrays for a destination cooperative tensor's real capacity
  (`bench/results/s315/capacity.swift`), not M·N / threads.
  `gemm_sg`'s simdgroup form (#788, benchmarks §310; what M1-M4 run, `SHARPLIGHT_GEMM_TM=0` on the M6): 128 x 32 tiles (64 x 64 where they pad
  fewer rows, `SmallMatrixTileFor`), contiguous 8x8 staging, double-buffered; tile / layout / buffering only reorder work, never sums, so outputs
  stay bit-identical across them. Kernel experiments: `SHARPLIGHT_GEMM_SG_MACROS` (e.g. `SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0` = the old form) and
  `bench/results/s310/gemm.sh` (`GemmThroughputTests`, explicit). Run benchmarks with `-parallel none` (the bench filters stderr: a pipeline
  that fails to build falls back to the SIMT kernels with an `[mtl] fallback` line, seen as other checksums at ~2.9 TFLOPS).
  The single-buffer K loop (`GEMM_TM`, `SG_DB=0`) loads and stores each group in turn (`sg_load_stage`): fetching the whole step into registers
  first (`sg_fetch` + `sg_stage`, the double-buffered form's order) cost the M6's `GEMM_TM` launches ~20 % (#909, benchmarks §322).
  Split-f16 GEMM on 8x8 fragments (#263, docs/macos.md "Round 6"): gemm_cm2 `GEMM_FRAG8` (half tiles, step sums from zero, per-lane f32
  accumulators via `thread_elements()`, ≤ 64-token tiles for 32 KiB). By default only `MatrixPrecision.Fast` takes it (1.2-1.4x the SIMT
  GEMM on the M6); strict (3 products, 0.5x) and full (0.75x) keep the f32 SIMT GEMM; `SHARPLIGHT_GEMM_SPLIT_FRAG8=1|0` all / none. Compare
  Metal GEMMs by per-kernel GPU time (`MetalSegment.Profile` / `ProfileData` min), not wall clock: small launches vary 3x in wall time.
  Bisect Metal prefill with one worktree per commit (`bench/results/s322/ab.sh`); worktrees under `/tmp` fail to build the CLI (`Sharplight.Hub` not found), use `~`.
  On CI (#893) `read_ci_results.py --tests` shows such lines as `mtl-fallback <suite>` warnings (metal-unit-tests always has one, its
  deliberate gemm_sg failure) and the metal job's prefill as `metal-bench` / `metal-async` notices (the `metal-bench` job runs on `macos/metal-*` only).
  The first CI run with #788 (#900) was green but had 20-25 % less Qwen2.5-0.5B prefill on the M1 VM than the runs before (decode unchanged).
  #914's in-run A/B (run 46888945328) showed that double buffering (`SG_DB`) is the M1's loss, so #915 sets `SG_DB=0` on devices without
  `matrix_tensor_ops` (`SmallMatrixDoubleBuffer`; pp512 ~1387 → ~1815 tok/s, beats the old form's ~1700) and removed the A/B steps.
  To re-run them, take them from commit 5488dec4 (`read_ci_results.py` still knows their `metal-sg` notices).
  Rust (#695): rustup's stable toolchain is in `~/.cargo` on the Mac mini (`source ~/.cargo/env`; `samples/c-api/rust`). The osx-arm64 C API
  package (`packaging/c-api/package.sh`) and `tools/c-api-check/run.sh` pass there as written (docs/c-api.md "Distribution", macOS).
  C API speech (#959, #982): `NativeModel.Recognizer` (a semaphore) is held by a live transcription for its run and by `sharplight_model_transcribe`
  for its call (recognizers run one request at a time). Locally: `CPP_LINKER=gcc VK_DRIVER_FILES=/nonexistent.json SHARPLIGHT_SMOKE_SPEECH_MODEL=<whisper-tiny.en-Q8_0.gguf>
  SHARPLIGHT_SMOKE_SPEECH_WAV=<jfk.wav> SHARPLIGHT_SMOKE_SPEECH_DEVICE=cpu tools/c-api-check/run.sh` (c-api.yml's pinned URLs: env `SPEECH_*`); a header `static inline`
  helper must be added to run.sh's export-diff exclusion (`sharplight_device_at`, `sharplight_transcription_segment_at`).
- Metal precompilation (#648, docs/macos.md "Precompiled kernels"): the code tier holds MSL (`kernel/<hash>`) and, when the portable stage ran on
  a Mac with Apple's Metal toolchain (`MetalToolchain`, `xcrun metal`), a metallib per kernel (`metallib/<hash>`, same set); loads then skip
  `newLibraryWithSource` (`MetalDevice.LibrariesFromMetallibs`). The archive is keyed on `MTLDevice.architecture` (GPU name before macOS 14) and
  OS version + build (`DeviceInfo.Driver`). `SHARPLIGHT_MTL_METALLIB=0` off. Look metallibs up with `MetalLibraries.Find` (a `found ? stored : null` gives an empty
  `ReadOnlyMemory`, not null, #669). The Mac mini has no Metal toolchain (no Xcode), so metallib loads are still unmeasured. Parallel device stage and
  cold-load timings are in docs/macos.md "Measured on the Mac mini (#669)".
  Hosts that store a load's recording (`sharplight --save`) call `CompilationArtifacts.CompletePortableCodeAsync` first (#670,
  `IExecutionProvider.CompletePortableCodeAsync`): anything a portable stage adds beyond the recorded kernels belongs in that hook, not the host.
  Models without a package (#655, #683): each device also keeps archives in the artifact store (`ArtifactStore.EntriesFor` of its binary
  target), one small archive per compiled segment (`metal/segment/<hash of its kernel keys>`, `StoredSegmentPipelines`) plus per-kernel
  `metal/pipeline/<key>` entries (prepare), written in the background (`PipelineArchiveRecorder`, `ArchiveSaveSchedule` with #552's pacing;
  last save at device disposal). Never go back to one archive shared by all models: Metal's open / extend cost grows with all an archive
  holds (169 MiB: 5-34 s per open, GBs of RSS, ~2 GB of `com.apple.gpuarchiver` work files leaked per merge, a full disk; docs/macos.md). `SHARPLIGHT_MTL_ARCHIVE_STORE=0` off. On the Mac mini (#680) every pipeline of a new re-signed host
  build came from it; `SHARPLIGHT_LOAD_TIMING` also prints `segment built in` / `stored archive opened in` (docs/macos.md).
  Cold loads (#932, docs/macos.md "Cold loads of large packages"): before wrapping a mapped model file, `MappedFilePrefault` reads each 8 MiB
  piece with `pread` (≤ 4 in flight), then touches it (disk speed, 3.3 GB/s; touching alone faults at 1-1.5 GB/s); `SHARPLIGHT_MTL_PREFAULT_READ=0` off.
  Evict a file from the page cache without sudo with `msync(MS_INVALIDATE)` on a mapping of it. Files written while a disk was nearly full can
  be 8 KiB-extent fragmented and read at 0.8 GB/s whatever the reader (`F_LOG2PHYS_EXT`); a plain copy fixes them.
  Loads warn about such files (#938, `ModelFileFragmentation`: background extent count, log line prefix `ModelFileFragmentation.WarningPrefix`,
  which hosting / Studio route to their loggers as warnings; P/Invokes of variadic C functions on Apple arm64 must put the variadic arguments on the stack).
  Metal wraps only the runs of weights its kernels read in place (#940, `MappedWeightRuns`, docs/macos.md "Weights held once"): a wrapped
  range is wired while resident, so wrapping whole files held every repacked (Q8_0) weight twice. Speech memory bound: `SpeechMemoryTests`
  (`SHARPLIGHT_TEST_PROVIDER=metal`, transcribe.cpp's Q8_0 GGUFs in `~/models/speech-gguf` on the Mac mini); measure with
  `GetMemoryInfo().Usage` (`currentAllocatedSize`), not `phys_footprint`, which leaves out wired file pages.
  Studio (#946) badges such library models and offers *Defragment (copy)* (`IModelMaintenance.DefragmentAsync`): never `File.Copy` for it, .NET clones on APFS
  and the clone keeps every extent; tests fake the measurement through `IFragmentationProbe`.
- Against vLLM (#1020, benchmarks §329 = current gap table and open follow-ups): vLLM 0.33 is in `~/.venvs/vllm` on fedora-blackwell only.
  `bench/s234_gate.sh gap|serve <out>` runs `s42_gap.sh` / `s16_serve.sh` for both engines gated on foreign SM use of the measured GPU
  (`MODELS` = table names or `name=checkpoint-dir` pairs, `VLLM_ARGS` / `VLLM_SERVE_ARGS` / `SL_SERVE_ARGS`, `CONCS`, `PMON_GPU`); compare within one gated hold, never across days.
- CUDA f16 prompt GEMM (`gemm_f16_native.cu`, #500, benchmarks §270): tensor copies (`H_TMA`, from 9.0; `SHARPLIGHT_NATIVE_F16_TMA=0` for
  `cp.async`) with a stage released and refilled right after the last `ldmatrix` of its K step (tensor copies alone -4.5 %, with the early release
  -8 % in the prototype), bit-identical to `cp.async` per tile configuration. The tile choice uses its own speeds (`s_nativeF16TmaSpeed`, fitted on the RTX
  PRO 6000, checked on the 82-SM RTX PRO 4500: 1 % off the best there, §270.6). Sweep with three passes (one 0.3 s pass is too noisy at small launches). bf16 prefill is power-cap-limited on the RTX PRO 6000 (300 W, GEMMs at 1.5-1.6 GHz): judge GEMM kernels by sustained ms and energy per launch
  (`bench/s500_gemm`), not one-shot times.
  Its stream-K launches may run on fewer blocks than SMs (#559, §309: about √(K / 64) blocks per tile where the SMs' blocks would get < 8 K steps;
  fixup estimated as 2 + blocks per tile steps; `SHARPLIGHT_STREAM_K_FEWER=0` off). Such a split can sum in gemm_cm2's split-K order, so "native vs
  generated outputs differ" is no proof the native GEMM ran: check the CUDA segment's profile labels (`CudaCodeTests.NativeF16GemmMatchesTheCpu`).
  Per-shape A/B: `BenchTests.MatMulPrefill` with `SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH_SHAPES=K,N;...` (`bench/results/s898/sweep.sh`,
  `TYPES=f8e4m3_b128` for FP8; `tab2.py` reads µs from the TFLOP/s column). Checked on 82 SMs (#898, §311): no f16 cell slower. The FP8 tensor-copy
  GEMM (`F8N_SK`) takes the same rule with a fixup of 2 + 2 × blocks per tile (`StreamKCost.FewerFixupPerBlock`; `SHARPLIGHT_STREAM_K_FEWER_FP8=0` off,
  fitted on 82 SMs only, 188 SMs: #903); there it moves narrow long-K products from 64-row tiles to 128-row stream-K tiles (`bench/results/s898/fp8model.py <sms>`).
- CUDA C++ kernels (`.cu`): no `#if` between `extern "C"` and the entry's `{`, and no mention (comments included) of the dependent-launch wait
  instruction unless the kernel issues it: `NvrtcTranslator.WaitForPrevious` inserts the wait textually and a kernel without it races the previous
  launch (#500; intermittent, so repeat new CUDA tests ~10 times).
  Kernel stores through `float2` / `float4` must check the address (rows of an odd width start at odd floats every other row; `gemm_kq_native.cu`'s
  `kq_aligned8`, #1032). Ada's lowering differs from Blackwell's mainly by `native_gemm_int8_preferred` (K-quant 5-8 rows on the int-dot matvec
  instead of `gemm_kq_native` / `gemm_sk`): `SHARPLIGHT_DISABLE_FEATURES=native_gemm_int8_preferred` runs Blackwell's choices on an RTX 4090.
- CUDA-only fusions (`_compiler.CompilesCuda`: `rope_qkv` = query rope + key / value cache writes, `GroupLayerRopes`) make a CUDA-only wrong result
  that Vulkan does not show; `SHARPLIGHT_NO_ROPE_QKV=1` turns that one off. `Schedule` orders a unit only after producers listed *before* it, so a
  merged unit must stand where the last of its members stood (#981: Moonshine projects k before v and q; `FusionTests.KeysWrittenBeforeValuesAndQueries`).
- CUDA device loss (#668, #690): sticky results (`CudaApi.LeavesContextUnusable`) throw `DeviceLostException`; on the RTX PRO 6000 (driver 610.57)
  they poison the GPU for the whole process (no retain / `cuCtxCreate` succeeds again, also after `cuDevicePrimaryCtxReset`), so `CudaDevice`'s
  reopen resets once and then fails with the loss ("restart the process"); devices opened before a reset (`CudaDevice.ContextReset`) throw the
  loss from `Enter` and skip their stale handles on dispose. Inject a loss in a child process only (`CudaDeviceLossGpuTests`,
  `CudaDeviceLossHostingTests`: explicit tests run by a parent test), never in a suite's own process.
  That reopen failure carries `DeviceLostException.RequiresRestart` (#744): `ModelHost.RestartRequired` → `HostStatus.RestartRequired`, 503
  `restart_required` on `/health/live|ready`, `sharplight_restart_required`, optional exit (`restartExitCode`); a new provider whose driver
  cannot recover in-process sets the flag on its open failure.
  End to end on a real GPU (#756): `tools/cuda-poison-hook` (a `DOTNET_STARTUP_HOOKS` assembly) poisons a running `sharplight serve`'s primary context
  when a trigger file appears; README there has the commands and the expected 503s / exit code.
- Compile-only segments (#652): profile devices return segments with `ICompiledSegment.CanExecute` false; `CompiledModel.SetInput` skips them,
  so client constructors may set inputs, but anything else a constructor runs (Execute, GetOutput, state copies) breaks precompilation: check
  `CompiledModel.CanExecute` first. `WindowKvPrecompileTests` (Families; tiny Gemma 3 / 4 VL GGUFs of artifacts `models/tiny-siglip-vl-assets-issue-98`
  and `models/tiny-gemma4-vl-assets-issue-104`) precompiles window-cache sessions for Vulkan / CUDA / Metal profiles; a window-sized session needs
  few rows per pass (`BatchTokens` 64: the automatic 2048 rows make the ring too big at 4096 context, and no block table is set).
- Package format and providers (#689, docs/model-format.md "Extending the format"): `Sharplight.Package` / `CompilationArtifacts` name no
  provider; Vulkan / Metal / CUDA store code only through `ArtifactTargets` + their `IExecutionProvider` stages and never touch package
  sections. Readers must never fail a package because of an artifact set (unknown provider / tier / kind, newer ARTS format, damaged
  directory: `ArtifactSetCodec.TryReadDirectory`, `PackageInfo.UnreadableArtifactSets`); `ProviderIndependenceTests` (Package.Tests
  references no GPU provider) checks open / load / edit with sets of absent providers.
- Stale artifacts (#653, docs/model-format.md "Stale artifacts"): `ArtifactCompatibility.Check` / `ModelPackage.CheckArtifacts` (per set
  Usable / Stale / OtherDevice with `ArtifactKeyMismatch` reasons), `LlmModel` / `TaskModel.LoadStatistics` (recorded by the internal
  `LoadStatisticsRecorder`, the progress receiver of every load and compile of the model: pass it, not `Options.Progress`, into new
  `CompileOptions` of a model), `IComputeDevice.CodeStatistics` (a new GPU provider fills it), `sharplight-convert artifacts` / `prune`.
  Surfaced (#686) in Studio's inspector (*Artifacts* → *Check on this machine* / *Prune*: `IPrecompileService.CheckArtifactsAsync` /
  `PruneArtifactSetsAsync`, `ArtifactsViewModel`), hosting (`LoadedModel.LoadStatistics` → `HostedModelStatus.LoadStatistics`; a new
  `LoadedModel` subclass wrapping a model should override it) and the C API (`sharplight_model_get_load_statistics`).
- Offline precompilation for GPUs that are not present (#34): CUDA profiles of known models come from `CudaKnownGpus`
  (`sharplight-convert precompile x.slm --profile cuda:rtx-4090`, `profile --known`/`--list`). Metal (#252): `MetalKnownFamilies`
  (`metal:apple7` .. `apple10`), one shared code tier for all Apple-silicon families (`KnownFamilyProfileTests`). The PTX a load asks for depends on the SM
  count, so a new model needs its exact `cuDeviceGetName` name and SM count; `KnownGpuProfileTests` (GPU-gated) checks a live GPU's entry.
  Studio's *Precompile for other devices…* (#251, `PrecompileTargetsViewModel`) runs local devices and such profiles in one session
  (`PackagePrecompiler.PrecompileAsync(path, providers, DeviceProfileTarget[])`); PTX for a known model needs NVRTC only, no GPU.
  CUDA profiles also get the binary tier offline (#250, `IOfflineDeviceCodeCompiler`): NVRTC SASS per kernel, `kind=cubin-arch
  target=sm_XY` (`cubin-arch/<hash>`), matched on compute capability + ABI only; loads prefer `cubin/` (driver JIT), then `cubin-arch/`,
  then the PTX. Building it re-translates every kernel whose cubin is not stored (`ArchCubinCache`), about 1.5x the PTX-only time.
  On a live RTX 4090 (#265, benchmarks §201) they serve every kernel and halve the cold load of Qwen3-8B (first token 2.9 s vs 5.0 s) at
  unchanged run time. To measure cold kernel loads, set `CUDA_CACHE_DISABLE=1` (the driver's JIT cache otherwise hides the PTX JIT) and an
  empty `SHARPLIGHT_COMPILATION_CACHE` dir; the CLI runs on Vulkan unless given `--provider cuda`, and Vulkan ignores `CUDA_VISIBLE_DEVICES`.
- GPU tests: `SHARPLIGHT_VK_DEVICES=<i>[,<j>]` restricts the Vulkan provider to those device indices — set it to the
  GPU(s) assigned to your session on multi-GPU machines.
  Without it the bench tools (`bench/Shared/BenchDevices.cs`, device printed on stderr) and tests take discrete GPUs first (#404).
  Vulkan on llvmpipe reports `DeviceKind.Cpu`, though it runs segments as device submissions: code that needs "is the native CPU
  provider" must not test `Info.Kind` (the planner asks `IComputeDevice.PublishesCountsAtSegmentEnd`, tests the provider name; #373).
- Default devices (#407): `GetDevices()` keeps the driver's order (fedora-blackwell's Vulkan lists the RADV iGPU first), so never default to
  `GetDevices()[0]`: `DevicePreference.Order` / `Rank` puts discrete GPUs first. `DevicePool.Open(…, name)`, `SampleRuntime.GetDevice(provider, null)`,
  hosting's `gpu` / provider names / `auto` (`AutoPlacement`) and Studio's `DeviceCatalog` use it. Explicit indices, `provider:index` ids and
  `SHARPLIGHT_VK_DEVICES` keep the provider's order. RADV reports an iGPU's shared memory as device-local (here 32 of 96 GB, all "available"):
  don't rank an iGPU against a discrete GPU by memory.
- Int-dot matvec (`mmvq.slang`) at 2-8 rows: CUDA C++ (NVRTC) compiles take one weight row per workgroup, two for single (not
  dual) matmuls at 8 rows and at 4 rows for Q6_K / vocabulary-wide heads (SPIR-V keeps up to four sharing the activation loads; #4,
  benchmarks §137, #217 §218; Ada, #446 §218.4: one at 4 rows, and at 8 rows for Q4_K / Q5_K below 64 Mi weights;
  `SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE=4:1,8:2,d8:1` overrides per bucket). Re-measure both providers after
  touching `IntDotLayout`. On CUDA `dot4` is `__dp4a` itself: Slang's `dot4add_i8packed` unpacks bytes in C++, and NVVM rebuilt
  a dp4a for only ~6 % of them where quads come from nibbles / bit planes (#217: Gemma 4 31B Q4_K_M steps at 3-4 rows -27 %; Q8_0 had them already). Check new int8 kernels' SASS for `IDP`
  (`SHARPLIGHT_DUMP_KERNELS`, then `ptxas -arch=sm_120` + `cuobjdump -sass` on the `.cu.txt` PTX). `SHARPLIGHT_MMVQ_MACROS=NAME=v,...`
  adds experiment macros to the 2-8-row buckets.
  Metal (#800, benchmarks §302): Apple GPUs have no packed int8 dot, and from 4 columns Apple's compiler makes the K-quant kernels 10-30x
  slower per column (Q6_K even with one weight row per workgroup), so Metal compiles stop the matvec at 2 rows for every format except
  Q8_0 (4; `MetalIntDotMaxRows`, `SHARPLIGHT_MMVQ_METAL_MAX_ROWS` / `_Q8_MAX_ROWS`) and the f32 matvec (nearly flat in rows there) takes
  3-8; from 4 columns one weight row per workgroup (`SHARPLIGHT_MMVQ_METAL_ROWS=0` shares). Single rows of every format take the f32 matvec on Metal
  (`ExactSingleRows` as for Q8_0, #816 §312: plain decode 1.5-2.4 % slower), so row-invariant (verification) rows leave the int-dot matvec too
  (Llama-3.1-8B 8 verification rows 278 → 79 ms); `ExactSingleRowActivations = false` / SpecBench `--exact-q8 0` brings back the old form.
  `BatchBench --profile` lists Metal kernels too. Plain (not row-invariant) Metal steps of 3-8 rows (Q4_0: 4-8; Q8_0's int-dot keeps 3-4) run
  `matvec_mma` instead of the f32 matvec (#825, benchmarks §314: 8x8 f32 simdgroup matrices, each weight dequantized once for all rows, llama.cpp
  b12774's `kernel_mul_mv_mma_gen` layout; `GraphLowerer.FewRowMma`, needs `MatrixF16Small` and K % 64 == 0; Llama-3.1-8B 8 rows 78 → 43 ms,
  8-chat serving 80 → 123 tok/s). `SHARPLIGHT_MV_MMA=0` off, `SHARPLIGHT_MV_MMA_MIN_ROWS`, `SHARPLIGHT_MV_MACROS=MM_NSG=n,MM_NT=n`.
  Q4_0's 3-4 rows instead run the f32 split-K single-row kernel with 4 columns (the row-invariant buckets' kernel; #904, §319:
  `GraphLowerer.MetalPlainMatvecRows`, Gemma 4 12B QAT 3 / 4 rows 59.7 / 62.0 → 54.7 / 59.6 ms); `SHARPLIGHT_METAL_MATVEC_ROWS=n` (0: off).
  9-16 rows run `matvec_mma`'s two-tile form (`MM_RT` 2, #907, §320: its own launch beside the matmul's, `GraphLowerer.WideFewRowMmaRows`;
  the GEMM launches, their f16 copy of x and the split-K reduction are gated off those rows through `_launchCondition`, gate / up pairs stay
  one dual launch up to 16). `MatvecMaxRows` stays 8 for every target. `SHARPLIGHT_MV_MMA_MAX_ROWS=8` off, `SHARPLIGHT_MV_MMA2_MACROS` that form's macros.
  Never carry an f32 simdgroup MMA accumulator across K chunks on Apple GPUs: on the M6 it loses ~1e-3 relative from the second chunk on. Start each chunk
  from a zero tile and add its sums in f32 registers (`matvec_mma`, #907 §320; `FewRowsExactActivations` K = 8192 checks it).
  Q4_0 / Q6_K at 9-16 rows run `matvec_mma`'s per-block form (`MM_BLK`, #921, §324, Gemma 4 12B -14 %; 3-8 rows keep f32, Q6_K lost there; half A fragments from the raw quants via the 1024-bias trick, block scale
  once per 32-weight product, llama.cpp's `kernel_mul_mv_mma_blk` layout); Q4_K / Q8_0 have it behind `SHARPLIGHT_MV_MACROS=MM_BLK=1` (Q4_K's
  mins cost more than the form saves), `MM_BLK=0` forces the f32 `load8` form for A/B (`bench/results/s921/ab.sh`). Never reduce across a
  simdgroup with lane shuffles per chunk there: an MMA with an all-ones A sums the B rows far cheaper (Q4_K x sums: 40 % → 0 % overhead).
  Batched decode attention on Metal (#920, §323) is `decode` split-K + a separate `decode_combine` at every row count up to 64 (no flash, no
  fused combine there; at 9 rows only the split count changes). It is linear in rows because every sequence reads its own cache, at 117-129 GB/s
  (depth ~300) / 135-139 GB/s (~1100) against the M6's 143-145 GB/s read peak (`bench/results/s323/bw.swift`): judge its kernels by GB/s, not by row growth.
- CUDA int8 prompt GEMMs (`native_gemm_int8`, set for compute capability 8.9 and 12.x; `gemm_mmq_native.cu`, `GraphLowerer.NativeMmq.cs`;
  #182 / #215, benchmarks §147 / §155): on Ada (`native_gemm_int8_preferred` too) Q4_K / Q5_K / Q6_K / Q8_0 products from 65 rows run on
  int8 `mma.sync` with q8_1 activations; on Blackwell 12.x Q4_K / Q5_K from 65 rows too (256 before the raw ring, #388 §198; from 96 above 128 SMs, #390 §223; 65 re-checked at 66-96 tokens on 82 SMs, #461 §282), Q8_0
  (matmuls of at least 4096 x 4096) from 128, Q6_K from 1024 (#391 §199; `NativeMmqServes` / `NativeMmqMinRowsFor`) for N ≥ 4096 only
  (#394 §200, `NativeMmqMinColumnsFor`, `SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N`: narrower Q6_K weights such as attn_v [4096 → 1024] lower as with Q6_K off). Below a format's
  int8 threshold (`MmqMinRowsFor`) its matmuls must lower exactly as with the format off: the dual gate / up writes the down
  projection's q8_1 rows only from that reader's threshold (`Int8GemmMinRows`, `MQN_Y8_ARG` variant below), and the dual gemm_cm2
  serves pairs below their own threshold. So CUDA prompt
  logits on Ada and Blackwell carry 8-bit activation noise (Qwen3-8B Q4_K_M: 0.05-0.09 RMS from the CPU's f32 GEMM, f16 path 0.01-0.02); tests that pin prompt logits tightly on CUDA must
  disable `native_gemm_int8`. A/B: `SHARPLIGHT_NATIVE_MMQ=0` off; `=1` the Ada rules on any GPU from 8.0; `SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,...`
  / `_MIN_ROWS=n` override formats / rows; `SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_DEBUG_NOEPI=1,...` strips kernel parts for timing.
  The dual gate / up form writes the down projection's q8_1 rows itself (`MQN_Y8`, `ProducerQ8Copy`; f32 rows only when another node
  reads the product; #216 §187, `SHARPLIGHT_NATIVE_MMQ_DUAL_Q8=0` off). `bench/s216_mmq/bench_mmq.cu` times and checks the kernel
  standalone with nvcc (no dotnet round trip; usage in the file; it prints SM cycles per block, which do not move with the boost clock —
  compare those, µs drift by up to 7 % on the shared host; `bench/results/s189/harness.sh` A/Bs forms). The kernel is latency-bound (IPC ~0.4
  with 8 warps). Q4_K and Q5_K run the raw ring (`MQN_RAW`, #352 §189 / #357 §191: raw blocks by cp.async, weights in 3 stages,
  activations in 2 (`MQN_RXN`), Q5_K's high bits in two superblock slots, B fragments from the nibbles, scale table one step ahead;
  `NativeMmqSharedBytes(tileRows, raw, type)`: 79872 / 88064 B, bit-identical, 11-18 % fewer cycles; 21-30 % on Blackwell sm_120, #358 §197, so no compute-capability gate; harness `SM=120`); an epilogue lagged one B fragment
  behind the MMAs, a per-warp scale table (two steps in flight) and register prefetch of the next K32 block's fragments all measured slower.
  Q6_K runs it too (#378 §196, 98304 B: 2-byte-aligned blocks, so the copies take the 16-byte chunks around ql / qh / scales and readers
  add the block's offset m = (row address + 2 sb) & 15; ql with the activations in 2 stages, qh + scales + d in two superblock slots;
  10-15 % fewer cycles); Q8_0R stays staged but its scales arrive by cp.async two steps ahead (no WRegs). `bench_mmq.cu -DMQN_FMT=8`
  writes Q8_0R weights; `bench/results/s378/harness.sh` takes `CCBIN` and `@<kernel file>` variants (A/B against main's kernel copy).
  On fedora-ws nvcc 13.3 needs `-ccbin g++-15` (the default gcc 16 is too new). q / k / v groups of one format run as one launch
  (`MQN_MULTI`, `EmitNativeMmqMultiGemm`, #353 §192); each member splits K by `NativeMmqSplitOf` whether or not that form runs (the
  widest its own split, the others filling the SMs together), so it stays bit-identical to the members' own launches
  (`SHARPLIGHT_NATIVE_MMQ_MULTI=0`; `=own`: the members' own splits, as before #353). It gains little end to end: sibling launches
  already overlap on the concurrent lanes (`SHARPLIGHT_CUDA_CONCURRENT=0` shows the gap).
  Part-filled token tiles (#612, §298): the last tile of a batch copies only its live activation rows and runs only the A fragments holding
  them (`MQN_SKIP`; fragments interleave over the two warp rows, `MQN_FROW`; the step loop is instantiated per live fragment count, since a
  run-time test per fragment cost 40 %), so batches above 64 rows take 128-row tiles throughout (bit-identical; Q4_K_M prefill +15 % at 144,
  +23-33 % at 66-80 tokens); full tiles compile `MQN_SKIP=0` (`NativeMmqSkip`). gemm_cm2's own tail (Q6_K down projection at 129-256 rows)
  did not improve with 32 / 64-row tiles (-40 %), deeper K splits (2-5 %) or Q6_K on the int8 GEMM (-9 %).
- CUDA K-quant decode at 5-8 rows runs the skinny GEMM (`gemm_sk`), not the int-dot matvec (`IntDotMaxRows` 4 via
  `KQuantSkinnyFromFiveRows`, #209, benchmarks §148; `SHARPLIGHT_CUDA_KQ_SKINNY=0|1` forces; since #217 the matvec ties it there on Blackwell, §218.3),
  except on Ada (`native_gemm_int8_preferred`), where the matvec keeps all 8 rows (GPU time -23 to -29 % on 27-31B, #446, §218.4). Since #599 (§276)
  `gemm_kq_native` takes those 5-8 rows from the skinny GEMM (`NativeKQuantSkinnyRange`: single matmuls as their own launch, gate / up as the dual
  form from 5 to 64 rows; q / k / v stay separate launches below 9 rows); `SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9` restores the skinny GEMM; also the winner on 188 SMs (#600, §276.1: no SM-count gate). Vulkan keeps the matvec to 8
  rows: tight per-output test bounds there need `Rnd.ExactInt8` activations (random ones: an RMS bound; #620, §276). Its dual gate / up form takes the K split of one member's own launch (not of
  its 2 n-row grid), so it stays bit-identical to the separate launches (#387, `DualGemmTests`).
- Batch decoders fit themselves to the device (#210, benchmarks §154, docs/kv-cache.md "Defaults and sizing"): without a fallback,
  `CreateBatchDecoder` shrinks a default-sized paged pool, then halves its rows per step below `LlmModel.BatchTokens` (≥ 128) until
  `LlmModel.DecoderNeed` fits. Code that steps a `MultiSequenceDecoder` itself must chunk prompts by `dec.MaxBatchTokens`, not by the
  load option. `BatchBench --log` prints what the decoder gave way on. `BatchBench --slots 1` is a one-slot multi-sequence decoder
  (internal `CreateBatchDecoder(..., singleSlotSession: false)`; #247, §190): measure one sequence with it, not with `--slots 2`, whose
  idle slot's window ring costs ~0.8 GiB on Gemma 4 31B. Target decoders without drafts have no window margin (`WindowKvMarginFor`).
  Hosts (`LlmChatModelLoader`: `serve --slots 1`, Studio, the CLI REPL, the C API) serve one slot on that one-slot decoder too (#714: the
  `SessionBatchDecoder` reuses only whole contexts, so every new prompt was prefilled again), unless prefix caching is off; the public
  `CreateBatchDecoder(1)` still returns the session, which tests use as the reference path. Window boundaries a later prompt may continue
  from (shared prefixes, prompt ends) are kept cached longest (`IBatchDecoder.KeepKvWindow`, `KvBlockPool.Keep`, docs/kv-cache.md 2.8); the one-slot window pool holds one kept window beside the live one for them (`KvWindowBlocks.KeptWindowsFor`, #745).
  `windowSlots` / `ChatModelOptions.KvWindowSlots` (#366) sizes the window pool below every slot's ring; then every engine budget that
  reads `KvBlocksFree` / `KvBlocksNeeded` must also read the window gauges (`KvWindowBlocksFree` / `KvWindowBlocksNeeded`, docs/kv-cache.md 2.8).
  `BatchBench --engine N` runs N greedy chats through `InferenceEngine` on the bench's decoder (`--gen`, `--serial`, `--engine-out` ids);
  `bench/results/s375/engine.sh` + `compare.py` check token parity. Batched GPU output differs from serial at near ties (other GEMM shapes),
  so compare runs under the same batching (#375, §195).
- `DeviceInfo.ConcurrentWorkgroups` (#73, benchmarks §210) is derived from compute units x resident threads / 256
  (`DeviceInfo.ConcurrentWorkgroupsOf`; Vulkan NV / AMD core properties, CUDA SM attributes), 64 / 0 by device type only where the
  driver reports neither; discrete GPUs now have a nonzero hint (RTX PRO 4500: 492). Lowering rules meant for small devices must test a
  small bound (`SimtSmallDeviceWorkgroups` = 128), not "hint > 0"; A/B with `SHARPLIGHT_CONCURRENT_WORKGROUPS=0` (old discrete default).
  Conv tiles on large devices: §239 (#427). A/B at b1: warm both arms up and swap their order (a cold compile leaves the GPU in P5: up to 4x slower).
- Vulkan `a / b` is only 2.5-ULP accurate (RADV, RTX 4090; the Blackwell driver happens to be exact). Where an exact
  IEEE quotient matters (index/tie math that must match the CPU), prefer computing it on the host and passing it as
  constants (nearest Resize reads `ResizeNearestTable` index arrays, #67: the `div_rn` residual fma step in
  `spatial.slang` was not enough on the RTX 4090). The integrated RADV / llvmpipe devices are handy for reproducing such driver-precision bugs
  (indices from `vulkaninfo --summary`; they can move: fedora-blackwell lists RTX PRO 6000 0, RADV 1, llvmpipe 2 as of #466).
- `MatrixPrecision.Full` (`TaskLoadOptions` / `CompileOptions.MatrixPrecision`; toggle `SHARPLIGHT_MATRIX_PRECISION=full`, #76, benchmarks §208): f16 / bf16 weights keep f32-accurate activations (split-f16
  GEMM with whole weights, `SPLIT_W16`, or the f32 kernels). A new kernel that reads a plain f16 copy of x for a matmul on 16-bit weights
  must gate on `CoopUsable` / `LibraryGemmUsable` / `MoeTensorCoreGemm` or `FullPrecisionWeights(type)` (`SplitHalfGemmTests.FullPrecision*`).
  Matmuls marked `f32_activations` on 16-bit weights (#420, §222) take the same split form (`F32AccurateHalfWeights(n, type)`); CUDA's
  library / native f16 GEMM still serves them from its row threshold by intent (row-ranged f16 copy), `SplitHalfGemmTests.MarkedHalfWeights`;
  Vulkan has no such fallback: the split form at prompt-sized rows, f32 kernels for matvec rows / `SmallCoopGrid` / K not in 32-blocks (Z-Image F16 passes -28..-34 %, §222.1).
- Don't bake large tables into kernels as `static const` arrays (macro initializer lists): NVIDIA's Vulkan compiler copies a
  dynamically indexed one into every thread's local memory, and at 16 KB per thread (T5-large's position-bias table) that
  corrupted other models' memory and lost the device (#88). Pass them as `const:` buffers (`NewBuffer(BufferKind.Weight, "const:…", init:)`).
  `SHARPLIGHT_VK_PIPELINE_STATS=1` shows each pipeline's "Local Memory Size" (the NVIDIA driver reports it plus 2^36).
- Data one workgroup writes and another workgroup of the same launch reads (fused combines / reductions): on SPIR-V `DeviceMemoryBarrier`
  and an atomic counter are not enough, plain accesses may read stale L1 lines when the pieces share a cache line (#433: wrong rows in a
  third of `CachedAttentionFewLongRows` runs on an RTX 4090). Use coherent accesses (`storeCoherent` / `loadCoherent<4, MemoryScope.Device>`) and compile the
  kernel with the macro `SL_VULKAN_MEMORY_MODEL=1` (`SlangCompiler.VulkanMemoryModelMacro`, SPIR-V only; a `[require(vk_mem_model)]` does
  not switch Slang's memory model), gated on `LoweringOptions.CrossWorkgroupFences`. Cost in `decode`, Qwen3-0.6B f16 on an RTX 4090, GPU
  ms per step at depth 300 / 3000: 1 row 1.83 -> 1.84 / 2.04 -> 2.09, 4 rows 2.16 / 3.46 -> 3.52, 16 rows unchanged (separate combine: 1.94 / 2.10).
  In kernels use common.slang's `XWG_LOAD` / `XWG_STORE` / `XWG_STORE_MATRIX` (plain without the macro) and `AddCrossWorkgroupMacros` in the
  lowering (#445, benchmarks §250: gemm_kq's K split and the fused split-K GEMMs; +0-2.5 % per Q4_K step of 9-64 rows, the split itself saves 10-16 % on Qwen3-0.6B).
  No scalar `groupshared` flags beside fp8 cooperative-matrix tiles: a 4-byte `uint` made NVIDIA Vulkan compute wrong gemm_fp8 products
  (deterministic, unaffected by coherence; #540, benchmarks §304); splitk.slang's flag is a `uint4`.
- Vector loads through pointers: Slang emits `*(uint4*)p` to SPIR-V with the element alignment (`Aligned 4`), and NVIDIA's Vulkan
  compiler then splits it into 4-byte loads (CUDA C++ assumes 16). In GEMM fetch paths use `LOAD16A(p)` (common.slang,
  `loadAligned<16>`) or `LOAD_U4_ALIGNED` for addresses that are 16-byte aligned (#160, benchmarks §139: Q4_K gemm_cm2 up to
  -14 % on Vulkan). The effect varies by kernel and format (gemm_cm2's `GEMM_X_ALIGN` / `GEMM_W_ALIGN`), so measure. Stores too:
  `STORE16A(p, v)` (conv_cl's 16-byte items: reduced-precision resnet50 b8 -23 % on Vulkan, #468 §265). Not everywhere: conv_cm's weight loads
  with `LOAD16A` were 3-8 % slower on Vulkan (#575 §313). Tools:
  `SHARPLIGHT_DUMP_KERNELS=dir` also writes each kernel's `.spv` (`spirv-dis`); `SHARPLIGHT_CUDA_TRACE=1` prints CUDA register
  counts; `BenchTests.MatMulPrefill` runs on both providers (`bench/results/s139/mb.sh`).
  Outside the GEMM fetch paths (#189) the matvecs (`MV`), gemm_kq (`KQ`), the skinny GEMM (`SK`), mmvq (`MQ`) and attention K / V loads
  (`ATT`) have aligned forms (`MV_U4` / `MQ_F4` / ... in common.slang, macro `SL_A16_<family>`). The lowering sets MQ and MV, and SK for E4M3
  weights, on devices with `aligned_vector_loads` (Vulkan on Blackwell, #517, benchmarks §287; Ada unmeasured): Q4_K_M steps of 1-8 rows -3 to -30 %;
  SK loses 2 % on Q8_0, KQ / ATT gain nothing. `SHARPLIGHT_ALIGNED_LOADS=MV,MQ,...` (SPIR-V / Metal only) replaces that choice, `0` turns all off.
  Check with `AlignedLoadKernelCodeTests` (no device). New such loads must be provably 16-byte aligned
  (common.slang lists what guarantees each): a wrong declaration gives wrong results on NVIDIA Vulkan. CUDA reading the address as a vector is not enough,
  check for lowering gates on `AlignedVectorAccess` (int-dot matvecs at K % 64 != 0 run on Vulkan only, `MQ_X4`).
  Vulkan device indices are not stable (fedora-blackwell's NVIDIA card was index 0 in #517, the RADV iGPU 1): pin with `VK_DRIVER_FILES`, check the `device:` line.
- conv_cl inputs (#575, benchmarks §313): a value read by conv_cl gets its channels-last 16-bit form (plain `YS_PLAIN`, or the scaled
  form's `YS` + exponents) from its producer's store (conv_cl / conv_cm / conv_dw / pool / Resize, `ScaledOutputFor`), and concatenation parts
  are written into their channel ranges. A staging launch (`conv_cl_stage`) per conv cost reduced precision ~20 % on NVIDIA Vulkan. A new
  producer kernel of such inputs takes the `YS` macros (conv_epilogue.slang / conv_ys.slang); `SHARPLIGHT_CONV_CL_SHARED=0` /
  `SHARPLIGHT_CONV_CL_SCALED_SHARED=0` stage per conv for A/B.
- Grouped MoE gemm_cm2 (Vulkan, #66, benchmarks §142): the dual gate / up launch stores the down projection's expert-sorted f16 rows
  itself (`MOE_Y16`, as CUDA's `NM_Y16`; `MoeSortedStore.Producer` covers gemm_cm2 and the native GEMM, `SHARPLIGHT_MOE_SORTED_STORE_CM2=0`
  for the old f32 store + gather). Its 128-row tile is at 255 registers: check `SHARPLIGHT_VK_PIPELINE_STATS=1` (local memory = spill)
  after touching it; extra per-thread state (scale staging, more prefetch sets) measured slower (§142.4).
- Vulkan prefill q / k / v groups with biases (bf16 / f16, #202, benchmarks §209) run one unsplit `MULTI` gemm_cm2 from a wave of tiles
  (`EmitMultiGemmDense`, `SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS=0` off); without biases it gained nothing in wall time: profiled launches don't
  overlap, real ones do, so A/B with `--bench`, not `SHARPLIGHT_VK_PROFILE`. A MoE block's slot sum is folded into the residual Add + RmsNorm
  that reads it (`FindSlotSumReaders`, both providers, bit-identical, `SHARPLIGHT_NO_SLOT_SUM_FOLD=1` off). MXFP4 on `gemm_nv2` is 2x slower.
- Sharplight.Vulkan.Tests in one process grows past 45-77 GB (#202, #430; `-maxThreads 4` hit a 45 GB cap, `-maxThreads 2` was at 65 GB after 10
  minutes): run it in batches of classes (`-list classes`, then `-class A -class B ...`; ten batches stay under 45 GB), each under a cap that
  protects the other agents: `systemd-run --user --scope -p MemoryMax=45G -p MemorySwapMax=0 dotnet <suite>.dll ...`.
- Vulkan `fe` at head size 512 (Gemma 4's global layers; FE_REG + FE_DS = 2): q8_0 caches run it too (rows converted to the f16 tile,
  `SHARPLIGHT_ATTN_FE_Q8=0` for the old `fa` / per-(head, query) kernels; #198, benchmarks §146). Every 512-wide form sits at 255 registers
  on NVIDIA Vulkan (192 for the query fragments and output accumulators), so changes that add live state or branch around the
  coopmat accumulators spill: 32-key tiles (`SHARPLIGHT_ATTN_FE_WIDE_KEYS=32`, K / V sharing one 48 KiB buffer) were ~5 % slower, a
  skipped rescale 1.4-5.6x slower. Cooperative-matrix-2 attention (`fc2`, `SHARPLIGHT_ATTN_CM2=1`, #208, benchmarks §149) works (paged
  caches too: one clipped tensor load per page; clip coordinates are matrix coordinates and move the slice origin) but is 3.3x (f16) /
  4.0x (q8_0) slower than `fe` on driver 610.57: even without its softmax, the driver's workgroup-scope loads and products cost 2.5x `fe`.
  Re-measure on new NVIDIA drivers before building on workgroup-scope matrices.
- CUDA prefill attention (`attn_prefill_native.cu`): single-sequence passes of 16-64 query tiles split the last wave's tiles into key
  ranges (`FN_TAIL`, #59, benchmarks §141; `SHARPLIGHT_ATTN_TAIL=0` off, `=1` forced) where `TailSplitModel` (host replay of the block
  schedule, per SM count / heads / tiles; keep it in step with the kernel's candidates) gains ≥ 5 %, 4 % above head size 128 (#205, §242; checked on 82 SMs, #516 §242.6). The plan depends on the SM count, T and n_past, so split rows
  round differently from the plain grid (deterministic per GPU and shape). `bench/s58_attn/bench_attn.cu` times the kernel alone
  (`-DFN_TAIL=1 -DFN_SLOTS=<SMs>`), and `bench/s141_tail_sim.py` models the block scheduler.
- 16-bit recurrent states (`AdapterOptions.RecurrentStateType`, `--reduced-precision` → bf16): `GatedDeltaRule`, `SelectiveScan` and
  `Wkv6/7` keep f32 math and round the state after every token (`state16.slang` on the GPU, `RecurrentState16` on the CPU; the
  chunked delta rule and the chunked Mamba-2 SSD scan after every 64-row chunk, #11 / #114, the chunked Wkv7 after every 32-row chunk, #161). Keep that rule in new recurrence kernels: it makes outputs independent of how
  rows are batched, which speculative verification and prefix-cache snapshots rely on.
  Chunked RWKV-7 (`wkv7_chunked.slang`, #161, benchmarks §207): f32 without matrix units, head size 64, three launches (chunk-parallel
  prep, sequential S ← Ac S + Hc scan, chunk-parallel outputs); the intra-chunk matrices take exp(G_t − G_s) per element, so any decay
  is safe without FLA's 16-row sub-chunks. Avoid fully unrolled triangular loops in Slang: a 32-row register-array inverse took
  21 s per compile (now ~1.5 s with runtime outer loops); time `CompileLibrary(...).Code` with `SHARPLIGHT_COMPILATION_CACHE=off`.
  It serves runs from 128 rows (`SHARPLIGHT_WKV_CHUNK=1`: from 64; Vulkan #421, §207.1, CUDA #482, §207.2). Per-launch profiler sums can mispredict such A/Bs
  (7.2b: +37 % kernel time, 1.3 % less prefill time): decide with unprofiled runs in rotated order.
  FLA's split form of the chunked delta rule (stored per-chunk states, chunk-parallel outputs) was measured slower than the
  fused sequential pass on both providers (#115, benchmarks §134; patch in `bench/results/s134/`) — don't redo it without a new idea.
  ONNX `LinearAttention` takes the chunked kernels for every rule (`NO_DELTA` for linear / gated) and grouped query heads (`KV_REP`: one virtual
  head per query head, state carried per query head; #159, §159); only per-key-dim decay stays per-column. `KV_SHARED` (#277, §219) computes
  the k planes, G, the solve and Tb once per key/value head (one prep workgroup per key/value head writes its query heads' P planes;
  `SHARPLIGHT_DELTA_CHUNK_KV_SHARED=0` off). The state pass is latency-bound (time follows the serial products per chunk, not the
  workgroup count), so one state per key/value head with a loop over its query heads would be slower: don't build it without a new idea.
  CUDA loads the chunk kernels' device-memory f16 fragments through a `uint*` (`WORD_FRAGS`; `sl_ld16`'s 4-byte element path: one load per
  word + `movmatrix`; #164, §204; faster for every form and plan on Blackwell too, §240). Keep such choices compile-time: a run-time alignment branch per fragment made the kernel slower. Time it
  with `BenchTests.ChunkedDeltaRule` (both providers).
  `delta_chunk_state` skips the Tb / P tiles above the diagonal, so prep kernels must keep both lower triangular in 16-row tiles; the SSD
  prep shares C Bᵀ across `SSD_HPW` heads (per-batch variants; at least 3/5 of the compute units in workgroups, #556 §308). State plan (#422, §229): 16 columns
  × 8 subgroups while heads × blocks × runs ≤ `ComputeUnits`, else 32 × 8 (`DeltaChunkFitColumns`, per-batch variants); beyond that 32 × 4, and on
  CUDA SSD 64 × 8 below 3072 rows (`DeltaChunkLongRows`, §205; 64 columns exceed Vulkan's 48 KB of shared memory). CUDA splits the state
  into f16 planes from the accumulators' registers (`REG_SPLIT`, mma element layout of `cuda_mma.slang`; Vulkan with `MatrixMmaLayout`, verified by
  the kernel, for two parts from 32 columns: at 16 it is slower on the RTX 4090; from 16 with `narrow_state_register_split`, Blackwell, #556 §308) and
  double-buffers G / dt, so it has no barrier after step 7: anything new that step 1 or the chunk start writes to shared memory must not
  be read by step 7. `ChunkedKernelCodeTests` compiles every chunked form to SPIR-V without a device; `SHARPLIGHT_DELTA_CHUNK_MACROS=NAME=v,...`
  passes experiment macros to the three kernels.
  Segmented SSD pass (#423, benchmarks §224; f32 states, single runs of ≥ 1024 rows, 2048 on Vulkan (#463, §224.1), no snapshots): when heads × column
  blocks leave resident slots idle, `delta_chunk_state` (`SEGS`) runs the run's chunks as 2-4 segments in parallel from zero states,
  `delta_chunk_segpass` folds their end states (S_{s+1} = exp(D_s) S_s + E_s; final state, f16 B planes) and `delta_chunk_segfix` adds
  exp(pre_t) Q_t S_s^T to the later segments' outputs (128 columns of several heads per workgroup sharing the staged C planes; bound
  by the outputs' read-modify-write). Segment count from the wave model in `SsdSegmentsFor`; `SHARPLIGHT_SSD_SEGMENTS=0` off, `=n`
  forced. Not exact against the sequential pass (logits of granite-4.0-h-tiny move by ~0.16 RMS
  on a 4.5k prompt at equal CPU-oracle error), which is why 16-bit states and snapshot rows keep the sequential pass. The delta
  rule cannot segment this way: its state transition is a DK x DK matrix per chunk, not a scalar decay.
  Metal (and MoltenVK) have no `matrix_f16` (only `matrix_f16_8x8`), so `ChunkedDeltaPlan` is null there and every SSD run, ChunkedSsdTests'
  included, takes the token-by-token `ssm_scan`. That kernel applies the decay as `fma(S, ssm_expm1(dt' A), S)` (#783): with small dt' the decay is
  within ~1e-5 of 1, where the Apple GPUs' `exp` is off by a consistent ulp, which the state summed to 24x the CPU's float64 distance. Check scan
  precision against float64 (`ChunkedSsdTests.SequentialScanMatchesFloat64Reference`), not against the oracle alone.
- MoE experts on disk (`ExpertStore`, `--experts-on-disk`): the slot cache evicts by frequency (#5, benchmarks §138;
  `SHARPLIGHT_EXPERT_CACHE_POLICY=slru` for round 6's policy). Tune policies offline: `SHARPLIGHT_EXPERT_TRACE=<file>` records each pass's
  experts, `bench/expert_cache_sim.py <file>` replays it (LRU / SLRU / frequency / Belady). Layers with experts
  on disk decode on the CPU alone (the GPU split for them lost on every host and was removed, #473); the split of resident experts picks its
  share by measured time, so those runs are not reproducible text-wise (§151.4).
  Next-layer prediction (#181, §145): `ExpertPrediction` rewrites the graph after placement (re-plans) when ≥ 2 expert groups are on disk:
  the next layer's router chain (norm → top-k) copied onto this layer's MoE-norm input, ending in an `ExpertPrefetch` node; the planner
  puts those nodes on the CPU fallback in segments of their own (`PredictionNodes`), so layer segments and CUDA twins are unchanged.
  Predicted slots are held (`Slot.Predicted`) until the predicted weight's next `Acquire`. `TaskLoadOptions.ExpertPredictionLayers`
  (0 / 1 / 2; toggles `SHARPLIGHT_EXPERT_PREDICT=0|trace`, `_AHEAD`), `SHARPLIGHT_EXPERT_PREDICT_RANKS` (default 5 of 8); replay traced predictions with `expert_cache_sim.py --predict 3,5,8`.
  Round 9 (#204, §144): a slot the store takes must be unevictable (pinned, `Loading` or `Predicted`) from `Take` until its read is
  submitted, or a later `Take` in the same loop picks it again (the frequency policy prefers newcomers) and two reads fill one slot. With
  experts on disk on an offloading placement the automatic rows per pass are 2048 (each prompt pass reads nearly every expert). `P` trace
  lines carry normalized router scores; `SHARPLIGHT_EXPERT_PREDICT_MASS` / replay `m0.8`, `w0.1` admit by score, measured no better than
  a rank count. To check outputs, compare `--logits` files with a resident-experts run at the same `--batch` (texts of 64 tokens hid the race):
  the automatic rows differ (disk 2048, resident by free VRAM, e.g. 512 at `--gpu-mem 16.4`), and different pass sizes move Flash-Next's
  logits by ~0.1 RMS (#911, §316), so pass `--batch 2048` to the resident run. `--expert-prefill cpu` differs by design (disk layers' prompt rows on the CPU).
  Round 10 (#213, §151): `ExpertPredictionLayers = 2` / `SHARPLIGHT_EXPERT_PREDICT_AHEAD=2` (opt-in, `_RANKS2`) also predicts the routed layer after the next; it does
  not pay off where reads are bandwidth-bound. Emulate slow drives with `SHARPLIGHT_EXPERT_READ_LIMIT_MBPS` / `SHARPLIGHT_EXPERT_READ_LATENCY_US`
  (thread reader) and replay with time (`expert_cache_sim.py --read-time T --read-latency L`, admission `A+B`).
  Round 11 (#235, §156): `ExpertReadTuning` — a store that owns its reader times single reads and batches at its first layout, doubles the
  reader's depth (up to 64; `IExpertReader.TryWiden`: threads start, io_uring's ring has room for 64 and caps in-flight reads in software, #257 §157) while throughput still scales, and sets
  `ExpertStore.PredictsAllRanks` when a read alone takes ≥ 8 reads' share of the bandwidth (`ExpertPrefetchOp` then reads every rank unless
  `_RANKS` / `_MASS` are set). `SHARPLIGHT_EXPERT_READ_LATENCY_US` with `SHARPLIGHT_EXPERT_READER=io_uring` emulates the latency on the ring (a linked kernel timeout before each read, so latency + transfer are serial; the thread emulation overlaps them). `SHARPLIGHT_EXPERT_READ_AUTO=0` off; an explicit `TaskLoadOptions.ExpertReadDepth` (or `SHARPLIGHT_EXPERT_READ_DEPTH`) keeps the depth. Stores
  given a reader (tests) don't tune. On fedora-ws (62 GB, shared) big-model CPU runs need `--batch 64`: the automatic 2048 rows OOM.
  Round 13 (#264, §160): chunked prompt passes (more predicted experts than a quarter of a pool) predict their first chunk
  (`ExpertStore.Predict(firstChunk: true)`, trace lines `C`; `SHARPLIGHT_EXPERT_PREDICT_CHUNKS=0` off). Each weight reads at most its own
  pool's chunk, and only into slots beyond two chunks of the pool, retried at every `Acquire`. Predicted slots stay unevictable until their
  weight's next `Acquire`, so a new read-ahead path must keep room for the current layer's chunks, or `PinLocked` throws "no free slot".
  Round 14 (#269, §164): on CUDA (`IComputeDevice.StreamsFromExpertCache`) the disk layers keep their streamed compilations, so prompt
  passes run on the GPU: `CudaSegment.CopyDiskExperts` fills the whole bank from the cache's slots a chunk at a time (acquire, read the next
  chunk ahead, copy, release), logits bit-identical to resident experts on the same placement. `TaskLoadOptions.ExpertPrefillOnDevices` /
  CLI `--expert-prefill cpu` keeps them on the CPU (no env var). `PlacementPlanner.StreamedSegments` looks past the prediction-only CPU
  segments before a layer's experts: before #269 they left disk placements with one streamed / sparse twin instead of one per layer.
  Round 15 (#298, §202): the copy loop acquires with `chunked: true`. That holds the pending predictions back, so they don't queue ahead
  of the layer's own chunks, and keeps the weights' predicted slots unevictable across the pass's chunks; `EndChunkedPass` frees the
  leftovers. Once every remaining read of the layer is submitted, `ExpertStore.ReadAheadPredictions` reads the next layer's whole predicted
  set (cached ones held too), keeping one chunk of each pool takeable, during this layer's compute.
  Round 16 (#398, §203): on 68a2a82ba96a's real drive both caches prefill in 2.8 s (within 0.3 s of the drive). A smaller read-ahead reserve
  or reading ahead at each chunk's release measured no gain.
  Vulkan (#405, §206): the same paths where the device imports host memory (`HostMemoryImports.TryImport(committed: true)` for the slot pools).
  The fill loop is `StreamedDiskBanks.Fill`, shared with CUDA; it runs on the model's own thread, not a worker, because two layers' chunks at once
  would exhaust a pool. fedora-ws has Qwen3.6-35B-A3B UD-Q4_K_M in `~/models/gguf/Qwen3.6-35B-A3B/`.
  Round 17 (#406, §230): `SHARPLIGHT_EXPERT_READER=io_uring` + `_READ_LIMIT_MBPS` paces the ring (agrees with the threads' emulation). The CPU
  segments of one compiled graph share their transient activations (`CpuSharedArena`, per `StateScope`): only pinned buffers (inputs, outputs)
  persist between runs, transient `TRef.P` is null until the first `Execute`. Layout: `CpuArenaPacker` (best fit; buffers >= 16 MB on the most
  recently released bytes if that costs <= 1/8 more, #505 §273; confirmed on the 8-CCD EPYC 7663, cap kept, #598 §273.1): on L3-sized activations the layout alone moves elementwise ops by 10-30 %. Mapped lookup tables don't count in the expert cache's budget.
  fedora-blackwell has Flash-Next UD-IQ1_S in
  `~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S/`. Compare VRAM by nvidia-smi.
  Round 18 (#472, §266): a router behind a stream mixer (hyper-connections) is predicted from the streams through the next layer's mixer; those copies
  run in a GPU segment of their own (`ExpertPrediction.OnLayerDeviceAttribute`) — inside the layer's segment they grew the activation arena.
  Round 19 (#583, §317): `CompiledModel.Run` asks `ExpertStore.PredictsPass(rows)` once per pass and skips the prediction-only segments
  (`PlacementPlanner.PredictionNodes`) on "no". `PredictionGateState`: passes > 16 rows always predict; decode passes skip while the decayed mean of
  the experts they read (misses + read ahead used) is ≤ 1, else ABBA trials of 32 + 32 passes pick the mode with the shorter median time between
  passes (predicting must win by 2 %) for the next 128 passes that read. Trace lines `G` (rows, reads, decision, reason, ms) and `T` (trial medians); `SHARPLIGHT_EXPERT_PREDICT_GATE=0`
  (and `_ROWS`, `_READS`, `_DECAY`, `_TRIAL`, `_RUN`, `_MARGIN`); tests that count predictions set `ExpertStore.Gate = PredictionGate.Always`.
- Mapped weights (#472, §266; Linux, `MappedMemory` = madvise): `TableReadAhead` queues the rows gathered from a mapped table ≥ 64 MiB
  (a fault reads around itself: 25 GB for 2.5 MB of n-gram rows on btrfs; `SHARPLIGHT_TABLE_READ_AHEAD=0`), `MappedWeightWarmup` reads the CPU segments'
  mapped weights in the background from the start of the compilation when they fit (`SHARPLIGHT_WEIGHT_WARMUP=0`; on macOS through 8 MiB file reads + touches,
  `MappedFileReads`, shared with Metal's `MappedFilePrefault` as linked source, #937). To time cold runs, drop the files
  (`dd oflag=nocache conv=notrunc,fdatasync count=0`) and check with `fincore`.
- Segment I/O memory (#471, §233): values crossing a slot's segments live in one shared memory by live range (`SegmentIoPlan`, CUDA, Vulkan and Metal (#487);
  `SHARPLIGHT_SHARED_SEGMENT_IO=0` = own buffers). An input buffer may be the producer's output or share bytes with a later value: kernels must
  never write a segment input. `IComputeDevice.SharedSegmentIoCopies` = copies of the plan a device keeps (0 = none, Vulkan 2 with staging, Metal 1: views into one shared-storage buffer).
  `PlacementPlanner` counts I/O, activations (`SegmentMemoryEstimator`, live bytes x 2.5) and streamed banks against `--gpu-mem`; the driver's
  context and kernel code (0.8-1.1 GiB on CUDA) come on top.
  Out-of-memory retries (#585, `CompiledModel.Compile`): the next placement keeps free the failed plan's `PlacementPlan.HeadroomPerSlot` (room it
  thought it left, less the available-memory drop still visible after freeing the attempt) plus what the rest lacked (`MemoryShortfall`, which
  skips weights the compiled segments or other models already hold). Keeping only the lack free re-placed the same groups (Hy4-flash CUDA: 744 MiB
  headroom, ~0.66 GiB of kernel code growth, three identical failures); counting a shared 34 GiB weight twice put 32 of 79 GiB on Vulkan.
  `PlacementRetryTests` simulate it with byte-counting devices; `SHARPLIGHT_LOAD_TIMING=1` prints lack, headroom and the new reserve.
- Weight splitting (#747, #758, #768): devices without sparse binding report `IComputeDevice.LargestWeightBuffer` (Vulkan: the largest allocation;
  profiles: `max_memory_allocation` when `sparse_binding` is False; Metal: `maxBufferLength`), and `CompiledModel` rewrites larger `MatMul` /
  `Gather` / `MatMulId` / `CodebookMatMul` / convolution (grouped, transposed, deformable) weights into row pieces before planning (`WeightSplitting`,
  `GraphRewriter.InsertBefore`; docs/hardware.md). Expert banks split by rows of every expert (`ExpertRowRanges`, same ids, concatenated); only
  where one row of all experts exceeds the limit by expert ranges, whose id / mask nodes carry `split_expert_ids` (the planner's expert region takes them).
  Split `MatMul` products store their columns in place into the joining `Concat` (marked `split_products`, #759, `GraphLowerer.SplitProducts.cs`):
  `Y_STRIDE` = the concatenation's width; split-K partials stay dense rows of N (only reductions store with `Y_STRIDE`); paths not audited
  for it (int8 / fp8 / fp4 / library / split-f16 / gemm_sg / fused split-K) compute densely and copy (`→columns` launch); off with
  `SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1`. `SplitProductColumnsTests` (Vulkan: lowering without a device + in-place vs copy form bit for bit).
  The activation arena is one allocation too: keep test activations well below the simulated limit. Simulate a phone with `DeviceMemoryLimits.MaxAllocation` +
  disabled feature `sparse_binding`; 68a2a82ba96a has no llvmpipe installed: extract `apt-get download mesa-vulkan-drivers` and point
  `VK_DRIVER_FILES` at its `lvp_icd.json` with an absolute `library_path`.
  Vulkan `WeightSplittingTests` (expert-row banks, expert ranges at K=16384, grouped / transposed convolutions with a strided input `Slice`)
  pass on llvmpipe in ~30 s: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json dotnet run --project tests/Sharplight.Vulkan.Tests -c Release -- -class Sharplight.Vulkan.Tests.WeightSplittingTests` (#989).
  Row-split banks stream on Vulkan (#991): a piece's experts are read from the mapped bank it was cut from (`WeightSourceMemory.PartPointer` /
  `TryGetHostRange`: one host import per bank), so CPU expert layers keep sparse / selected-expert streamed compilations
  (`StreamedExpertsTests.RowSplitExpertBanksStreamSelectedExperts`); CUDA / Metal still copy such pieces whole or skip sparse (#1009).
- NVIDIA Vulkan (610.57): after a refused host-memory import the next large `vkAllocateMemory` calls fail although memory is free, until a small one
  succeeds (#488, `MemoryAllocator.ClearRefusedImport`, `HostMemoryImportTests`). File mappings on btrfs are refused on fedora-blackwell, so an
  out-of-memory right after a load starts streaming is not necessarily the planner: read the heap figures in the exception.
- ONNX maps and ImageDecoder (#54): ai.onnx.ml map values are keys / values tensor pairs in the translator (`OnnxTranslator.Maps.cs`; graph
  I/O `name.keys` / `name.values`, ZipMap's sequence of maps `[C]` keys + `[N, C]` values). `tools/gen-onnx-ml-tests.py` writes the map
  cases (MapProto / SequenceProto data). ImageDecoder folds constant bytes and decodes runtime bytes in the IR `ImageDecode` op (CPU only,
  #237; fixed `[H, W, C]` with `OnnxImportOptions.ImageSizes` / a declared shape, else flattened `[H·W, C]` + `OnnxOutputLayout.OuterSymbols`).
  Codecs live in the leaf project `Sharplight.ImageCodecs` (`ImageCodec.Decode`): own JPEG, JPEG 2000, WebP, Netpbm and TIFF decoders
  bit-exact with Pillow (libjpeg-turbo / OpenJPEG / libwebp), which the node tests compare exactly — StbImageSharp's JPEG is ±2 off, so keep
  it for PNG / BMP / GIF only. `Sharplight.ImageCodecs.Tests` compares fixtures with Pillow decodes (`tools/gen-jpeg2000-tests.py`,
  `tools/gen-webp-tests.py`; a venv with `pillow numpy` is enough). `ImageCodec.Decode(data, maxPixels)` checks the header's size before
  any image-sized allocation (`ImageTooLargeException`, #255; `ImageDecodeOp` passes its compiled bound) — a new decoder must call
  `PixelLimit.Check` right after parsing its dimensions. JPEG 2000 tier-1 runs code-blocks in parallel and the wavelet column passes on
  `Vector<T>` lanes; keep them bit-exact (no FMA, same operation order as the scalar lines). Tier-1 (`CodeBlockDecoder`, #297, benchmarks §173) uses OpenJPEG's
  per-stripe-column flag words and a branch-free `MqDecoder.Decode` on registers held in locals; conditional (`?:`) selects there
  compile to branches and cost ~50 %, so keep the mask arithmetic, and time it single-core (`DOTNET_PROCESSOR_COUNT=1 taskset -c N`).
- Load-time and connection work must not block thread-pool threads (#386: cold compiles grew a server's pool to 160 threads, 4-5 s
  waits for every awaited continuation): blocking bodies go on `LoadThreads.ForEachAsync` / dedicated threads, short parallel loops of a
  load take `LoadThreads.Options` (bounded dedicated scheduler), timed reads use `TimedReceive`, never `Task.Run(blocking).WaitAsync`.
  Check with a thread-pool probe in the hosting process (docs/api-overview.md "Threading contract").
- Cancellation (#638, docs/api-overview.md "Threading contract"): a model's lifetime token (`TaskModel.CancellationToken`, `LlmModel`'s
  `_cancellation`: `TaskLoadOptions.CancellationToken` linked with the token given to `Load`) goes into every `CompileOptions` the model builds;
  a new compile path of a loaded model must pass it too (`PlacementFor`, `VisionEncoder.Create`, `PackedBatchRunner.Compile`). `ModelHost` keeps one
  `CancellationTokenSource` per load (`CancelLoad`, unload while loading, dispose); a cancelled load ends `Unloaded` with `ModelLoadCanceledException`.
  Kernel compiles take the load's token too (#682: `SlangCompiler.Compile` / `CompileLibrary` / `CompileCuda` overloads with a token, the lowering
  passes `_opt.Compile.CancellationToken`): a queued Slang job is skipped when every request for its kernel was cancelled before it started
  (`CompiledKernel.AddInterest` / `TryStart`; faults with `OperationCanceledException`, leaves `_memCache`, so the next request queues it again).
  #647: request tokens cancel lazy compiles through `TaskModel.CompileComponent(..., CancellationToken)` / `Compile(..., CancellationToken)`
  (the request is detached once the compile returns, so cached graphs stay usable); a new client compile on a request path must pass its token.
  Segment constructors take kernels synchronously (state-reset launches): call `KernelLaunch.WaitForKernels(launches, options.CancellationToken)`
  before such launches, or a cancelled cold load waits for every queued Slang / NVRTC compile (CUDA Qwen3-0.6B: 14.5 s -> 0.12 s,
  `LoadProgressRealTests.CancelDuringKernelCompile_EndsTheLoadPromptly` with `SHARPLIGHT_COMPILATION_CACHE=off CUDA_CACHE_DISABLE=1`).
  `ModelHost` cancels set `LoadCancelRequested` under the gate and `DoLoad` checks it before publishing; `LoadAsync`'s token cancels a load
  only its caller still waits for, a request's token never does.
- Split-K variants (#479): a loop that probes row counts for (tile height, split) pairs must visit every tile count of every height, or a row
  count below the compiled maximum has a reduction but no partial GEMM and sums stale scratch. The splits depend on the compute units, so
  it shows on one GPU only; `SplitKVariantTests` lowers for several unit counts without a device. Symptom: `SHARPLIGHT_VK_LIST_LAUNCHES=1` lists
  a `split-k reduce` without its `split-k`.
- Split-f16 activations (#69, benchmarks §211): a LayerNorm whose output feeds a split-f16 GEMM writes the split rows itself
  (`GraphLowerer.SplitCopies.cs`, rows.slang `LN_SPLIT` 1 = also f32, 2 = split only once `ReadersUseCopy` holds; `SHARPLIGHT_NORM_SPLIT_COPY=0`
  off). `SplitReaderCode` mirrors `PlanMatMul`'s split-GEMM conditions: keep them in step when that plan changes. Rows of up to 512 values
  split by `split_rows_narrow` (`SHARPLIGHT_SPLIT_ROWS_NARROW=0` off). Split values must stay bit-identical to `split_rows` of the f32 rows.
  Split-f16 GEMMs feeding another split-f16 GEMM (GELU MLPs, #429, benchmarks §303; CUDA C++, strict only) write block-split rows (one scale per
  32 values, `ActivationCode.SplitF16Blocks`) from their store / split-K reduction (`Y_SPLIT`, straight from the mma accumulator registers), read with
  `X_BLOCKS` (per-step scales, staged with the x tile); other row counts run `split_blocks`. `SHARPLIGHT_GEMM_SPLIT_COPY=0` off.
- ONNX decode attention (#71, benchmarks §212): the fused Attention takes additive masks with a head extent of 1; GenAI exports
  `Tile` the bias over heads, which `HeadInvariantSource` (OnnxTranslator.AttentionPattern.cs) looks through. Split-K matvecs
  (`matvec_sk`, `matvec_sk_multi` members) iterate over `load_step` / `step_x` steps (Q4_0 on CUDA C++: half blocks of 16 weights, `MV_Q4_HALF`;
  SPIR-V / Metal keep 8-weight groups, since the half-block step is 30-45 % slower on NVIDIA's Vulkan driver, §212.5); a new member
  loop or variant must use the same step, or rows stop being bit-identical across MV_COLS / members.
  #437 (§231, patches in `bench/results/s231/`): on the RTX PRO 4500 these Q4_0 matvecs already run as fast as the same kernel standalone
  (`q4_matvec.cu`); wave-sized persistent grids, multi-wave dependent launches with an L2 prefetch, a Q4_0 repack (aligned 8 / 16-byte code
  loads) and the rotary key written into the present slice were all measured no faster. Don't redo them without a new idea.
  An L2 prefetch of o_proj's weights during the attention chain (#545, §261, `bench/results/s261/prefetch_chain.cu`) gains only from a
  side launch nothing joins until later. Built in #568 (§299): `GraphLowerer.WeightPrefetch.cs` emits `weight_prefetch.cu` (2 blocks of bulk
  L2 prefetches, 2 MiB) for a ≥ 2 MiB weight whose matmul reads an attention's output, as a `KernelLaunch.Detached` launch with
  `StartsAfter` = every launch writing the query (alternatives per row count; back past an elementwise rotary batch to the q / k / v matvec),
  rows ≤ 4, CUDA C++ targets with `tensor_copies`. Only `CudaSegment.LaunchWithEdges` runs detached launches (the lanes' own detached stream,
  joined at the step end); every other path skips them, and nothing may conflict with or depend on one. GPU step -0.3 to -1.1 % on
  phi-3.5 / Qwen3-8B / Mistral-7B / gemma-3-4b, outputs bit-identical; `SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0` off (`=n` KiB, `_BLOCKS=n`).
  Arena placement (#589, §271): `ActivationAllocator` keeps scratch (`Temp`) and values off bytes freed in the last 2 dependency levels where
  other free memory fits (scratch also in the free top below the high water), so a new writer does not wait for an unrelated launch's last read
  (WAR) and split its hazard batch; a placement change elsewhere (#574) can shift every later one. `SHARPLIGHT_ARENA_FRESH_LEVELS=0` = plain first
  fit, `SHARPLIGHT_ARENA_FRESH_VALUES=0` = scratch only (values in the free top grew arenas up to 58 %). Placement never changes outputs.
  Bytes whose producer and readers are all ancestors of the unit being lowered are not fresh (#595, §272: skipping them only cost L2 locality,
  also with concurrent launches off); pass the freed bytes' owner to `ActivationAllocator.Free` (a root value or the unit index), or they count as fresh.
  `SHARPLIGHT_ARENA_FRESH_ANCESTORS=0` = §271's rule. Refinements (direct inputs only, §271 first; #597 §275) only move the YOLO heads' greedy
  batch pairing: ±1-2 % per model with no rule better everywhere. Don't tune the arena for one model's batches.
  CUDA graph edges (#603, §278): a captured step graph orders each launch after the launches it conflicts with only
  (`HazardTracker.Dependencies`, transitively reduced; `CudaSegment.LaunchWithEdges` puts chains on the stream + 3 lanes, cross-lane waits via
  `CudaConcurrentLanes.Edge` events, library GEMMs chained for their shared workspace), not after the whole previous barrier batch; the barrier
  batches stay for Vulkan / Metal and the issue order. A batch-cost model (Σ of each batch's slowest launch, per-launch times from back-to-back
  repeats) showed the greedy filling within ~0.2-2 % of the best batch schedule; the joins themselves cost 3-5 % on YOLO heads.
  `SHARPLIGHT_CUDA_GRAPH_EDGES=0` = barrier batches. Placement still moves the critical path through write-after-read edges: under edges the rules differ by up to 4.6 % per model (Faster R-CNN
  §271's rule -4.6 %, resnet101-duc +1.8 %) with no winner across the survey (#605 §279: geomean -0.3 / -0.4 %). So CUDA measures (#608, §281):
  `LoweringOptions.PlacementAlternatives` lowers a segment again under each other `ArenaPlacementRule` whose probe (`ActivationAllocator.Probes`)
  chose another place, `PlacementAlternatives.Map` keeps those differing only in arena offsets (rebound to the first lowering's buffers,
  `KernelProgram.PlacementAlternatives`), and `CudaSegment`'s `PlacementTrial` runs them in turn as graphs and keeps the fastest (≥ 0.5 % better
  than §272's rule, only for recordings whose graph has replayed; geomean -1.1 %, Faster R-CNN -5.7 %). A static duration estimate (bytes / FLOPs) mispicked Faster R-CNN (NMS durations), so
  don't replace the measurement with one without a better estimate. `SHARPLIGHT_ARENA_ALTERNATIVES=0` off, `SHARPLIGHT_ARENA_RULE=levels|direct`.
  Launch batches (#476, §253, `GraphLowerer.LaunchBatch.cs`): the generated one-thread-per-element kernels (`EmitGen`, `EmitElementwiseKernel`)
  of one dependency level (≤ 2^20 threads each) run as one launch, held back until the level ends or a launch touching their memory is
  emitted (`Emit` flushes on overlap), pointers shared per buffer + element offset. A new generated kernel stays batchable only if its body
  indexes its pointers as `p.inN[...]` / `p.outN[...]` and does not use `dtid` / barriers / subgroup ops; `SHARPLIGHT_NO_LAUNCH_BATCH=1` off.
  MultiHeadAttention's rotary key is now computed in its present-key slice (`TryPlanPermutedSlice`, #437's patch), so a decode step's rotary q /
  k and present K / V copies are one launch (phi-3.5 q4f16 GPU time -1.9 % CUDA, -1.2 % NVIDIA Vulkan (§253.4), bit-identical).
- GPU concatenation slices (#424, benchmarks §226): 2-D conv outputs may be batch-strided slices of a channel concatenation, so every
  conv store kernel adds `n * Y_GAP` (conv_epilogue.slang) to its y index while residual / split-K workspace indices stay dense; a new
  conv kernel or path in `LowerConv2d` must do the same (`ConvOutputGap(y)`). Conv epilogues also read up to two scalar / per-channel operands (#467, §248: params `e0` / `e1`
  after `res`): a new conv store must apply them through `CONV_EPI_AT(v, r, o)` / `CONV_EPI(v, idx, o)` with its output channel o. Such slices may also be read by the ops in
  `s_stridedReaders` (Conv / Pool / Resize, input 0 through all four strides): adding an op there requires it to honour x's strides.
  Channel concatenations of two parts read only by convs on conv_cm get no launch and no memory (#465, §247,
  `GraphLowerer.ConvConcatInputs.cs`): conv_cm reads channels from `X2_C0` on from `p.x2`. `ConvMatrixReadsParts` must mirror the
  path choice of `LowerConv2d` / `TryLowerConvMatrix` (a conv that leaves conv_cm anyway copies the concatenation into its own scratch
  tensor); `SHARPLIGHT_NO_CONV_CONCAT_INPUTS=1` off. Readers on conv_cl (fast precision's scaled form, reduced precision; #537, §258) stage
  each part into its channel range (`C_OFF`, scaled exponent planes by `CT`), once per concatenation (`_convConcatStaged`, kept until its last reader).
  Contiguous slices also take a Reshape view's source (computed densely in the slice, `_denseConcatSlices`) and a single-reader inner
  Concat (`IsNestableConcat`: its own slices then lie in the outer output; `RootOf` follows the chain), #527 §257: a bidirectional
  ONNX RNN's `Y` (per-step direction concats of reshaped states, `ConcatMany`'s 64-input chunks) needs no copy.
  Strided slices take a Reshape view's source when its producer stores through all output strides (plain elementwise, or
  `s_stridedOutputWriters`: GridSample's `YS_*`; #538 §259, RAFT's lookups); a new op there must honour y's strides. Plain elementwise slices
  need only 16-byte alignment (others 256).
  Concatenations that repeat another one's in-place input at the same slice reuse its buffer when their live ranges follow each other
  (`PlanSharedConcatBuffers`, #565 §262: RAFT's 12 update-block concats write `inp` once). Members stay roots of their own (root-keyed
  caches must not cross them); only the first allocates; `SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS=1` off.
  GEMM-fed concatenation slices (row stride / batch gap in the GEMM stores) were judged not worth building (#462, §244: no surveyed model
  has one that a strided store would fill); `bench/results/s462/matmul_concats.py <model.onnx>...` lists MatMul-fed concats of new models.
- Softmax-weighted sums (#425, benchmarks §228): `FoldSoftmaxWeightedSums` turns Softmax → Mul → Reduce sum over the softmax axis
  (each value read only by the next node; a non-last axis through the translator's Permute pair) into one `softmax_wsum` launch that
  reads the logits through the softmax input's view (`SHARPLIGHT_NO_SOFTMAX_WSUM=1` off); RAFT's mask upsampling 6.4 → 0.24 ms per pass.
  Large bmm grids (≥ 2 x `TargetWorkgroups` 128 x 128 tiles) take 8 x 8 outputs per thread (`SHARPLIGHT_NO_BMM_LARGE_TILES=1` off).
  Single-batch bmms of fixed shape with M·N·K ≥ 2^27 (K % 32 == 0, K ≥ 64; #464, §246) run on the split-f16 GEMM instead: `split_strided`
  (data.slang) splits both operands per call into split_rows' / the host split's row layouts (alpha folded into a's row scales), then
  gemm_cm2 with GEMM_SPLIT (fast precision: SPLIT_PARTS 1). `GraphLowerer.SplitBmm.cs`; `SHARPLIGHT_BMM_SPLIT_F16=0` = the SIMT bmm;
  `BenchTests.Bmm` times both per shape (compare "whole run": the profile serializes the split passes). Above 128 compute units strict
  products with K ≥ 512 over fewer than 240 64x64 tiles stay SIMT (#531, §246.5; `SplitHalfBmmGateTests`), up to 128 units
  those with N ≤ 64, M ≥ 8192 and K ≥ 512 (#637, §246.6: square few-tile ones gain on 82 SMs). Batched (per-head) bmms stay SIMT.
  `ONNXBENCH_PROFILE_TOP=n` makes `OnnxBench --profile` print n kernel rows (default 40).
- GPU TopK (#435, benchmarks §232): k > 16 on a subgroup device with k ≤ 1024 runs `topk_rows_sg` (one 11-bit radix pass; the k-th key's
  bin and those above it, when they fit one item per thread, ranked by (key desc, index asc) through subgroup-sorted lists; else the
  low radix passes and topk_rows' index-ordered collection). Rows are read strided (coalesced): contiguous per-thread chunks thrashed
  L1 once shared memory grew. `SHARPLIGHT_NO_TOPK_SG_ROWS=1` = portable `topk_rows`, `SHARPLIGHT_TOPK_SG_WG` = workgroup A/B; on Metal at most 256 threads (#569: a pipeline's thread limit falls with its registers, 448-576 on the M1),
  on Vulkan at most `LoweringOptions.MaxWorkgroupThreads` (maxComputeWorkGroupInvocations; only 256 is guaranteed, #475): bound any workgroup above 256 by it;
  `bench/results/s232/ptx_bench.cpp` times a dumped kernel's PTX alone. TopK profile rows show `[k of len]`.
- Fast-precision convs on CUDA (#434, benchmarks §227): `MatrixPrecision.Fast` convs with f32 constant weights and CG % 8 == 0 run conv_cl's
  `SCALED` form (channels-last f16 items scaled per item by a power of two, exponent bytes in item planes [N][C/8][H][W], per-block rescale
  in the kernel; block within one subgroup by the B item mapping, so tiles need FragN / WarpsM in 1-4). Default on CUDA only
  (`SHARPLIGHT_CONV_CL_SCALED=1` on Vulkan too, e.g. for `ConvChannelsLastScaledTests`' launch checks; up to 37 % slower there at b1, #468 §265; `=0` = conv_cm's scaled form). A scaled conv's input is written once per value
  (#542, §260): a conv_cl producer's store / split-K reduce writes it too (`YS`; `YS_ONLY` skips the f32 output when only scaled convs
  read it), else the first scaled reader stages it for all (`_scaledStaged`); `SHARPLIGHT_CONV_CL_SCALED_SHARED=0|stage|both`. `conv_dw`, `pool`
  and `resize` write it too (#566, §263; #573, §267) in `conv_ys.slang`'s tiles (shared with `conv_splitk_reduce`; a new one-output-per-thread producer can reuse `ys_tile` / `ys_pack`). conv_cm's store writes it
  through its subgroup's `sC` slice (RGB stems, #587, §269; SPLITK > 1: the reduce). The items must stay bit-identical to `conv_cl_stage` (`conv_scaled_item`). Concatenations read only by scaled convs (#567, §264; any part count when at
  most one part's producer cannot write) get one scaled form whose channel ranges the parts' producers write (`_scaledConcatTargets`,
  `ScaledConcatOutputFor`: `YS_PS` / `YS_EN` give the range's layout; a C2f Split's source conv covers its slice parts), other parts are staged
  into it, and a part's own scaled readers read its range (`XE_N`); `SHARPLIGHT_CONV_CL_SCALED_CONCAT=0` off. A new `YS` producer must take
  `ScaledOutputLayout` macros. Consecutive slices from channel 0 that cover only part of their source (PSA / C2PSA's Split, #574, §268) make the
  source write all its channels there, over the following parts' ranges, when `OverlapSlices` finds every scaled read of those channels
  before the overwriting parts (ancestors); its other slices' scaled readers read views (`ScaledConcatTarget.Overlap`). `PlanChannelsLastConcats` still skips scaled readers. A residual Add of two conv outputs becomes the
  store epilogue of the conv only the Add reads (`FoldConvEpilogues`, #573: mobilenetv2's Add(shortcut conv, project conv)), so its output writes `YS` too. The scaled form steps 64 K (`CL_SINGLE`) from 64-value reductions and splits K down to
  128 per part only for outputs of ≤ 3 · 2^16 values (#469, §249; `SHARPLIGHT_CONV_CL_SCALED_TBK=32|64` forces the step). `SHARPLIGHT_CONV_CL_MACROS` passes experiment macros to conv_cl.
- Sizing from a file's start (#641): `GgufImporter.OpenHeader` (truncated file or bytes) / `LlmModel.LoadHeader` / `IModelHostManager.PlanFit(HostedModelOptions)`
  build the graphs without tensor data; a GGUF mapping or adapter that reads tensor data while importing / building (not lazily) breaks it
  (`GgufHeaderOnlyDataException`). The footprint must equal the complete file's (`HeaderPlanFitTests`).
- Step shape buckets (#651): `MultiSequenceDecoder` pads prompt-bearing steps to 64-row buckets only where the compiled model records step
  shapes (`ICompiledSegment.RecordsShapes`, CUDA / Vulkan / Metal; a new recording provider must report `SegmentRunTimings.Recorded` / `RecordMs`)
  and, with `EngineOptions.PricedStepShapes`, where `StepShapePrice` (row price fitted over the rows a step ran, pad rows included, against the
  reported recording time) says the pad rows cost less; nothing pads until both are measured. Step profiles have a `pad_rows` column and the price after each step
  (`shape_row_ms`, `shape_record_ms`, #671). CUDA serving A/B in benchmarks.md §289 (`bench/results/s289/ab.sh`, `rounds.py`).
  The priced chunk rule (`TileStepCost`, #674, §290) prices steps without their recording where shapes repeat
  (`MultiSequenceDecoder.BucketsStepShapes`), counts pad rows as prompt rows, caps host stalls at 1.25x a tile count's price, measures the
  small chunks on their own tile count (a few probe steps) before refusing them and has hysteresis; judge it per round with
  `bench/results/s290/regimes.py` (chunk regime and host stalls from step profiles), not by one server's ITL.
- Package rebuilds (#654, docs/model-format.md "Rebuilding packages" and "Compatibility promise"): `ArchitectureCatalog.Build` records a
  `ModelBuildRecord` on every adapter-built definition (sources' metadata, weight names by `WeightInfo` identity, adapter options, builder
  revision; BILD section), and rebuilds a package from its stored weights per `AdapterOptions.PackageGraphs` (`Auto`: on an explicit non-f16
  KV cache type, a context across `graph.context_threshold`, or an older builder revision; `sharplight-convert rebuild`). Raise
  `ModelBuildRecord.CurrentBuilderRevision` when a graph correction must reach existing packages (a rebuild costs 0.05-0.2 s, benchmarks §291).
  Definitions built outside the catalog or copied with `new ModelDefinition { ... }` must carry `BuildRecord` along (GraphOptimizer, quantizer do).
- Token ids (#611): the embedding `Gather` kernels read their table unchecked on every provider, so ids are validated once per call at the
  boundaries instead (`TokenEmbeddingRows.Of(graph)`: the smallest weight table the token input gathers directly or through reshapes;
  `InferenceSession` / `MultiSequenceDecoder` / `PackedBatchRunner` check, the engine rejects prompts against `IBatchDecoder.EmbeddingRows`).
  A new entry point that feeds caller ids to a graph must check them too.
  Per-layer tables with fewer rows than the vocabulary (HF Gemma 3n) are gathered with ids mapped to row 0 past them (#614, `PerLayerTokens`),
  so they do not lower the bound.
- Output buffers come from a reused arena: a GPU kernel that leaves part of its output unwritten gives a right first run and drifting later
  runs (#111, rank-3 `Gather` tables; now gathered as `[V, prod(rest)]` rows). Tests for such ops should run two steps with different inputs.
- Slang is called through `SlangKernelSession` (raw COM vtables; releases on the worker that owns the global session), not SlangShaderSharp's
  wrappers: those release native objects only in finalizers, and its span `CreateCompositeComponentType` never releases its components'
  references, so each compiled kernel leaked its session (4.2 MB+; #432). `SlangCompilerMemoryTests` checks it. The global sessions (~190 MB each, one per
  compile worker, up to 8) are raw pointers too (`SlangGlobalSession`, created on a job's first `SlangWorkerPool.Session`): a worker idle for
  `SHARPLIGHT_COMPILE_IDLE_MS` (5000; negative = never) releases its session, returns the freed heap to the OS (`NativeHeap.Trim`: glibc `malloc_trim`,
  macOS `malloc_zone_pressure_relief`, Windows `_heapmin`; on Linux without it ~1.1 of 1.5 GB stay resident) and ends (#640: 1.5 GB -> 43 MB
  anonymous on Linux after a load's compiles; macOS, #672, docs/c-api.md "Compile sessions on macOS": a cold Gemma 4 12B Metal load's malloc in use
  1090 -> 20 MiB, footprint 1.96 -> 1.34 GB, 0.83 GB with `MallocSpaceEfficient=1`; a prepare releases them on return, `TrimCompilers`).
  `SlangCompilerMemoryTests` read malloc's live bytes on macOS (`malloc_zone_statistics`), the footprint is only printed there.
  `malloc_trim` does not shrink glibc's per-thread arena tops, which stay resident below the dynamic trim threshold (up to 64 MiB): on NVIDIA Vulkan
  ~450 MiB "free" stayed in 83 arenas after a C API prepare + unload. The C API engine fixes the threshold at 128 KiB (`NativeHeapPolicy`, #681,
  docs/c-api.md "Native heap"; `SHARPLIGHT_MALLOC_TRIM_THRESHOLD`); Studio / the server don't. `mallinfo2` / `malloc_info` tell free from live.
  Compile workers are background threads: a Slang compile still running when the native library's static destructors run at exit
  segfaults (exit 139 after every test passed, #853). `SlangWorkerPool.Shutdown` (ProcessExit hook of `Shared`; Vulkan tests' `DeviceTeardown`
  calls it first) fails queued / later jobs with `OperationCanceledException`, releases no more sessions and waits (30 s) for running ones.
- Sharplight.Vulkan.Tests also runs on the CUDA provider with `SHARPLIGHT_TEST_PROVIDER=cuda` (same lowering, NVRTC).
  Speculative (MTP) output equals plain decoding only while row-invariant compiles reproduce the plain single-row
  arithmetic bit for bit. Driver contraction differs per kernel variant and per compiler (NVIDIA Vulkan, RADV and NVRTC
  each differ; #10, benchmarks §123), so after touching matvec / int-dot sums run `*RowInvarianceTests*` on both providers
  and `VerificationRowInvarianceTests` (Families). Row-invariant sums must not imitate what one driver makes of the plain
  expression: give plain and row-invariant SPIR-V compiles the same explicit `fma` / `precise` form (mmvq.slang
  `MQ_FMA_CHAIN`, #102). The Families test needs `~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-{Q8_0,Q4_K_M}.gguf` (unsloth/Qwen3-0.6B-GGUF).
  Verification speed: Q8_0 / FP8 verification rows run the f32 split-K matvec at 2-8 columns; on NVIDIA Vulkan that is slow
  unless a workgroup computes several output rows (`InvariantSplitKMatvecRows`, #153, benchmarks §131; check SpecBench k = 1 / 3
  after touching matvec lowering or after driver updates: a slowdown there once went unnoticed for two weeks).
  Projections sharing x (q / k / v) run one `matvec_sk_multi` launch at one row and in the row-invariant 2-row bucket (#156, benchmarks
  §216; `SHARPLIGHT_MULTI_MATVEC_MAX_ROWS`, run `SharedInputMatMul` with it at 8 too); each member keeps its own launch's K split, rows per
  workgroup and fma chain (`MultiMatvecVariant`), which keeps it bit-identical. Judge launch merging by unprofiled steps: timestamps keep
  separate launches from overlapping, so `--profile` sums overstate the gain. `bench/*` projects are not in Sharplight.slnx: build them
  explicitly before an A/B, or it measures stale binaries. The Vulkan index of fedora-blackwell's NVIDIA GPU moves (1 as of #404, 0 on 2026-12-01): read it from `vulkaninfo --summary`, and check the device in each result line.
  q / k / v with a bias row (Qwen2.5, gpt-oss-20b): their single rows' fused-bias launches (`LowerMatMulBias`) are recorded in
  `MultiGemmGroup.BiasMatvecParts` and replaced by the MULTI_BIAS form (`EmitBiasMultiMatvec`, #60, benchmarks §215); under
  `RowInvariantRows` that fused-bias launch uses `MV_FMA_CHAIN` like the buckets (`RowInvarianceTests.SharedInputBiasMatMul`).
  CUDA C++ split-K matvecs (`matvec_sk`, `matvec_sk_multi` members) sum all of a thread's accumulators in one transposed xor butterfly
  (`mv_wave_sums`, `MV_XSUM`, #77, benchmarks §238): bit-identical to Slang's CUDA `WaveActiveSum` per value, 4-row verification steps
  9-12 % faster on Qwen3-8B (27B on the RTX PRO 6000: 6-8 %, #508 §277); `SHARPLIGHT_MV_XSUM=0` off. Their 2-8-row buckets then take 4 output rows per workgroup (dual pairs 2; `InvariantSplitKMatvecRows`, #604 §321): x is re-read per workgroup and no longer fits in L1 at K = 17408 (27B FP8 4-row step -12 %, level with the skinny GEMM; `SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0` off). What is left of the gap is launch overlap: the plain compile gains 1.25 ms from concurrent launches, the buckets 0.5. A new reduction there must keep each value's pairwise tree (offsets 16 .. 1).
  Vulkan on NVIDIA Blackwell does the same (feature `subgroup_sum_tree`, #510, benchmarks §283: MTP k = 3 on the 27B +9-10 %) with offsets 1 .. 16, the tree
  NVIDIA and RADV give `WaveActiveSum`, and the explicit `dot8_dual` sum for gate / up pairs (code next to the butterfly changes how the compiler contracts
  the plain one). Byte-identical to `SHARPLIGHT_MV_XSUM=0`; `RowInvarianceTests` checks it per case. Ada / RADV stay off (unchecked).
  Plain CUDA compiles use those buckets for block-scaled FP8 too (`PlainMatvecRows`, #509 §280: 2 rows on Blackwell, up to 4 on ≤ 128 SMs, bounded by K; Qwen3-8B-FP8 2 rows -7 %),
  and on Blackwell with ≤ 128 SMs for f16 / bf16 too (#609 §280.4: 82 SMs, bf16 2-4 rows -2 to -4.5 %, pairs to K = 5120);
  `SHARPLIGHT_FP8_MATVEC_ROWS=0` / `SHARPLIGHT_HALF_MATVEC_ROWS=0` = the skinny GEMM from 2 rows. A rule there must depend on K only, or matmuls sharing x stop sharing its f16 copy.
  Single-row f32 matvecs of a single matrix (`matvec`, `matvec_sk`, `matvec_sk_multi` members) take the chain on every target, in plain compiles
  too (#443, #284): Blackwell's Vulkan compiler contracts the plain sum differently in `matvec_sk` and `matvec_sk_multi`, and the RTX 4090's Vulkan
  compiler (K < 1024) and NVRTC (also one output row per workgroup) contract it into another sum than the chain of row-invariant compiles.
  `RowInvarianceTests` therefore compares every case with a plain compile (`againstPlain`); keep K < 512 shapes in its cases. Blackwell: §252 (RADV and Vulkan decode: §252.1).
  Q8_0 single rows (#157, benchmarks §158): `CompileOptions` / `TaskLoadOptions.ExactSingleRowActivations` (`bool?`, no env var) — null =
  int-dot matvec on SPIR-V (Vulkan verification rows then run at int-dot speed; RTX PRO 6000, 27B: k = 0 +4 to 7 %, k = 3 +31 to 36 %, §158.6; RTX 4090: one row 2.5 % slower, 4 rows 12-13 % faster, §158.7), f32 matvec on CUDA / Metal (faster there); true / false
  force it (CLI `--exact-q8`, BatchBench / SpecBench `--exact-q8 1|0`). Greedy output of Q8_0 models differs between the two forms.
  Every int-dot format whose single rows run `mmvq` needs its `add_chunk_fma` (explicit chunk sum, accumulation included) in mmvq.slang, and
  its row-invariant rows must stay within `IntDotMaxRows` (#440: Q4_0 / Q5_0 / zero-point formats lacked the former, Q8_0 at 5-8 rows on Vulkan
  the latter); add a new format to `RowInvarianceTests.IntDotCases`. Causal attention keeps up to `InvariantRows`
  rows on the single-row kernel (`SplitRows` / `FlashWhen`, #450, benchmarks §251); flash attention rounds differently.
  Plain causal steps (all runs together) below `FlashRowsFor`'s rows stay on split-K decoding too (#546, §292: 16 x compute units / (3 (2 HKV + HQ)),
  above 8 only; on CUDA only where the hand-written decode kernel runs — since #679 (§294) it also takes the narrow groups the fused-combine `decode` had, `SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1` restores that); `SHARPLIGHT_ATTN_FLASH_ROWS=n` (0 = 8 rows per run, as before)
  for A/Bs; `bench/VerifyStep ... plain <runs>` + `bench/results/s546/run.sh` time such steps.
  The same holds between a kernel's single-sequence, multi-sequence and rollback compiles: NVRTC contracted `conv1d_tokens`' plain tap sum
  differently in each (#438: session vs decoder prompt logits of the 27B), so recurrent kernels' sums of products need explicit `fma`;
  `RecurrentFormInvarianceTests` compares the forms bit for bit (add new recurrent ops to it). A program compiled with `RowInvariantRows`
  holds two lowerings of each GPU segment (#794, `RowInvariantSteps.Merge`, `KernelProgram.PlainStepLaunches`): the row-invariant one for steps
  binding `WellKnown.RowInvariantStepSymbol` 1 or not at all, the plain one (`GraphLowerer` with `plainRows`) over the same buffers for steps binding 0;
  `MultiSequenceDecoder.Step` binds 1 only when an input is `Speculative`, so its 2-8 row prompt chunks equal a session's (#536 was that limit;
  `SHARPLIGHT_ROW_INVARIANT_STEPS=0` restores it; `VerificationRowInvarianceTests` 516 / 520 / 3 / 6-token cases, `RowInvarianceTests.Check` binds 0 against a plain compile).
  A new lowering that holds launch state across segments' buffers must keep `Merge`'s mapping (weights / constants / states by identity, inputs / outputs / scratch by name). Choices a multi-sequence or row-invariant compile makes for larger steps must
  match the session's (#485): `fa_mqa` splits keys up to `DecodeMaxSequenceRows` rows in single- and multi-sequence compiles alike, and shared f16 activation copies are keyed by the plain compile's first row too (`QuantizedActivations(plainMinRows)`, `Plain(...)`),
  since a shared copy forms multi-output GEMMs, which round differently from separate launches.

## Style and layout

- docs/code-style.md is binding: one type per file, braces always, no single-line scopes, C# 14 extension blocks,
  file-scoped namespaces, XML docs on public members. The mechanical rules are build errors; before committing run
  `python3 tools/check-one-type-per-file.py && python3 tools/check-single-line-scopes.py` (CI runs them too).
- NativeAOT (#628, docs/native-aot.md): every `src/` library is `IsAotCompatible`; IL2xxx / IL3xxx are build errors there (#657,
  `trimming.globalconfig` via Directory.Build.props) (source-generated JSON contexts, `(JsonNode)` casts in `JsonArray.Add`, no anonymous
  types in JSON). `tools/aot-check/run.sh [model [device...]]` publishes an AOT executable rooting all of them (CI step "NativeAOT check",
  with SmolLM2-135M-Instruct Q8_0 on the CPU: chat, stream, json_schema, health, metrics; macos.yml job `aot` on Metal + CPU, hardened
  runtime without allow-jit; each step an `aot-step <name>` annotation via `tools/aot-check/ci-step.sh`, read with
  `bench/arm64/read_ci_results.py --aot`, #685); without clang use `CPP_LINKER=gcc` (68a2a82ba96a).
  C API (#649, docs/c-api.md): `src/Sharplight.Native` (NativeAOT shared library, the composition root of its providers; `include/sharplight.h`),
  checked by `tools/c-api-check/run.sh`; exports go through `Exports.Guard`, structs grow at the end only, `AppContext.BaseDirectory` is the
  host's folder there. Storage is explicit: `DeviceOptions.Storage` (from `AddSharplightStorage(layout)` through `DeviceInventory`,
  `PrecompileOptions.Storage`, Studio's `EngineServices.Storage`; #644, docs/storage.md "Embedding the engine"), no new
  `StorageLayout.Resolve(StorageEnvironment.Process)` in device code; code that opens devices must set it.
  Model lifecycle (#663): handles in `NativeHandles` (`HandleTable`, never reused); plan-fit / load / unload go through
  `IModelHostManager` (models registered pinned under unique names only while loaded), prepare through `IModelHostManager.PrecompileAsync`
  (`ModelPrecompilation`: portable stage on a profile device, device stage via `IExecutionProvider.StoreDeviceCodeAsync`, then
  `TrimCompilers`); `DeviceUse` closes the devices (`DeviceInventory.CloseDevices`) when no model is loaded. Callbacks run inside
  `NativeCallbacks.Enter/Exit`. Chat requests (#664): `NativeEngine.OnChat` leases a loaded model (no lazy load) and runs
  `ModelService.StartChat` / `WarmUpAsync` (prefix-only prefill, Core) on the calling thread (`NativeChat`; text callbacks come there).
  `SHARPLIGHT_SMOKE_MODEL=<gguf> [SHARPLIGHT_SMOKE_DEVICES="cpu vulkan"] tools/c-api-check/run.sh` also loads a model (`RID=osx-arm64|win-x64`
  on those OSes, `C_API_LIB=<package>/lib` tests a package instead of publishing; `SHARPLIGHT_SMOKE_CONTEXT` / `_KV_TOKENS` / `_NO_PREPARE=1`
  for a customer's options and a cold load, #684; publish once and pass `C_API_LIB` + `C_API_INCLUDE=<lib>/include` to rerun). Distribution (#665, c-api.md "Distribution"): `c-api.yml`
  builds each RID on its runner, `packaging/c-api/package.sh` lays out `sharplight-c-<version>-<rid>` and refuses unlisted publish files (add a
  new native dependency there), `packaging/c-api/Sharplight.Native.Package.csproj` packs the NuGet `Sharplight.Native` (not in the solution);
  RIDs linux-x64 / linux-arm64 / osx-arm64 / win-x64 / win-arm64. Linux links against .NET's glibc 2.27 sysroot (#697): `AOT_SYSROOT=$(python3 -I
  tools/aot-check/sysroot.py <rid> <dir>)` for `publish.sh` (needs clang + lld; no Docker, fetches only the image's sysroot layer), package.sh's
  `GLIBC_MAX` is 2.34 (Slang's floor; without the sysroot ubuntu-24.04 needs 2.38 for `fmod` / `fmodf`, #696). First run (#706): both Linux packages `GLIBC_2.34`; the `floor` job runs the linux-x64 package's smoke test in `almalinux:9` / `ubuntu:22.04` containers; the ubuntu-24.04-arm image needs `libvulkan1` installed for lavapipe. First CI run (#696): Windows'
  import library comes from `bin/.../native/` via the csproj's `PublishImportLibrary`, Slang's `libslang-glslang.dylib` is a Mach-O bundle;
  passing package steps put their report into the `aot-step` notice;
  samples in `samples/c-api` (C, Rust without crates); live transcription (#959, c-api.md "Live transcription"): `sharplight_model_options.task`
  = "speech-recognition" registers a `ModelKind.Task` model, `NativeEngine.StartLive` leases it and `NativeLiveTranscription` feeds pushes
  through an unbounded `Channel<AudioBuffer>` into `TranscribeLiveAsync` on a task of its own (callbacks there; one per model via
  `NativeModel.Live`; `Release` drains then aborts it). Check with `SHARPLIGHT_SMOKE_SPEECH_MODEL=~/models/speech-gguf/canary-180m-flash-Q8_0.gguf
  SHARPLIGHT_SMOKE_SPEECH_WAV=~/models/audio/jfk.wav [SHARPLIGHT_SMOKE_SPEECH_DEVICE=cpu SHARPLIGHT_SMOKE_SPEECH_PACE=1] tools/c-api-check/run.sh`;
  on fedora-blackwell set `VK_DRIVER_FILES=.../lvp_icd.x86_64.json` unless the session has the GPU (Vulkan sees it regardless of CUDA's mask).
  No ICU (#646, docs/native-aot.md "Globalization (ICU)"): `string.Normalize` is a silent no-op under `InvariantGlobalization`; normalize
  model input with `Sharplight.Text.UnicodeNormalizer` (UAX #15, Unicode 15.1 tables from `tools/unicode/gen-normalization-data.py`) and
  use ordinal / invariant string APIs. CI step "Tokenizers without ICU" reruns the tokenizer tests with `DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1`.
  `tools/aot-check/cli.sh [model]` does the same for the `sharplight` CLI (#631; CI step "NativeAOT CLI"; its AVX-512 companion lines
  are `aot-step cli` annotations of ci.yml and, on win-x64, c-api.yml: `read_ci_results.py --workflow ci.yml --aot`, #750). ci.yml
  main pushes don't cancel the running run (only PRs do): with cancelling, no main run completed for hours (#750). An AOT build only uses
  CPU kernels within `IlcInstructionSet` (`src/Sharplight.Cpu/buildTransitive/Sharplight.Cpu.targets` sets x86-64-v3 for every consumer;
  ILC's default makes CPU prefill 5x slower). ILC never checks AVX-512 at run time unless it is in the baseline (x86-64-v4) (#633).
  Arm64 needs no setting (#707): at ILC's default `Dp` / `Rdm` are run-time checks (optimistic sets) with the `sdot` code compiled, `Sve` is
  compiled out; check what ILC made of an `IsSupported` with `<IlcArg Include="--codegenopt:JitDisasm=Name" />` (+ `JitStdOutFile`), which works for
  cross targets without a linker (docs/native-aot.md "CPU instruction set").
- Layering: the core stays format-agnostic (format names only in `Sharplight.Import.*`); importers and
  architecture/graph generation stay outside `Sharplight.Core`; every model kind is storable in `.slm`
  (docs/model-format.md); task clients follow the one DI pattern (`services.AddSharplight()`, `Add<Client>`).
- `Sharplight.Core` folders (#504): task-specific code is in `Tasks/<Area>` (Audio, ImageGeneration, Llm, Speech, ThreeD, TimeSeries,
  VideoEnhancement, VideoGeneration, Vision; a new task area goes there too); the root holds only shared parts (Graph, Runtime, Models,
  Tokenizers, Imaging, Video, ...). Namespaces are public API and have no `Tasks` segment (`Tasks/Llm` is `Sharplight.Llm`).

## Rules

- Feature toggles (#491): read every `SHARPLIGHT_*` switch through `FeatureToggles.Read(name)` (`Sharplight.Runtime`), never
  `Environment.GetEnvironmentVariable` — that makes it settable from `DeviceOptions` / `TaskLoadOptions` / `ModelHostingOptions.FeatureToggles`
  (CI: `tools/check-feature-toggles.py`; its allow-list is for paths, credentials and endpoints only). Document a new switch on its project's
  `DiagnosticSwitches`. A choice callers should make per model (not an A/B or diagnostic knob) belongs on the options object as a typed
  property, with the toggle at most as a measurement override. Promoted so far (#493, list in docs/api-overview.md "Feature toggles"):
  `DeviceOptions.Threads`, `TaskLoadOptions.MatrixPrecision` / `ExpertReadDepth` / `ExpertPredictionLayers` / `ReservePerSegment` /
  `SegmentTiming` (resolved by `CompileMatrixPrecision()` / `PlacementReservePerSegment()`; `ExpertStore.ReadDepth` / `PredictionLayers`,
  `ExpertPrediction.LayersFor(store)`). A new `CompileOptions` property must also be copied where `MultiSequenceDecoder.Create` rebuilds
  the options and, if remote segments need it, in `CompileOptionsCodec`.
  Exposed where loads are configured (#497): hosting JSON `matrixPrecision` / `expertReadDepth` / `expertPredictionLayers` (defaults and
  per model) and host `cpuThreads`, CLI `--matrix-precision` / `--expert-read-depth` / `--expert-predict` / `--threads` / `--segment-timing`
  (`RuntimeOptionSet`), Studio's load panel and *Settings > Engine > CPU threads*; a new typed load option belongs in all three.
  `AdapterOptions.PackageGraphs` too (#688): hosting `packageGraphs`, CLI `--package-graphs` / serve key `package-graphs`, Studio
  *Package graphs* (`.slm` only).
  A/B runs: `--toggle NAME=VALUE` (CLI and every bench tool, `bench/Shared/BenchToggles.cs`).
  Coordinators send their toggles to segment workers (#494); list a switch that describes one machine (paths, devices, limits) in `FeatureTogglesCodec`.

- This repository is mirrored PUBLICLY to github.com/infernitytech/sharplight — no secrets, tokens, personal data or
  internal hostnames in commits.
- The enterprise server lives in the private sibling repository `sharplight-server` (same workspace); it consumes the
  engine as NuGet packages and can build against this checkout with `-p:SharplightSource=local`. Keep engine API
  changes and their server callers in the same issue.
- Control tokens in generated text (#677, docs/api-overview.md "Control tokens in the text"): serving and the MEAI chat clients hide them
  (`SkipSpecialTokens`, default true) except those the chat template writes, the parser's markers and stop-string tokens (`SpecialTokenSets`,
  `ModelService.ChatProtocolTokens`). A new output marker the parser must see has to be in the template or in `ModelService.ProtocolTokens`.
- Public API breaks (#658, docs/releasing.md "API compatibility"): `dotnet pack` compares every package with the last nuget.org version
  (`api/ApiCompat.props`) and fails on an unlisted break, including renamed parameters and added parameters with defaults (binary
  breaks). For an intended break run `tools/api-compat/suppress.sh` (rewrites `api/suppressions/*.xml`) and add old → new to the newest
  section of docs/migration.md (`tools/api-compat/check.py` must pass); changed defaults / behavior go there by hand. Prefer a new overload
  or a default interface member over a break.
- Failures of a generation must surface as errors (#660): providers throw `DeviceExecutionException` / `DeviceLostException` for failed work, samplers throw
  `InvalidLogitsException` for rows without a finite value (device sampling returns token -1), `InferenceEngine.FailAll` drops idle contexts and published
  KV blocks. Inject them in tests with `FakeBatchDecoder.Fault` / `Corrupt` / `ResetFault` (`FailedGenerationTests`).
  Device losses (#668, `DeviceLostTests`): build `DeviceLostException` with the opened `IComputeDevice` (`DevicePool.Retire` matches that instance, so a late
  report never retires a reopened device); Vulkan device calls go through `VulkanDevice.CheckDevice`, CUDA failures through `CudaApi.Check` / `CudaApi.Failure`
  (sticky codes → loss), Metal command buffers through `MetalPendingWork.Failure`. After a loss the engine fails everything and serves nothing; `ModelHost`
  unloads and reloads (not adopted models).
