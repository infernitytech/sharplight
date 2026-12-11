# Speech and audio models

Agent notes moved from CLAUDE.md (#1065). Speech recognition (Whisper, Canary, GigaAM, frame recognizers, live transcription), TTS (Pocket TTS, Qwen3-TTS, Kyutai), speech-to-speech (Moshi), spoken chat answers, audio models beyond speech. Coverage: docs/model-support.md sections 12, 13, 16, 40, 45.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Audio buffers (#1513, docs/api/buffers/speech-audio.md): engine audio is a pooled `AudioBuffer` owner. In engine code rent results from
  `_model.BufferPool` (`AudioBuffer.RentSamples` / `CopyOf`), give each streamed piece its own buffer (never reuse it after yielding),
  `using` the results of `ConvertTo` / `ToMono` / `Resample` (always a new object; a non-owning view when nothing changed) once nothing reads
  them, and never dispose an `AudioBuffer` a caller passed in (recordings, voice references, live chunks). Live transcription pieces travel as
  `PooledBuffer<float>` (`LiveTranscription.Read` / `ReceiveAsync`, appended as spans).
- Request languages (#1462): every `ISpeechRecognizer` resolves `SpeechRecognitionOptions.Language` at its entry points with
  `SpeechLanguages.ResolveFor` (BCP-47 / names → the model's own code via `TryMatch`; models with `CanDetectLanguage` false and several
  `SupportedLanguages` throw without one — `SpeechKeys.DefaultLanguage` now only marks "cannot detect" and is never prompted silently). A new
  recognizer implements `SupportedLanguages` / `CanDetectLanguage` and calls `ResolveFor`; encoder language prompts go through `SpeechLanguagePrompt`.
- Spoken-language identification (#2872, `ISpokenLanguageIdentifier`, `Tasks/Speech/SpokenLanguage*`, `EcapaLanguageIdentifierAdapter`): the model is
  `~/models/audio-models/lang-id-voxlingua107-ecapa` (the four files of `speechbrain/lang-id-voxlingua107-ecapa`; artifact
  `models/lang-id-voxlingua107-ecapa.tar.gz`), the reference `refs/voxlingua107_reference.json` from `tools/audio-reference/reference_voxlingua107.py`
  (venv with speechbrain 1.1.2, torch / torchaudio CPU, soundfile; note `EncoderClassifier.from_hparams(savedir=<model dir>)` drops a
  `label_encoder.ckpt` copy into the folder). `EcapaTdnnGraph` is shared with the Qwen3-TTS / Qwen2.5-Omni speaker encoders: SpeechBrain's batch
  norms (TDNN `<layer>.norm.*`, `asp_bn.*`) are applied only when the weights have running statistics, so those encoders build unchanged.
  A recognizer gets an automatic language with `WithLanguageIdentifier` (`LanguageIdentifyingRecognizer`); live transcription without a language goes
  through `LiveLanguageIdentification` (#2876: hold back until `LanguageIdentificationWindow` of speech after an energy onset, identify, replay; leading
  audio beyond 10 s dropped and update times shifted). The ASP.NET endpoints attach the server's identifier in `SpokenLanguageModels.AttachAsync`
  (`SharplightServerOptions.LanguageIdentificationModel`); never dispose the wrapper it returns (it disposes the recognizer). 1 s of speech was enough
  for en / fr / pl on the test clips (`A_live_transcription_gets_its_language_from_the_first_second_of_speech`).
  Whisper path (#2877): `EncoderDecoderSpeechRecognizer.GetService` hands out an `EncoderDecoderLanguageIdentifier` when `CanDetectLanguage`
  (shares the network and gate; `LanguageLogitsAsync` = the first window's `LanguageLogits`, the same step as `DetectLanguage`). Both identifiers
  rank through `SpokenLanguageRanking` (candidates, softmax). Test: Speech.Tests `WhisperLanguageIdentifierTests` against
  `Fixtures/language.whisper-{tiny,base}.json` (`tools/make_whisper_language_fixtures.py`; fedora-ws venv `~/venvs/hfcanary`, transformers 5.25).
- Audio models beyond speech (#17, model-support section 16, `tests/Sharplight.AudioModels.Tests`): checkpoints in `~/models/audio-models/<name>`
  as downloaded from the Hub (`encodec_24khz`, `dac_44khz`, `mimi`, `clap-htsat-unfused` with its `pytorch_model.bin`, `musicgen-small`,
  `musicgen-medium` (`pytorch_model.bin`), `htdemucs` = KeighBee/demucs, `silero-vad/silero_vad_16k_op15.onnx` + `silero-vad/silero_vad` from
  the silero-vad 6.3 wheel (the file the docs long called "v5" is 6.3's); #2873 added `silero-vad/v5.1.2/silero_vad.onnx` and `v6.3/silero_vad.onnx` (wheels),
  whisper.cpp's `ggml-silero-v5.1.2.bin` / `v6.2.0.bin` (huggingface.co/ggml-org/whisper-vad), transcribe.cpp's `silero-vad-v6.2-F32.gguf`
  (handy-computer/silero-vad-v6.2-gguf) and `silero-vad-v6.3.gguf` (`tools/audio-reference/silero_vad_gguf.py` from the op15 export), with streaming
  references from `reference_silero_stream.py` (artifact `refs/silero-vad-issue-2873.tar.gz`, extract into `~/models/audio-models`); references from `tools/audio-reference/reference_*.py` (venv with transformers, torch CPU, demucs, onnxruntime,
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
  Higgs Audio v2 tokenizer (#1559): `higgs-audio-v2-tokenizer` = k2-fsa/OmniVoice's `audio_tokenizer/`; refs `reference_higgs_audio_tokenizer.py` (needs
  torchaudio: `pip install --no-deps --target <dir> torchaudio==2.11.1` + `PYTHONPATH=<dir>` works with torch 2.15), artifact
  `refs/higgs-audio-tokenizer-refs-issue-1559.tar.gz` (extract into `~/models/audio-models`). It also writes each code's runner-up entry and relative distance
  gap (`higgs_codes_alt.i32` / `higgs_codes_gap.f32`): jfk codebook 4 frame 11 is a 1.8e-6 tie (410 vs 520) that the CPU flips, which `HiggsAudioCodecTests`
  accepts below a gap of 1e-5 (the next-closest tie is 6.4e-5).
  MusicGen melody (#862): `musicgen-melody`, `musicgen-stereo-melody` (canonical `musicgen` + `musicgen.chroma.*`: conditioning rows prefilled into the step
  graphs' KV caches, host chroma `MelodyChroma`); refs artifact `refs/musicgen-melody-refs-issue-862.tar.gz`. The reference script prints the smallest guided
  top-2 margins: pick a prompt whose smallest is ≳ 7e-3 (CUDA flipped a 4e-3 one). torchaudio has no build for torch 2.15, so the script spells out the
  feature extractor's spectrogram with `torch.stft`.
  MusicGen melody large (#935): `musicgen-melody-large`, `musicgen-stereo-melody-large` (3 safetensors shards); refs artifact
  `refs/musicgen-melody-large-refs-issue-935.tar.gz` (own prompts). Their GPU rows need ~20 GB for the decoder at the default Strict precision
  and fail to place on a 24 GB GPU; run them there with `SHARPLIGHT_MATRIX_PRECISION=reduced` (token-exact, audio 2.7e-4).

- GigaAM-v4 (#195, model-support section 40): `GigaAmHfMapping` reads ai-sage's remote-code layout without running it → `conformer_asr` with
  `encoder.type` "zapformer" (`ZapformerEncoder`; `ConformerAsrAdapter` picks encoders through `ISpeechEncoderGraph`). Checkpoints in
  `~/models/hf/GigaAM-v4` (main = RNN-T) and `~/models/hf/GigaAM-v4-ctc` (the `ctc` branch); references
  `tests/Sharplight.Speech.Tests/tools/make_gigaam_fixtures.py` (fedora-ws venv `~/venvs/gigaam`). The Vulkan device of the speech tests
  sees every GPU regardless of `CUDA_VISIBLE_DEVICES`: without an assigned GPU, run with `VK_DRIVER_FILES=/nonexistent.json` so its cases skip;
  under memory pressure run the suites with `-parallel none` (otherwise CPU placement fails with "group 'input' has no room").
  On NVIDIA GPUs (#271) the f16 GEMMs' activations move the ctc revision's encoder by up to 3 % (ids / text exact, f32 products ≤ 1.1e-4).
  Kept by decision (#455): marking costs up to 45 % of the encoder pass and changes no CER; `MatrixPrecision.Full` gives ≤ 1e-4 on both providers.
  GigaAM-Multilingual-v2 (#270, section 40.1, `~/models/hf/GigaAM-Multilingual-v2`): the language is the encoder's `prompt` input (slot
  vector, `SpeechRecognitionOptions.Language`, mixes "ru-en"; `SpeechLanguagePrompt`); fixture keys are `clip@language` (`make_gigaam_fixtures.py ... jfk.wav@en`).
  GigaAM-v3 (#279, section 41): the conformer checkpoints (`pytorch_model.bin`, `cfg.model.cfg`) map to `ConformerEncoder` with
  `encoder.subsampling.type` "conv1d" and `encoder.attention.position` "rotary" (`GigaAmHfMapping.Conformer.cs`); their stored window and
  filter bank are bf16-rounded, so the mapping rounds them too (`feature-extractor/window` attachment). Checkpoints `~/models/hf/GigaAM-v3-{e2e-rnnt,e2e-ctc,rnnt,ctc}`
  on 68a2a82ba96a and fedora-blackwell, references `tools/make_gigaam_v3_fixtures.py` (venv `~/venvs/gigaam` there; the remote code's import check needs a `pyannote` stub package).
  GPU checks (#278 CUDA, #489 Vulkan): every GigaAM checkpoint is token-exact; the default-precision GPU encoder bound is 5e-3 relative (5e-2 for v4-ctc; 2e-2 for v3-ctc, whose LibriSpeech rows 329-331 amplify f16 rounding to 8-9e-3 on CUDA and on Vulkan, depending on the flash-attention variant, #1011),
  `GpuEncoderMatchesReferenceWithF32Products` (both classes) checks 1e-4 with `matrix_f16` disabled. `hf download --include config.json a b`
  skipped config.json there — fetch it with a separate `hf download <repo> config.json`.

- Whisper word timestamps / temperature fallback (#14, model-support section 13 "STT quality features"): `WordAlignment` ports openai-whisper's
  `timing.py` over the `align` graph (cross-attention scores of the alignment heads, fixed 1500 rows: only fixed-window pre-norm decoders get it).
  References `tests/Sharplight.Speech.Tests/tools/make_whisper_word_fixtures.py` (68a2a82ba96a venv `~/venvs/whisper`: torch CPU, transformers,
  openai-whisper; ~10 min per model on the CPU). Compare against transformers' tokens with openai's alignment on audio-padded features, not
  openai's own `transcribe` (other decoding rules, zero-padded log-mel).

- Frame recognizers on recordings over 30 s (#941, model-support section 13 "Recordings longer than a window"): `FrameWindowing` (quiet cuts,
  3 s context after each cut, next window starts at the cut, per-window features), words merged by `FrameWordMerge` (#1257: words up to 1 s past the cut from the earlier window, threshold + alignment by text and time,
  words the next window skips at its start borrowed from the earlier one; #1416: a window that emits its first words late, as nemotron-3.5-asr-streaming-0.6b does by 0.2-0.3 s, is aligned by a run of up to three word texts within 1 s, test `WordMergeKeepsEveryWordOnceWhenTheNextWindowIsLate`). `SweptCutKeepsEveryWordOnce` (cut forced into speech) shows
  losses parakeet-ctc-0.6b never has: test merge changes on parakeet-tdt-0.6b-v3 (fedora-ws: `~/models/hf/parakeet-tdt-0.6b-v3`).
  Measure changes with `FrameWindowingTests.LongRecordingWer` (`SHARPLIGHT_LONG_SPEECH` = joined LibriSpeech chapters from
  `tests/Sharplight.Speech.Tests/tools/make_long_librispeech.py`; `_OUT` dumps the transcripts, `_FILES=n` takes the first n). parakeet-tdt-0.6b-v3
  skips whole sentences of windows that start mid-speech (transformers too): check a suspicious window against transformers' `ParakeetForTDT`
  (`~/venvs/audioref` on fedora-blackwell) before calling it an engine bug. fedora-blackwell has nemotron-3.5-asr-streaming-0.6b, parakeet-tdt-0.6b-v3
  and wav2vec2-base-960h in `~/models/hf`; 9031898e6dc8 has those and parakeet-ctc-0.6b (catalog revisions, #1416), so the CPU rows of
  `FrameWindowingTests` run there.
- parakeet-ultra (moondream) stores its encoder linears / convolutions in f16 (the other Parakeets are f32): on GPUs those matmuls read
  f16-rounded activations at the default precision, 3e-4 - 1.3e-3 relative encoder error vs ~1e-6 for f32 checkpoints (#983). The parity test's
  GPU bound for f16 checkpoints is 5e-3 (`HalfWeightModels`); `GpuEncoderMatchesTransformersAtFullPrecision` (`MatrixPrecision.Full`, ~5e-6) checks the graph.
  fedora-ws has the checkpoint in `~/models/hf/parakeet-ultra` (and parakeet-ctc-0.6b, parakeet-tdt-0.6b-v3).

- Live transcription (#948, model-support section 13 "Live transcription"): `ISpeechRecognizer.TranscribeLiveAsync` is a default interface method
  (`LiveTranscription` re-decodes with local agreement, `LiveTranscriptionState` holds the logic; call it through the interface type), overridden by
  recognizers that stream natively (`MoshiSpeechRecognizer.LiveStream`; Voxtral Realtime: `CausalAudioSpeechRecognizer.Live.cs`, #1043, graphs
  `audio_encode_stem` / `audio_encode_stream` with per-layer K / V states, tiny model `tests/Sharplight.Speech.Tests/tools/make_tiny_voxtral_realtime.py` →
  `~/models/hf/tiny-random-voxtral-realtime`, artifact `models/tiny-random-voxtral-realtime-issue-1043.tar.gz`, `VoxtralRealtimeLiveTests`). A new wrapper of an `ISpeechRecognizer` must forward it, or it falls back to
  re-decoding. Tests: `LiveTranscriptionTests` (Core.Tests, scripted recognizer, paced source), `LiveTranscriptionRealTests` (Speech.Tests, whisper.cpp
  files; both sources are paced by the passes they trigger, never by wall-clock time, so the "before the audio ended" asserts hold on a loaded machine: #1145, #1097), `MoshiSttTests.Live_transcription_gives_the_recordings_words`. HTTP (#958): `LiveTranscriptionApi` (WebSocket on `GET /v1/audio/transcriptions`)
  and the conversation WebSocket share `RealtimeAudioSession` (receive loop, PCM input, events, close) and the per-model gate `ClientSlots<TClient>`;
  WebSocket routes are mapped for `GET` and `CONNECT` (HTTP/2 extended CONNECT; a `MapGet` route answers HTTP/2 WebSockets with 405, #929, `AudioWebSocketHttp2Tests`);
  `stream=true` SSE in `AudioApi.StreamAsync`. Tests: Serving.Tests `LiveTranscriptionApiTests`, `AudioApiTests.StreamTrue_*`.
  Re-decoding cuts (#1460): the next pass keeps 2-5 s of confirmed audio as context, cut at its quietest 0.1 s (`ContextBoundary`); never cut at or after
  the confirmed end — parakeet-tdt-0.6b-v3 returns nothing (or "I'm not sure if you're not going to be able to do that.") for clean 6-10 s windows that
  start inside speech, identically in transformers (checked on `ls-121-127105` 29.96 s + 5.88 s), and the old cut-at-the-end plus one-empty-pass-is-silence
  rule lost whole sentences (15.6 % live WER vs 0.3 % offline). Silence cuts need two quiet passes and audio below a quarter of the speech level. Scripted
  quirks for such behaviour: `LiveTranscriptionTests.Quirks` (the scripted recognizer reads words as runs of one level, so cuts may fall anywhere).
  Real-model check: Speech.Tests `LiveReDecodeTests` (Parakeet TDT / CTC on CPU, live = offline words); `LongRecordingLiveWer` on `SHARPLIGHT_LONG_SPEECH`
  (9031898e6dc8: `~/scratch/1044/long`, 4 chapters). Debug a seam by tracing each pass's start / duration / words in `LiveTranscriptionState.Accept`.
  Nemotron ASR streaming streams natively (#961): graph `encode_stream` (`ConformerEncoder.BuildStream`: per-layer attention-input / depthwise caches as
  inputs and row outputs, kept by `ConformerStreamEncoder`), loop in `FrameSpeechRecognizer.Live.cs`; tests `NemotronAsrLiveTests` (tiny model: artifact
  `models/tiny-random-nemotron-3.5-asr-issue-961.tar.gz` into `~/models/hf`, `tools/make_tiny_nemotron_asr.py`). An offline row count includes a last row
  completed by the subsampling's right padding (`CompleteRowsOf`). Live tests feed audio faster than real time: hold the feed while the model lags (the
  live test's `Progress`, #1044), or a loaded CPU gets every final after the audio ended. `LongRecordingUpdateLatency` times updates native vs re-decoding
  on `SHARPLIGHT_LONG_SPEECH` (real time, ~4 min per device; LibriSpeech test-clean parquet:
  `openslr/librispeech_asr` `refs/convert/parquet` `clean/test/0000.parquet` → `tools/make_long_librispeech.py <parquet> <out> 4 120`).
  Parakeet Unified streams natively too (#1465), but not cache-aware: its subsampling and depthwise convolutions are not causal and its front end normalizes
  per channel, so it runs NeMo's buffered streaming (`speech_to_text_streaming_infer_rnnt.py`, as transcribe.cpp): graph `encode_window` (the offline encoder
  with a `row_spans` input, `ConformerEncoder.Build(b, limited: true)`), loop `FrameSpeechRecognizer.Buffered.cs` (window of left / chunk / right context
  samples, features normalized over the window, rows past the window's whole rows not encoded = NeMo's pad mask, chunk rows decoded with the carried RNN-T
  state, right-context rows decoded from a state snapshot for the partial text, last step padded with right-context silence). The GGUF menus
  (`stt.parakeet.encoder.att_chunk_*_choices`) become `encoder.attention.window.*`; `UpdateInterval` picks the chunk. Offline keeps full attention.
  Test `ParakeetUnifiedLiveTests` (text = transcribe.cpp 0.5.2 `transcribe-cli --backend cpu --stream-buf-*-ms` at three geometries; `SHARPLIGHT_SPEECH_LATENCY=1`
  for the latency measurement). Live words go through `LiveWords` (shared by both native loops).
  Hosted `speech-recognition` models get `slots` recognizer clients (#979, `TaskKindClients.ClientCount`, footprint activations per client); uploads run on
  the least busy one without taking it (`ClientSlots.Share`); tests `HostedSpeechRecognizerApiTests`, Hosting.Tests `TaskModelClientCountTests`.
  Studio's Transcribe page has a *Live* mode over it (#960, `TranscribePageViewModel.TranscribeLiveAsync`, docs/studio.md); tests `SpeechPageTests.TranscribeLive_*`
  (fakes) and `StudioSpeechPagesRealTests.TranscribeLive_TranscribesJfkFromTheMicrophone` (Kyutai STT + whisper tiny, jfk.wav as the fake microphone).

- Spoken chat answers (#998, docs/api-overview.md "Spoken chat answers"): `ChatAudioOutput` (AspNetCore) speaks `/v1/chat/completions` answers with a synthesizer
  (`audio.model` → `SharplightRequestContext.ChatSpeechModel` (per request, #1060) → `ChatSpeechModel` → default; `SharplightEndpointOptions.Audio` off → 400; lookup shared with `/v1/audio/speech` via `AudioApi.AcquireSynthesizerAsync`); streamed, `InterleaveAsync` merges
  chat events and per-sentence PCM chunks (`SpeakableSentences`, Core) and holds the finish event until the speech is done. Tests: Serving.Tests
  `ChatAudioOutputTests` (`FakeSpeechSynthesizer`, `ApiHost.Create(services:)`), Core.Tests `SpeakableSentencesTests`. MiniCPM-o 4.5's own voice (#1058): `MiniCpmoChatSpeech` (an `IChatSpeechOutput`, created by `LlmChatModelLoader` from `ModelImporterCatalog.FindPairedModels`, and loaded lazily) gets the answer tokens' final hidden states through the engine's per-request `IHiddenStateSink` (`GenerationRequest.HiddenStates`). The sink receives rows before the step's results are processed, so the last fed row arrives before the finish, and `Complete` says how many generated tokens were fed: all of them after a stop token, all but the last after a length or stop-string end. `ChatSpokenAnswer` then runs `MiniCpmoTts.SpeechTokens(..., produced:)` into `MiniCpmoToken2Wav.DecodeStreamingAsync`. Tests: Serving.Tests `ChatOwnVoiceTests` (`FakeChatSpeechOutput`, `FakeBatchDecoder.HiddenSize`), Import.Gguf.Tests `GgufPairedModelsTests`, and with the real model TextToSpeech.Tests `MiniCpmoTtsTests.Chat_answer_is_spoken_in_the_models_own_voice` (CPU, about 12 s on fedora-ws, whose `~/models/gguf/MiniCPM-o-4_5/` now also holds the Q4_K_M text GGUF and `tts/`). Streaming mode (#1158, the default): `ChatSpokenAnswer`'s streaming constructor puts the rows into a `ChatAnswerStream`. A row is final once a later step started after it, or at `Complete` (fed). `MiniCpmoChatSpeech` reads the stream in 10-token text chunks on a thread of its own (`TryNext` blocks) into `MiniCpmoTts.StreamSpeechTokens`; `streaming: false` keeps the after-the-text path. Tests: Serving.Tests `ChatSpokenAnswerStreamingTests` (`FakeChatSpeechOutput.StreamingChunk`) and TextToSpeech.Tests `MiniCpmoTtsTests.Streaming_tokens_match_the_reference` (`tts-stream-ref/`, artifact `refs/minicpmo45-tts-stream-ref-issue-1158.tar.gz`). Memory (#1187): `ChatSpeechModels` sizes the two models from their file starts (weights, plus a quarter and 256 MiB each) and `LlmChatModelLoader.Prepare` adds that to the primary device's requirement (the decoders' `primaryLimit` drops by it); at first use they load on the primary device, or on the fallback when it has less free by then. `ChatModelOptions.OwnVoice` = false (hosting `ownVoice`, `serve --model ...,own-voice=false`, Studio *Own voice*) skips `FindPairedModels`. Tests: Hosting.Tests `OwnVoiceHostingTests` (`PairedGgufImporter` over tiny GGUFs). Time to first audio (#1207): `DecodeAsync` writes the TTS tokens into a bounded channel (`lead`, default one token2wav chunk; 0 = unbounded), so the TTS model waits instead of competing with token2wav's chunk for the device; a linked token stops a waiting worker when the reader ends early. Real-model timing: `MiniCpmoTtsTests.Chat_answer_is_spoken_in_the_models_own_voice(streaming, gpu)` and `First_audio_chunk_breakdown(gpu)` (docs/benchmarks/1207.md); on the 16 GB Mac keep the engine small (`KvCacheTokens`, no image / audio input) or the speech models page. First audio on one GPU (#1424, docs/benchmarks/1424.md): the serving scheduler skips its steps while every running request's `IHiddenStateSink.HoldsGeneration` is true (polled about every ms; `[sched] held` in `SHARPLIGHT_SCHED_TRACE`). A streaming `ChatSpokenAnswer` holds from when its voice takes its first text chunk until its first audio chunk is out (`FirstAudioHold`, `SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS`, 1000 ms). It holds while the reader works on a chunk, and also while it waits for text once it called `ChatAnswerStream.HoldGeneration` (`MiniCpmoChatSpeech` calls it when token2wav's first chunk has its tokens). A voice whose first audio needs more text than it has must not call it, or the text waits for the limit. Beside requests that do not hold (#1495, docs/benchmarks/1495.md) the engine keeps stepping but waits `share / (1 - share)` of each step afterwards while some request holds (`SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE`, default 0.7; `[sched] yielded` in the trace). Tests: Serving.Tests `FirstAudioHoldTests`; real model `MiniCpmoTtsTests.Spoken_answer_beside_a_text_request`. token2wav's chunks (#1566, docs/benchmarks/1566.md): `MiniCpmoToken2WavStream` keeps the flow's per-block key / value caches (~330 MB per stream: 2 × 5 steps × 16 blocks of P + 100 frames) in buffers updated in place (`BlockKv` / `PrependBlockRows`, trimming in `CompleteChunk`), `DecodeStreamingAsync` prefetches the voice's prompt cache (`Prefetch`) while the first chunk's tokens are produced and frees the buffers (native memory) when the decode ends (`ReleaseBuffers`, else the finalizer: dead managed buffers waited for a GC and cost the next CPU load its room); never rebuild those caches as new arrays per chunk (that was ~0.8 GB of large-object garbage per chunk and paged the 16 GB Mac). `SHARPLIGHT_T2W_TIMING=1` prints per chunk each graph's runs, wall, device and wait time (a wait well above the device time = queued behind other work) and the cache host work. Device flow (#1575, docs/benchmarks/1575.md): `DecodeStreamingAsync` gives one stream at a time device-resident caches (`TryUseDeviceFlow` / `ReleaseDeviceFlow`, `MiniCpmoToken2Wav.DeviceFlow.cs`): `MiniCpmoToken2WavFlowGraph` runs all Euler steps with cond + uncond batched as one graph per chunk (4 graph runs per chunk instead of 13) over `MiniCpmoToken2WavFlowStates` (two regions of R rows per step and block; the stream's `DeviceChunk` lays out where a chunk's rows go and which rows the trim keeps), loaded per stream by a graph compiled in the flow graph's state scope (`TaskModel.CompileSharingStates`). Other streams, `OpenStream` users and `Decode` keep the host caches; `SHARPLIGHT_T2W_DEVICE_FLOW=0` keeps all on the host. `MiniCpmoToken2WavTests.Device_flow_matches_the_host_caches` checks the two (bit-identical on CPU). Metal pitfall: one `Attention` over row spans whose 64-query blocks mix rows of different spans gave NaN rows, so each evaluation has its own attention (#1582). Round 2 (#1583, docs/benchmarks/1583.md): the conformer layer caches are states too (`MiniCpmoToken2WavGraphs.BuildEncoder(..., states)`, compiled in the flow graph's scope before any prompt-cache graph so it owns them; a chunk's rows are appended in the graph, `MiniCpmoToken2WavStream.DeviceConformer` lays out the append / trim), and the states keep a resident copy of the last loaded voice's prompt cache (rows after the live ones, `MiniCpmoToken2WavFlowStates.PristineFrames` / `PristineTokens`), so a stream of that voice starts with `CompiledModel.CopyStateRows` instead of a read + upload (`SHARPLIGHT_T2W_RESIDENT_VOICE=0`: no copy, ~190 MB less device memory). `Device_flow_matches_the_host_caches` runs a second stream from the copy. Speech length (#1577): the reference bounds a streaming chunk only by its 500 steps, so a sampled turn that misses its end token babbled up to 20 s per chunk; `MiniCpmoTts.StreamingChunkLimit` (16 per text token + 100, 260 for 10 tokens) is the default `chunkMaxTokens` (normal chunks: 41-131 tokens). `MiniCpmoTtsTests.Streaming_speech_length_over_seeds(gpu)` prints the per-chunk counts over `SHARPLIGHT_MINICPMO_TTS_SEEDS` seeds. Open points: one answer at a time (the TTS session is held for the whole answer). Qwen2.5-Omni's voice (#1029, `Qwen25OmniChatSpeech`, docs/model-support/1029.md) needs the prompt's rows too: its `ChatSpokenAnswer` sets `IncludesPrompt` (the sink then gets rows from prompt position 0, and `ModelService.Submit` sets `BypassPrefixCache`, or cached prompt rows would never arrive) and a `SystemPrompt`; the speak delegate gets `ChatAnswerRows` (tokens, hidden, `PromptRows`, positions, media rows). Since #1194 the talker follows the thinker by default (`Qwen25OmniChatSpeech.Streaming`; false = after the whole text): the streaming `ChatSpokenAnswer` constructor takes `includesPrompt`, the `ChatAnswerStream` then carries the prompt's rows first (its `Prompt` = `ChatAnswerPrompt`, set by `SetPrompt`; `Complete` gets prompt rows + fed), `StreamedTalkerInput` waits for P + 1 final rows and hands `Qwen25OmniTalker.Codes(prompt, reply, ...)` a reply callback that blocks for answer row k + 1 at step k (then text eos, then pad), so the codes equal the whole-answer path's (TextToSpeech.Tests `Qwen25OmniStreamedTalkerTests`; Serving.Tests `ChatSpokenAnswerPromptStreamingTests`). The talker holds its session while it waits, as before one answer at a time. `Qwen25OmniChatSpeech.Dispose` releases the talker and token2wav only once the answers still being spoken stop (disposing them under a running talker step corrupted the native heap). `LlmChatModelLoader` picks it over MiniCPM-o's when the thinker's source metadata has `<arch>.speech.qwen25_omni_talker` (`Qwen25OmniChatSpeech.Speaks`). Streamed token2wav: `Qwen25OmniToken2WavStream` (block-aligned windows, the single pass's noise per frame; `NoiseSource` must be prefix-consistent). The conversation is `Qwen25OmniConversation` (`ISpeechConversation` of the kind `text-generation` thinker, `Qwen25OmniConversationFactory`), a thin owner of an engine over the generic `ChatSpeechConversation` (#1193: any `ModelService` with `SupportsAudio` and `Options.SpeechOutput`; `ChatSpeechConversation.For(service)` caches one per service). A voice that samples per answer implements the internal `ISampledChatSpeechOutput` (Qwen's talker takes `AudioSampling`). Hosted chat models serve `/v1/audio/conversation` through `HostTaskModels.TryAcquireChatConversationAsync`, Studio's `EngineLoadedModel` hands the same client out for `AcquireClientAsync<ISpeechConversation>` and flags `ModelCapabilities.SpeechConversation` (the Converse picker offers such chat models). Tests: Serving.Tests `ChatSpeechConversationTests` (`FakeChatAudioEncoder` + its `Layout` make the fake service hear recordings), Studio.Tests `ConverseTurnBasedTests` (`FakeTurnConversation`). Real-model tests: TextToSpeech.Tests `Qwen25OmniSpeechConversationTests` (3B in `~/models/hf/Qwen2.5-Omni-3B` with `talker-reference/`, whisper base.en, `~/models/audio/jfk.wav`).
  Saved token2wav voices (#1163): `MiniCpmoToken2Wav` is an `IVoiceCloner`; its profiles hold the whole prompt cache in `prompt_cache.gguf`'s names / layout
  (~350 MB for a 10-s prompt), so load them with `AddVoice(VoiceLibrary, name)` (streams the estimator cache from `tensors.bin`), not `VoiceLibrary.Load`.
  `MiniCpmoChatSpeech` takes the library (`ChatModelOptions.VoiceLibrary`, hosting sets `StorageLayout`'s) and lists only built-in + library voices then.
  HTTP: `VoiceApi` (`/v1/audio/voices`), `VoiceApi.Resolve` turns a saved name into `SpeechVoice.FromProfile` for cloning synthesizers. Tests:
  Serving.Tests `VoiceApiTests` (`FakeVoiceCloningSynthesizer`), TextToSpeech.Tests `MiniCpmoToken2WavSavedVoiceTests`.
  MiniCPM-o 2.6 speaks differently (#995, model-support section 12.7): `MiniCpmoChatTts` (ChatTTS decoder + DVAE + Vocos, folder from
  `tests/Sharplight.TextToSpeech.Tests/tools/fetch_minicpmo26_tts.py`) takes the LLM's hidden state at `<|spk|>` as its one speaker row. Chat wiring (#1162): `MiniCpmo26ChatSpeech` (`IChatSpeechOutput`; `LlmChatModelLoader` creates it when `FindPairedModels` gives a `SpeechGenerator` without a `SpeechDecoder` and the vocabulary has `<|spk|>` / `<|tts_eos|>`) uses `IncludesPrompt` for the `<|spk|>` row and `ChatSpokenAnswer.Template` (a voice's own chat template, here `default_tts_chat_template`; `ModelService.BuildPrompt` renders with it). Pairing: Import.Gguf `GgufImporter.FindPairedModels` (`tts/` with the chattts config, light check) and `MiniCpmVResamplerHfMapping.FindPairedModels` (`<release>/tts`). Real-model test: TextToSpeech.Tests `MiniCpmo26TtsTests.Chat_answer_is_spoken_in_the_models_own_voice` (CPU, ~10 s on 9031898e6dc8: `~/models/gguf/MiniCPM-o-2_6/Model-7.6B-Q4_K_M.gguf` with `tts` linked to `~/models/tts/MiniCPM-o-2_6-tts`; `SHARPLIGHT_MINICPMO26_LLM`).
  Its streaming text mask (text revealed ten tokens per 50 audio steps) is a `CachedAttention` key `selection` input fed by the host, a pattern for other
  decoders whose mask is not causal / windowed. Its reference needs transformers 4.44.2 (`~/venvs/minicpmo26-tts` on fedora-blackwell).

- Prepared at load (#1463, benchmarks/1463.md): recognizers compile their graphs lazily (constructors stay cheap), so hosts call
  `ITaskClient.PrepareAsync` after creating them when `TaskLoadOptions.WarmUp` is on: `TaskModelLoader` (hosting, Studio, C API) and
  `TaskClientProvider.CreateAsync`. `ISpeechRecognizer`'s default (`SpeechRecognizerWarmUp`) transcribes one second of silence through the
  request path; a recognizer that compiles more per request shape (another window size, beam search) must make the warm-up reach it, and
  wrappers forward `PrepareAsync` (`VoiceActivityDetectingRecognizer`). Check with `RecognizerWarmUpTests` (load statistics unchanged by the
  first transcription; fails with `SHARPLIGHT_TASK_WARMUP=0`). #1468 (benchmarks/1468.md) extended it: `ISpeechSynthesizer`'s default
  (`SpeechSynthesizerWarmUp`) speaks "Hello." with the default voice (models that need a voice from the request reject it before running
  anything and compile on their first request; the warm-up swallows only those `ArgumentException` / `InvalidOperationException` /
  `NotSupportedException` rejections), `IVoiceActivityDetector`'s default analyzes one second of silence, and the built-in embedder,
  reranker, classifier, entity-extractor and span-scorer clients run one tiny input; `VoiceActivityDetectingRecognizer` prepares its
  detector too. Checks: `SynthesizerWarmUpTests`, `VoiceActivityWarmUpTests`, Embeddings `WarmUpTests`. #1474 (benchmarks/1474.md): image and video
  generators prepare **compile-only** (a denoising run is too long for a load): `LatentDiffusionGenerator` compiles the text encoders,
  denoiser and VAE decoder at the native size, `VideoDiffusionGenerator` the text encoders and first denoiser at the default size and
  frame count (VAE decoders, image encoders, second experts and other sizes still compile on the request that needs them; models that
  barely fit compile only the text encoders); `RefinedImageGenerator` prepares both stages. Check: ImageGeneration `WarmUpTests`.
  #1522 (benchmarks/1522.md): vision clients, upscalers and the visual-document embedder are prepared too (docs/notes/tasks.md "Prepared at load").

- Graph log-mel front end (#752, model-support section 13 "Host"): `TaskLoadOptions.AudioFeatureExtraction = Graph` (toggle `SHARPLIGHT_AUDIO_FEATURES`; the default `Auto` is Graph on CUDA, #817, Metal, #1170, and discrete Vulkan GPUs, #1546 (the providers report it as `DeviceInfo.PrefersGraphFrontEnds`, #2049; Core never checks provider names); exposed as hosting `audioFeatureExtraction`, CLI `--audio-features`, Studio *Audio features*, #819)
  gives the speech recognizers `GraphLogMelSpectrogram` (`AudioFeatureExtractors.CreateRecognizerFrontEnd`; recognizers dispose it); other
  `AudioFeatureExtractors.Create` callers stay on the host. Whole-recording steps (Whisper clamp, per-channel norm) run on the host in
  `LogMelSpectrogram.Finish`; keep host and graph forms in step when adding log-mel options. Tests: `GraphLogMelSpectrogramTests` (no assets).
  Its power spectrum is one dense Mul of the [re, im] pairs into a mel MatMul over a column-doubled filter bank (#884, benchmarks §301.2).
  The GPU `Dft` is a double-f32 mixed-radix FFT (`GraphLowerer.Fft.cs`, #1022, §301.5) for lengths with prime factors 2 / 3 / 5 / 7 whose row
  (16 B per term) fits the device's workgroup memory, at most 3072 (`FftMaxLength`, #1172: 2048 on Metal / llvmpipe's 32 KiB, 3072 on NVIDIA's 48 KiB):
  keep the hi + lo values (a plain-f32 FFT is less accurate than the compensated direct sum: Whisper 128 mels at 2.68e-5 of its 2.76e-5 bound),
  the f64-rounded twiddle table (no device sin / cos), `precise` TwoSums and the TwoProduct on `fma`. `SHARPLIGHT_DFT_DIRECT=1` forces the direct form.
  Longer smooth rows run a four-step FFT (`FftShapeFor`, #1242: column FFTs + twiddle into a global double-f32 scratch row, then row FFTs;
  two kernels), lengths with a prime factor above 7 Bluestein's chirp-z over the smallest smooth size ≥ 2L − 1 (one kernel, or four
  four-step kernels; the chirp and the kernel's spectrum are f64-computed constant tables, `HostFft`). The direct f32 sum
  (`GraphLowerer.Signal.cs`) is left for `SHARPLIGHT_DFT_DIRECT=1` and `out_bins` > length: keep its quadrant-reduced twiddle and Kahan sums, Metal misses Whisper's bound without either (#818, §301.3),
  the `precise` Kahan temporaries and the polynomial sin / cos (NVIDIA's Vulkan driver folds the compensation away and its builtin sin / cos are
  the hardware approximation: Whisper misses its bound without either, #817, §301.4).

- Whisper on GPUs (#939, benchmarks §326): dense Conv1d from 16 output rows lowers to an im2col copy + the matmul kernels (`LowerConv1dGemm`,
  `SHARPLIGHT_CONV1D_GEMM_MIN_ROWS`; the direct kernel took 0.5 s of large-v3-turbo's encoder on the M6); weights of ≥ 2^16 elements from 1 row
  (#985, `Conv1dFewRowMinProduct`: ≤ 8 rows on the matmul's matvecs, then split-K), 2^13-2^16 elements from 2 rows (#1045,
  `Conv1dMidRowMinProduct`, docs/benchmarks/1045.md; RTX 5090 CUDA only); narrower convs keep the direct kernel below 16 rows; bidirectional / cross attention of ≤ 4
  query rows splits its keys like decode attention (`SplitFullAttention`, `SHARPLIGHT_ATTN_SPLIT_FULL=0`); audio encoders whose projections are
  not f32 (ggml / GGUF / f16 files) mark their self-attention `f16_products` (arch key `encoder.attention.f16_products`). Time transcriptions with
  `sharplight-transcribe --repeat N`; the Mac mini has transcribe.cpp (Metal) in `~/src/transcribe.cpp/build/bin` (cmake from `~/venvs/cmake`) and
  the handy-computer GGUFs in `~/models/whisper-gguf/handy-computer`.
  NVIDIA (#951, benchmarks §328): `sharplight-transcribe --provider cuda|vulkan` (CUDA registered after Vulkan); fedora-blackwell has transcribe.cpp
  `af4ea6d4` in `~/src/transcribe.cpp/build-{cuda,vk}/bin` (CUDA: nvcc `~/.local/cuda-13.2`, `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`), the same
  GGUFs, oxide-lab's files and the HF speech checkpoints. `BenchTests.Conv1dForms` (`SHARPLIGHT_BENCH=1`, twice: default and
  `SHARPLIGHT_CONV1D_GEMM_MIN_ROWS=0`) times the GEMM and direct Conv1d forms on the speech / codec shapes.
  Stage profile (#1260, docs/benchmarks/1260.md): `SHARPLIGHT_SPEECH_TIMING=1` makes encoder-decoder recognizers print per request
  features / encoder / decoder first pass / single-token steps with wall, device and host ms per run (`SpeechStageTiming`), plus the
  encoder's and decoder's GPU ms per launch kind under `SHARPLIGHT_MTL_PROFILE=1` (profiled kernels run ~2x slower: compare shares, and
  A/B with unprofiled device times). The M1-M4 kernels on the M6: `SHARPLIGHT_MTL_TENSOR_OPS=0 SHARPLIGHT_MTL_MV_FAMILY=7`
  (transcribe.cpp: `GGML_METAL_TENSOR_DISABLE=1`). `bench/results/s1260/whisper-ab.sh` runs the encoder / decoder switch variants
  against transcribe.cpp (written for the customer's M1 Pro). transcribe.cpp's `timings:` line covers the first window only.
  M1 Pro results (#1440, docs/benchmarks/1440.md): `gemm_sg`'s default block stays (no SG_SGM / SG_SGN win), the decoder is level, and the
  gap was the encoder attention (3.8x the M6's time on `fa` FA_FRAG8), which now runs `fm`'s FULL_ATTN form on M1-M4.

- Conformer RelativeAttention on GPU (#1123, docs/benchmarks/1123.md): `GraphLowerer.RelativeAttention.cs` is a tiled flash kernel (64 query rows,
  32-key steps, value heads up to 128); `SHARPLIGHT_RELATTN_TILED=0` falls back to the old per-(row, head) kernel. To profile a transcription on Metal,
  `SHARPLIGHT_MTL_PROFILE=1` collects per-launch times, but `sharplight-transcribe` does not print them: read `IProfiledSegment.ProfileReport()` of the
  task model's compiled segments (a temporary print at process exit works; encoder-decoders print it with `SHARPLIGHT_SPEECH_TIMING=1`). Next speech GPU gaps: #1420 (1x1 subsampling convs), #1421.
  On Metal the kernel runs on 8x8 f32 simdgroup matrices (#1421, docs/benchmarks/1421.md, `GraphLowerer.RelativeAttentionFragments.cs`,
  `SHARPLIGHT_RELATTN_SG=0` for the scalar tiled kernel; value heads a multiple of 8 up to 128): 8 SIMD-groups x 8 query rows, qc / qp held as A
  fragments in registers for the whole key walk, the position term as an 8 x 40 product per SIMD-group whose diagonals are gathered through
  threadgroup memory, the softmax in registers (a lane's score elements share its accumulator elements' row; 4 lanes per row, xor 1 / 8) and
  the probabilities fed to P·V as A fragments unchanged. Fragment products of each 32-dim chunk / key step start from zero and are added to
  f32 registers (#907). Staging the qc / qp rows per key step cost as much as the products (first version no faster than the scalar kernel).
  Under fast / reduced matrix precision on M5 / M6 it runs on Metal 4 tensor operations instead (#1481, docs/benchmarks/1481.md,
  `GraphLowerer.RelativeAttentionTensorOps.cs`, `SHARPLIGHT_RELATTN_TM=0`): an f16 copy launch with zero rows around the inputs, then `matmul2d`
  score products from device memory (content 32 x 32 and position 32 x 64 per half of 4 SIMD-groups), the softmax through threadgroup memory
  (P · 2^14 in f16) and P·V on carried accumulators. Canary 1B: 11.4 → 4.9 + 2.5 (copy) ms over 32 layers. Strict keeps the f32 kernel:
  `matmul2d` on f32 operands runs at the simdgroup f32 rate, and 3 split-f16 products per term would cost what the f32 products cost.
  #1837 (docs/benchmarks/1837.md, `GraphLowerer.RelativeAttentionOperands.cs`, `SHARPLIGHT_RELATTN_OPERAND_STORES=0`): the copy launch is gone. Each
  operand has its own f16 region (`RelativeAttentionOperand`, tied to the produced value's lifetime). Its producer writes it where it can:
  the elementwise qc / qp group stores f16 there instead of f32; the split-K reductions (`splitk_reduce` of gemm_cm2, gemm_sg, gemm_mmq), the
  unsplit gemm_sg (an identity `MM_EPI` store) and a matmul's separate bias launch write k / v / positions with `Y_HALF` 2 (no f32 rows).
  Per-operand conversion launches cover the other steps (`!ServedAt`). The rows around an operand are not zeroed: they only enter masked
  scores or dropped rows. The exception is v's rows after the last, which P·V multiplies by zero probabilities: the kernel zeroes them itself
  (canary gives NaN logits without that).
- Pointwise SequenceConv2d (#1420, docs/benchmarks/1420.md): 1×1 / stride 1 / one group runs as `seqconv2d-rows` transpose + the weight type's matmul +
  `seqconv2d-cols` transpose with the bias (`LowerPointwiseSequenceConv2d`; `SHARPLIGHT_SEQCONV2D_GEMM=0` for the direct kernel). The 3×3 stride-2 and
  depthwise subsampling convolutions still run the direct kernel (0.74 / 0.88 ms at 2940 frames on the M6). `SHARPLIGHT_SPEECH_TIMING=1` lists only the
  30 heaviest launch kinds.
- Cached cross-attention states (#1419, docs/benchmarks/1419.md): `decoder.layers.N.cross_k` / `cross_v` of `cross_attention.cached` encoder-decoders take the KV cache's
  precision (f16 by default, f32 with f32 KV caches, f16 for block-quantized ones); the GPU lowering reads dense f16 K / V of `Attention` in place (`FullAttentionKv`),
  anything else is copied to dense f32. Dia / Moshi TTS cross states are still f32.
- Long-form without timestamp tokens (#1461): `EncoderDecoderSpeechRecognizer` cuts recordings longer than the encoder window with
  `WaveformChunking` (metadata `speech.chunk_seconds` / `chunk_search_seconds` / `chunk_overlap_seconds`; Canary mappings set 30 / 5 / 1, models
  with neither timestamps nor chunk keys get `WaveformChunking.ForWindow`). With an overlap, each chunk's text is held back until the next one is
  aligned with it (`OverlapTextMerge.Align`: Smith-Waterman over word keys gated by the place the shared audio predicts — without that gate a
  misheard chunk edge matched a repeated phrase seconds earlier). Cohere Transcribe keeps its transformers chunking without overlap. Tests:
  Core.Tests `OverlapTextMergeTests`, Speech.Tests `CanaryLongFormTests` (canary-1b-v2 HF, CPU, ~70 s; don't test with a recording repeated
  back to back: Canary decodes a repetition once) and `MoonshineLongFormTests` (moonshine-tiny HF).
  Seam support (#2251): chunks cut in a pause share no word, and the place gate cannot tell (1 s of shared audio, 1 s of tolerance), so one
  common word of two sentences ("guardians of our democracy." / "All of us owe them") used to become the switch point and the words between
  were dropped. `Align` now rates every alignment ending in a matched pair (`Support`: 2 per pair, 1 per dropped word the other chunk
  confirms at the same place (`Resembles`: cut-off or slightly misheard), -2 per unconfirmed dropped word, 2 when the pairs reach one chunk's
  edge) and switches only at `MinSupport` (2); else both texts are kept whole — when in doubt a doubled word, never a dropped one. Don't
  loosen this without the seam sweep: real seams of both kinds are the `InlineData` of `OverlapTextMergeTests`. `SHARPLIGHT_SPEECH_CHUNK_LOG=1`
  prints each chunk's text and each seam's decision (stderr). Test recording: `~/models/audio/gb0.wav` (whisper.cpp's sample gb0, 127 s,
  public domain; artifact `audio/gb0.wav`, or whisper.cpp's `samples/gb0.ogg` source converted to 16 kHz mono PCM16), its text
  `Fixtures/gb0.txt`; `Gb0_keeps_the_words_at_a_cut_between_sentences` runs `speech-gguf/canary-{180m-flash,1b-v2}-Q8_0.gguf` on the CPU (~25 s).
  transcribe.cpp v0.5.2 decodes a long recording in one pass and loses most of it on Canary (gb0: 129-149 of 375 words; nothing over 400 s),
  so it is no reference for long-form word counts; canary-180m-flash returns an empty text for some chunks of plain speech in both engines.
  Empty chunks (#2266): canary-180m-flash ends some 13-24 s stretches of plain speech at its first token (gb0 50.95-71.90 s and six more; transcribe.cpp
  too; canary-1b-flash / -1b-v2 never). It depends on the exact cut: moving the start by 0.2-0.5 s decodes most of them, moving the end mostly
  does not (no NeMo on fedora-ws to compare first-step logits; only the Q8_0 file of the 180m model was there). So a window or chunk without text
  whose audio has at least `RedecodeLoudSeconds` (1.5 s) not quiet (`WaveformChunking.LoudSeconds`: 0.1 s RMS windows >= -50 dBFS and 12 dB above
  the stretch's quietest) is split at the quietest 0.1 s of its middle third and the halves decoded on their own, empty halves again (depth 3,
  pieces >= 4 s); what stays empty is a `[speech]` line on stderr. Not for timestamp-token models (Whisper's no-speech skip is deliberate).
  Test: `CanaryLongFormTests.Gb0_stretch_the_small_model_ends_at_once_keeps_its_words` (the seven stretches vs canary-1b-v2). `OverlapTextMerge`
  also aligns resembling words of >= 4 letters (`Resembles`, score 1 vs 2 for equal; switch point at the middle equal pair), so
  "Catalogue." / "catalog" is kept once.
- Pauses in Whisper clips (#2871, docs/benchmarks/2871.md): large-v3-turbo hallucinates around long pauses and after digital silence at a
  clip's start (a phrase in a loop, or one word per second through the pause) and the loop replaces speech — transformers' fp32 checkpoint and
  transcribe.cpp do it too, so compare against them before suspecting the engine. `EncoderDecoderSpeechRecognizer` (timestamp-token models,
  not the chunked path) shortens quiet stretches >= 2 s to 1 s (`SilenceCompaction`, `WaveformChunking.LoudSeconds`' quiet rule, times mapped
  back) and decodes a window whose text compresses above 2.4 again in the other timestamp mode (`IsRepetitive`). Toggles
  `SHARPLIGHT_SPEECH_COMPACT_SILENCE=0` / `SHARPLIGHT_SPEECH_ALTERNATE_MODE=0`. Test `WhisperPauseTests` (obama-45s.wav spliced with 3 s / 10 s
  of digital silence, CPU ~20 s). Clip sweeps: `bench/WhisperClipSweep` (one model load, a list of WAVs x granularity / language / prompt /
  fallback configurations, JSON lines) and its `scripts/` (phrase-aligned pause clips with per-passage references, character recall,
  transformers reference). Leading digital silence alone can still loop in both modes (even 50 ms before obama-45s.wav 15.05 s); dither and
  trimming did not help there.
- Missing end (#2888, docs/benchmarks/2888.md): Whisper sometimes ends a window with end-of-text before its last phrase (or, timestamped, closes
  the last segment at the clip's end with words left out). `EncoderDecoderSpeechRecognizer` finds where a consumed window's text ends (a window
  without timestamp tokens, or one ending in a lone timestamp) by word alignment (`AlignedTextEnd`, the align graph + `WordAlignment.Find`; the
  last timestamp on models without an align graph). When at least 1 s of the window after it is loud (`WaveformChunking.LoudSeconds` with the
  noise floor of the whole window), the next window starts there, prompted with the window's text (`RecognitionState.Carry`; without the prompt
  the continuation skipped the half-heard word). Toggle `SHARPLIGHT_SPEECH_CONTINUE_END=0`; `SHARPLIGHT_SPEECH_CHUNK_LOG=1` prints each check.
  Test `WhisperMissingEndTests`. Before blaming the engine for a "dropped" last phrase, decode the clip's tail alone: #2871's obama d001
  "and on the streets," was a hallucination (of transformers' timestamped run too), not speech.
- Canary GGUF (#943, `CanaryGgufMapping`, `CanaryGgufParityTests`): transcribe.cpp's `canary` files share the FastConformer encoder / front-end mapping
  with `ParakeetGgufMapping` (its `internal static` helpers). The Mac mini has `~/models/speech-gguf/canary-{1b-v2-{F16,Q8_0},1b-flash-Q8_0,180m-flash-Q8_0,1b-Q8_0}.gguf`
  (canary-1b: the older `canary` prompt format, task slot `-3` in `speech.prompt_template_ids`, #975). Q8_0 transcripts may differ from transcribe.cpp's by a
  near-tie word (ggml multiplies with Q8_0 activations; CPU numerics changes such as #1019's libm-free exp / tanh flip them), so the test allows one word edit in 50
  and `~/models/audio/librispeech-1272-128104-0004.wav` (from hf-internal-testing/librispeech_asr_dummy); `transcribe-cli --backend cpu -l en` gives the reference
  text. NeMo's decoder position table (the GGUF's) interleaves sin / cos, transformers' concatenates them: both right, transformers' conversion permutes
  the decoder's hidden channels to [even | odd] (#974). Never mix the two layouts. NeMo reference: venv `~/venvs/nemo` on fedora-ws (nemo_toolkit 3.0, torch CPU),
  `~/models/nemo/canary-1b-v2.nemo` (also on 9031898e6dc8, with `~/models/hf/canary-1b-v2`); call `model.eval()` again after `transcribe()`, which leaves
  the modules in training mode (dropout), and set `OMP_NUM_THREADS` on a loaded machine (unset: 11 min per clip at load 50). NeMo calls the decoder embedding's
  `forward()` directly, so capture its input by replacing `forward`, not with a module hook. The prompt starts with `▁` for single-SentencePiece
  vocabularies only (#1100); `canary-1b-v2.json` holds NeMo's prompt and ids (`make_canary_fixtures.py`, NeMo + transformers in one venv).
- Nemotron 3.5 ASR streaming GGUFs (#1464, `NemotronAsrGgufParityTests`): transcribe.cpp's file (`parakeet` architecture, `chunked_limited` attention,
  `stt.parakeet.prompt.*`) goes through `ParakeetGgufMapping` (streaming keys via `AddStreaming`, prompt via `AddPrompt` / `SplitPromptInput`), NVIDIA's own
  q8_0 (`asr` architecture: NeMo tensor names, `asr.*` keys, SentencePiece model base64 in `asr.tokenizer.spm_model`) through `NemoAsrGgufMapping`; both import
  to the safetensors release's canonical keys and weight names (`ImportMatchesSafetensors`). transcribe.cpp's `att_context_right` (13) is the offline setting:
  the streaming lookahead is 3 (`ParakeetGgufMapping.StreamingLookahead`, transformers' default, NVIDIA's `train_right_ctx`). NVIDIA's SentencePiece model has
  the language tags (`<en-US>`, ...) as normal pieces; the mapping makes bracketed tags control tokens, as transformers and transcribe.cpp do. The model writes
  `.` `▁` `<en-US>` `▁Next` at every sentence end, so frame recognizers collapse runs of spaces (`FrameSpeechRecognizer.SingleSpaced`; transformers' text keeps
  the double space). The Mac mini has `~/models/hf/nemotron-3.5-asr-streaming-0.6b` and `~/models/speech-gguf/nemotron-3.5-asr-streaming-0.6b{-Q8_0,.q8_0}.gguf`.
  Lookaheads (#2252, docs/benchmarks/2252.md): the checkpoint (`supported_num_lookahead_tokens`) and transcribe.cpp's GGUF (`att_context_size_choices`)
  list the trained lookaheads 0 / 3 / 6 / 13 → `encoder.attention.lookaheads` → encoder config `chunkChoices` (rows); NVIDIA's q8_0 names only 3.
  File transcription runs the longest (`SpeechEncoder.ChunkRows`, transcribe.cpp's offline setting = transformers at 13), live the chunk nearest
  `UpdateInterval` (`ConformerStreamEncoder.ChooseChunkRows`; default 1 s → 14 rows). At 0.32 s chunks the model loses the last word / period of
  recordings that stop right after the speech (transformers, NeMo, transcribe.cpp streaming alike) — padding silence does not fix it. Tests pin
  the chunk with `FrameSpeechRecognizer.FileChunkRows` / `LiveChunkRows` when they compare against lookahead-3 references. Real-time live latency (first word, lag behind the audio, final delay): `bench/LiveStreamBench` + `sweep.sh` (#2870; fedora-blackwell has the Q8_0 GGUF in `~/models/speech-gguf`). fedora-ws has
  `~/models/speech-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf`, transcribe.cpp `fcdf11ce` CPU in `~/src/transcribe.cpp/build-cpu/bin`, and the
  cut FLEURS clips `~/models/audio/fleurs-*-cut.wav` (`NemotronAsrEndingTests`; artifact `models/fleurs-cut-endings-issue-2252.tar.gz`).

- Pocket TTS (#16, docs/model-support.md 12.4): `kyutai/pocket-tts-without-voice-cloning` (public; the gated `kyutai/pocket-tts` 403s for our token) in
  `~/models/tts/pocket-tts` on 68a2a82ba96a, references `tools/make_pocket_tts_reference.py` (TextToSpeech.Tests; venv `~/venvs/pockettts`: pocket-tts 4.0.1 + torch CPU,
  run with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), artifact `models/pocket-tts-ref-issue-16.tar.gz` (into `~/models/tts`). Voices are KV caches written into the step graph's
  states through its `voice_k/v.{layer}` inputs (states belong to one compiled graph). A Mimi decoder slice needs ≥ 32 frames of context to equal a whole decode.
  llama.cpp's GGUF pair (#737, `PocketTtsGgufTests`): `~/models/tts/pocket-tts-gguf` (HEAD bf062c6 `convert_hf_to_gguf.py --outtype f32 [--mmproj]` in `~/venvs/diffusers`,
  `PYTHONPATH=gguf-py`) with `llamacpp-ref/` (`llama-tts --temp 0 -ctk f32 -ctv f32 -fa off`; an f16 KV cache alone moves temperature-0 audio by 0.5 relative RMS, so
  compare frame counts, first frames and loudness, not whole waveforms); artifact `models/pocket-tts-gguf-issue-737.tar.gz` (into `~/models/tts`). Speech gen projectors share `clip` with vision mmprojs: `ClipGgufMapping.ForLayout` routes them,
  `GgufImporter.FindCompanions` finds them beside the text GGUF (`s_genProjectors`; of several pairs in one folder, the projector name sharing the longest prefix).
  Voice cloning (#739, `PocketTtsCloningTests`): the gated `kyutai/pocket-tts` is not readable with our token; the human-approved stand-in is the CC-BY-4.0 re-upload
  `3podi/pocket-tts-complete` (`tts_b6369a24_complete.safetensors` = b6369a24 with the encoder, f16; package config `english_2026-01`) as
  `~/models/tts/pocket-tts-cloning/languages/english_2026-01/model.safetensors` + the public root `tokenizer.json` (Mac mini; artifact `models/pocket-tts-cloning-issue-739.tar.gz`,
  with the reference case `pocket-tts-ref/clone`). The public release zeroes only the SEANet encoder and encoder transformer (speaker projection and downsampling are real), so the
  importer tests the encoder bytes. Reference: `make_pocket_tts_reference.py out text voice.wav seed "" <config.yaml> 10` with a copy of `english_2026-01.yaml` whose
  `weights_path` is a local file without `mimi.quantizer.input_proj.weight` (the package loads strictly). Free running with a cloned voice drifts from the reference after ~20
  frames (f32 rounding amplifies ~10x per 2-3 frames; teacher forced it agrees to 1e-6), so compare early frames and the frame count.
  #1245: the gated repo is now readable with the swarm's HF token (`~/.cache/huggingface/token` on fedora-blackwell); its `languages/english` (= english_2026-10,
  revision db04f0e6, bf16, 32-wide encoder output, `bos_before_voice`) is `~/models/tts/pocket-tts-cloning/languages/english` with reference case `pocket-tts-ref/clone-english`
  (same text / voice / seed, the package's `english.yaml` with a local `weights_path`; this file loads strictly as is), artifact `models/pocket-tts-cloning-english-issue-1245.tar.gz`
  (into `~/models/tts`). `PocketTtsCloningTests` runs both checkpoints (`Variants`).
  `PocketTtsImporter.FormatName` is the kebab-case format id (`pocket-tts`, #1089); the architecture and metadata prefix stay `pockettts` (#739 fixed an import that used the format id).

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
  tiny, refs) and the moshi package in `~/venvs/moshi-pkgs` (torch from `~/venvs/diffusers`). Streaming Mimi (#955): `MimiGraph.BuildEncoderStep` /
  `BuildDecoderStep` + `MimiStream` (states written back by `CacheWrite` at row 0, scalar `state_row`, of rows sliced from the window that read them, so the write
  depends on its readers; keep that pattern for new state updates) + `MimiStepper` (host positions / spans / `fresh`); refs `stream_codes.i32` / `stream_decoded.f32`
  (`make_moshi_reference.py --mimi-only` adds them to an existing reference). Kyutai STT live streams and Kyutai TTS decodes use `MimiStepper` too (#1429): the recognizer owns one encoder stepper (live streams are serialized by its `_gate`; `Open` resets it per window), the synthesizer one decoder stepper that follows one generation at a time (a new generation, or a range before the last one, starts the stream over from the audio delay); `WindowedCodec` on `MoshiConversation` / `MoshiSpeechRecognizer` / `MoshiSpeechSynthesizer` overrides `SHARPLIGHT_MOSHI_WINDOWED_CODEC` per client — tests use it, never the process-wide toggle (Moshi test classes run in parallel). On CPU the one-frame Mimi steps were ~45-90 ms, not per-run overhead but the scalar Conv1d / ConvTranspose1d kernels (strided weight reads); since #1433 both are GEMMs (benchmarks/1433.md) and a decoder step is ~6-7 ms per frame on the M6, close to the windowed decode; what is left is mostly weight traffic (the 33 MB first transposed convolution, the f32 decoder transformer) plus small-op dispatch. Since #1435 the TTS decoder stepper runs up to `StreamFrames` (25) frames per step run (benchmarks/1435.md, ~2 ms per frame on CPU): `MimiStepper.TryCreate(..., frames)` compiles `audio_decode_step` rebuilt for `MoshiAdapter.MimiStepFramesDimension` (`DefinitionFor`; packages store only the one-frame graph), and a graph of several frames also runs fewer (`MimiStream` `partialRuns`: `frame_mask` zeroes padded frames before every ConvTranspose1d so they add nothing to the overlap-add tail, `keep_rows_<rate>_<rows>` inputs pick each state's rows after the valid frames) — one set of states for whole and partial chunks; valid outputs equal the one-frame decoder's because every op is causal. Moshi conversation / STT keep one frame per run (live audio). On the GPU providers a dense ConvTranspose1d of a constant kernel is a GEMM + overlap-add too since #1869 (`LowerConvTranspose1dGemm`: the kernel transposed to [O·K, C] at upload, `convt1d-add` with the bias; `SHARPLIGHT_CONVT1D_GEMM=0` for the direct kernel): the direct kernel was 95 % of Metal's Mimi decode (benchmarks/1869.md: M6 windowed 32 → 1.0, one-frame 8.0 → 1.9, 25-frame 12.6 → 0.5 ms per frame, below the CPU's). `MoshiSpeechSynthesizer.DecodeStepFrames` (internal) switches it per client for tests. fedora-blackwell also has `~/models/s2s/stt-1b-en_fr` (+ `-ref`) and the tiny TTS sets of #930 / #1042 (Mimi hard-linked from `stt-1b-en_fr`) since #1429. 9031898e6dc8 has moshiko + tiny + refs in `~/models/s2s` and the package in
  `~/venvs/moshi` (its own torch; `NO_TORCH_COMPILE=1 ~/venvs/moshi/bin/python -I ...`). fedora-ws has the same set plus `moshika-pytorch-bf16` / `moshika-ref` (#873; `SHARPLIGHT_MOSHI` / `SHARPLIGHT_MOSHI_REF` point `MoshiTests` at another
  release) and the package in `~/venvs/moshi-pkgs` (torch from `~/venvs/diffusers-cuda`; install with `uv pip install --python <venv python> --target ...`, else the
  sentencepiece wheel is for the wrong Python).
  Kyutai's delayed-streams STT (#875, section 45.1): folders with the package's `config.json` (`MoshiConfig`) import through `MoshiImporter`; `dep_q` 0 gives a
  `speech-recognition` model served by `MoshiSpeechRecognizer` (shared helpers in `MoshiStreams`). The Mac mini has `~/models/s2s/stt-1b-en_fr` + `stt-1b-en_fr-ref`
  (`tools/make_moshi_stt_reference.py`, moshi package in `~/venvs/moshi-pkgs`, torch from `~/venvs/diffusers`) and `~/models/audio/jfk.wav`; `MoshiSttTests`; refs artifact `refs/moshi-stt-1b-ref-issue-875.tar.gz` (into `~/models/s2s`). 9031898e6dc8 has `stt-1b-en_fr` and `stt-2.6b-en` (+ `-ref`, made with `~/venvs/moshi`) since #931; both references: artifact `refs/moshi-stt-refs-issue-931.tar.gz` (into `~/models/s2s`). The live test's source is paced by `ObserveLiveStep` (the 2.6b steps slower than real time on a loaded CPU).
  Kyutai TTS (#930, section 45.3): `model_type` `tts` folders give a `speech-synthesis` model (`MoshiTtsGraph` temporal step with cross-attention states, the depformer
  graphs with weight schedule / low-rank / demuxed text, Mimi decoder) served by `MoshiSpeechSynthesizer` (`MoshiTtsMachine` = the package's state machine); voices are
  kyutai/tts-voices files under the release's `voices/` (attachments `voices/<name>.f32`). Tiny model `tools/make-tiny-moshi-tts.py` → `~/models/s2s/tiny-moshi-tts`
  (Mimi hard-linked from `stt-1b-en_fr`), reference `tools/make_moshi_tts_reference.py` → `tiny-moshi-tts-ref`; `MoshiTtsTests` (`SHARPLIGHT_MOSHI_TTS` / `_REF`).
  Real CFG / audio-prefix voices / voice files by path (#1042, section 45.3.1, `MoshiTtsGuidanceTests`): models without a cross condition (tts-0.75b-en-public) get the Mimi
  encoder and take a recording as prefix (`SpeechVoice.FromRecording`, WAV path in `Voice`, a profile's `codes`); without a `cfg` condition guidance is real CFG on a second compiled
  temporal step. Tiny `tiny-moshi-tts-public` / `-nocfg` + refs: artifact `models/tiny-moshi-tts-guidance-issue-1042.tar.gz`; 9031898e6dc8 has the venv `~/venvs/moshi`
  (torch CPU + moshi 0.2.13) and `~/models/s2s/tts-0.75b-en-public`. The reference script needs `n_q` = the model's (it passes config `n_q`).
  The real tts-1.6b-en_fr (#1040, model-support/1040.md): 9031898e6dc8 has `~/models/s2s/tts-1.6b-en_fr` (+ voices) and `tts-1.6b-en_fr-ref` (artifact
  `refs/moshi-tts-1.6b-ref-issue-1040.tar.gz`). Voices also come from a `tts-voices` folder beside the release (the catalog companion); kyutai/tts-voices' expresso / EARS
  sets are CC-BY-NC, so the catalog ships only CC-BY / CC0 voices and the default falls back to `unmute-prod-website/default_voice.wav`. Big Hub files: a single
  connection can stall, 64 curl range requests took ~1 min for the 3.7 GB checkpoint.
  Studio's *Converse* page (#871, `ConversePageViewModel`): live mic streaming through `IAudioRecorder.StartStream` (`CaptureStream`), fakes
  `FakeSpeechConversation` / `FakeAudioStream`; `ConversePageRealTests` runs `~/models/s2s/tiny-moshi` (a stream ends up to one frame before `RespondAsync`'s reply).
