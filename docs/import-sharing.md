# Code shared by the importers (#1528)

The 18 `Sharplight.Import.*` projects (about 108k lines) were audited for logic written more than once (2026-12-04). This
page lists what was found, where the shared copy lives (or will live) and what is still open. Graph-level fusions and
BatchNorm folding are out of scope here (#1526, #1527).

**Rule** (human, 2026-12-04: "we do not want duplicate code"): format-neutral building blocks live in `Sharplight.Core`;
code tied to one file format lives in the project that owns the format and the others reference it; no importer references
another importer only to borrow a helper. Before writing a helper in an importer, look here and in the CLAUDE.md note
"Where shared import code lives".

## Done in #1528

| Duplicate | Copies before | Shared home now | Lines saved |
| --- | --- | --- | --- |
| Decode a stored tensor to f32 (f32 / f16 / bf16 / f64 / ints / FP8 / block types) | `HfTransforms.DecodeF32` (HuggingFace), `WeightConversions.ReadFloats` (Core/Architectures), `DiffusionLoraPatch.Decode` and `Conv3dKernels.Floats` / `F32Bytes` (Diffusers), `TorchWeightNorm.Floats` (PyTorch), `Inkling2DsparkHfMapping.ReadRows` | `Sharplight.Models.WeightValues` (`ReadFloats`, ranged `ReadFloats`, `ToBytes`, `ToF32`, `IsFloat`) | ~150 |
| Lazy f32 conversion / reshape | `HfTransforms.ToF32`, `WeightConversions.ToF32` | `WeightValues.ToF32` | ~20 |
| Generic weight transforms (`Plain`, `Elementwise`, `NormPlusOne`, `ReorderVHeads`) borrowed by AceStep, SeedVr, StableAudio, VoxCpm through HuggingFace's InternalsVisibleTo | `HfTransforms` (HuggingFace) | `Sharplight.Models.WeightTransforms` (Core) | 0 (de-borrowing) |
| weight_norm fold `g·v/‖v‖`, last-axis fold, LSTM bias sum | `HfWeightNormFolding` (HuggingFace) and `TorchWeightNorm.Fold` / `Sum` (PyTorch), same arithmetic | `Sharplight.Models.WeightNormFolding`; `TorchWeightNorm.Fold` / `Sum` are one-line adapters over it | ~60 |
| FP8 (E4M3 / E5M2 / block-scaled E4M3) decoding | `HfFp8Codec` (HuggingFace), needed by Core's decode too | `Sharplight.Tensors.Fp8Codec` | 0 (move) |
| Managed ggml block decoders (Q*_0/1, K-quants, IQ, TQ, MXFP4, NVFP4) | `GgmlBlockDecoder` (Gguf), borrowed by Diffusers | `Sharplight.Tensors.BlockDecoder` | 0 (de-borrowing) |
| GPT-2 `bytes_to_unicode` table | Core `Tokenizers/Bpe/ByteEncoding`, `HfTokenizerTranslator.ByteToUnicode` (Tiktoken / Tekken / Whitespace), `WhisperCppVocabulary.ByteAlphabet`, `DeepseekV41Engram.ByteLevelBytes` (inverse) | `Sharplight.Tokenizers.Bpe.ByteEncoding` (`ByteToChar`, `TryGetByte`) | ~45 |

Verification: weights, attachments and metadata of 15 models hashed through `ModelImporterCatalog` with the `main` build
and with the branch were identical (HF: EnCodec 24 kHz, wav2vec2-base-960h, MusicGen small, MiniCPM-o 2.6 ChatTTS,
tiny Inkling2, tiny Zaya1, tiny Kimi K2.5-VL, tiny DeepSeek-V4, torchao float8wo / int4-f8dyn; Gguf: Parakeet Q8_0;
Diffusers: tiny Wan 2.x, SD 1.5 Q8_0 GGUF; WhisperCpp: ggml-tiny f16 / q5_1).

## Done in #1532

| Duplicate | Copies before | Shared home now | Lines saved |
| --- | --- | --- | --- |
| R1: safetensors reader (`SafetensorsFile` / `SafetensorsTensor` / `SafetensorsCheckpoint`, `OpenTorch`) in Import.HuggingFace, reached by 9 importers through its InternalsVisibleTo (F5Tts and SeedVr only for this) | `Import.HuggingFace/Safetensors*.cs` | new project `Sharplight.Import.Safetensors` (references Core + Import.PyTorch for `OpenTorch`); F5Tts and SeedVr no longer reference Import.HuggingFace, which drops them from its InternalsVisibleTo | 0 (de-borrowing) |
| R2: mmap wrapper (map, view, `AcquirePointer`, dispose guard, symlink-following length) | `Onnx/MappedFile.cs`, `Gguf/GgufFile.cs`, `HuggingFace/SafetensorsFile.cs`, `PyTorch/TorchCheckpointFile.cs`, `WhisperCpp/WhisperCppFile.cs` | `Sharplight.Storage.MappedFile` (Core, internal) | ~120 |
| R3: mapped-range `IWeightSource` | `PyTorch/TorchTensorSource.cs`, `PyTorch/TorchTensorWeightSource.cs`, `Diffusers/TorchWeightSource.cs`, `HuggingFace/SafetensorsWeightSource.cs`, `Onnx/MappedRegionSource.cs` | `Sharplight.Storage.MappedWeightSource` (Core; `exposeFile` keeps the safetensors views' mapping / file range); `TorchCheckpointFile.Source(entry)` / `ToWeightInfo(entry, name)` | ~110 |
| R4: torch dtype → `DataType`, safetensors-or-torch by extension | `Diffusers/TorchCheckpoints.cs`, `HuggingFace/SafetensorsFile.cs` (via the dtype string), `HfHiggsWeights.cs` / `HfVptqModule.cs` (F16/BF16 switches on the dtype string), `Diffusers/CheckpointTensors.cs`, `SeedVr/SeedVrFiles.cs` / `SeedVrImporter.cs`, `SafetensorsCheckpoint`, `Hunyuan3DImporter` | `TorchDType.ToDataType()`, `SafetensorsTensor.Type`, `CheckpointFiles.IsSafetensors` / `IsTorch`, `SafetensorsFile.OpenAny` | ~40 |

Kept on purpose: `SuperResolutionImporter` (`.pt` / `.pth`) and `TripoSrImporter` (`.ckpt`) filter by the extension their release uses before probing
the pickle; that is model identification, not a second checkpoint opener. Behaviour notes: Diffusers and SeedVR2 now treat `.bin` (and SeedVR2
`.ckpt`) like the other PyTorch extensions; a PyTorch file opened through `SafetensorsFile.OpenTorch` reports its real mapping length (was 0).

Verification: weights (SHA-256 + `TryGetPointer` / `TryGetMapping` / `TryGetFileRange` flags), attachments and metadata of 14 imports hashed through
`ModelImporterCatalog` with the #1528 build and with the branch were identical (HF safetensors: tiny Gemma 3 VL, Depth Anything V2 small,
Qwen2.5-Omni 3B; HF PyTorch `.bin`: DiNAT mini; GGUF: Qwen2.5 0.5B Q4_K_M; whisper.cpp ggml-tiny; ONNX: CAM++ (MiniCPM-o 4.5 token2wav);
Diffusers: tiny Wan 2.x / Flux schnell / LTX / SD3 folders, SD 1.5, tiny Flux single-file safetensors and Q8_0 GGUF).

## Done in #1533

| Duplicate | Copies before | Shared home now |
| --- | --- | --- |
| P1: DI registration of torch-checkpoint importers (`AddOptions<TorchCheckpointOptions>` + `IOptions<>.Value` factory) | 12 extensions: AceStep, Chatterbox, CosyVoice, F5Tts (Vocos), Kokoro, SeedVr, Snac, VoxCpm, Xtts, Diffusers, PyTorch (SuperResolution, TripoSR) | internal `AddTorchModelImporter<T>(Func<TorchCheckpointOptions, T>)` in `Import.PyTorch/DependencyInjection/TorchImporterRegistration.cs`; the public `AddXImporter()` names stay |
| P2: dispose-on-failure `owned` list + `catch { foreach Dispose; throw }`, and the single-file `try { ... } catch { file.Dispose(); throw; }` | AceStep, Chatterbox, CosyVoice (+ MiniCPM-o token2wav cloning), SeedVr, StableAudio, VoxCpm, Xtts, Kokoro, F5Tts, Snac, Gguf MiniCPM-o token2wav, HF MiniCPM-o ChatTTS / PocketTts / Moshi / GLiNER / Hunyuan3D / Qwen2.5-Omni talker + token2wav, TripoSR, whisper.cpp | `Sharplight.Models.ImporterScope` (`Own`, `Complete`, `Resources`); model name of a folder `ModelSource.NameFromPath` |
| P3: weight_norm pair loop (fold `<module>.weight_g` / `.parametrizations.weight.original0` with its direction, skip the direction) | Chatterbox and CosyVoice (identical `MapFolded`), VoxCpm, Xtts, Kokoro, Snac, HF Oobleck, MiniCPM-o ChatTTS (its own fold arithmetic), Wav2Vec2 (direction-name rule) | `WeightNormFolding.Pairs` / `AddFolded` / `IsGain` / `IsDirection` (both spellings), `WeightNormPair<T>` |
| P4: torch options boilerplate (`CopyOf` + `StateDictKey` / `AllowPermuted` / `InertModulePrefixes`) | Xtts (3x), SeedVr, Chatterbox, AceStep, Qwen2.5-Omni talker + token2wav, Hunyuan3D, Diffusers, SuperResolution, TripoSR | `TorchCheckpointOptions.With(source, allowPermuted, unwrapStateDict, stateDictKey, inertModulePrefixes)` |
| P5: read a torch tensor in logical order | AceStep, Chatterbox (via double[]), Xtts | `TorchCheckpointFile.ReadLogical(entry)` (over `TorchPermutation`) |
| P6: tokenizer folder without `config.json` (`HfConfig.Parse("{}")` + `AddTo` / `AddFromFile`), `tokenizer.json` existence checks | Chatterbox, VoxCpm, Xtts, PocketTts, MiniCPM-o ChatTTS; checks in Chatterbox, AceStep, PocketTts | `HfTokenizerTranslator.AddWithoutConfig` / `HasTokenizer` |
| P7: ONNX-derived importer probe (exists / `.onnx` / size cap / open / key check / catch / dispose) | SileroVad, Ultralytics | `OnnxProbe.TryProbe` (Import.Onnx); their `Dispose(ModelSource)` copies use `ModelSource.DisposeResources` |

Left on purpose: `StableAudioWeights` folds one named tensor (`mapping.weight_g`) inside its name switch, and the AceStep / StableAudio /
Qwen2.5-Omni talker `HfTokenizerTranslator.AddTo` calls already pass the folder's real `config.json` (no glue to share). The remaining
`File.Exists(Path.Combine(dir, "tokenizer.json"))` checks sit in HF mappings (#1535's area). `HuggingFaceImporter.Open` keeps its own
`owned` list (it has several early returns).

Verification: weights (SHA-256 + pointer / mapping / file-range flags), attachments and metadata of 8 imports hashed through every importer
whose `CanOpen` accepts the path, with the `main` build and with the branch, were identical (Pocket TTS english, tiny Moshi, tiny Moshi TTS,
whisper.cpp ggml-tiny, tiny GLiNER and GLiNER bi-encoder, tiny Qwen2.5-Omni talker and token2wav). Not hashed (no checkpoint on the Mac mini):
AceStep, Chatterbox, CosyVoice, F5-TTS / Vocos, Kokoro, SeedVR2, SNAC, StableAudio, VoxCPM, XTTS, Silero VAD, Ultralytics, Hunyuan3D,
MiniCPM-o ChatTTS / token2wav, wav2vec2, Diffusers `.ckpt`; the shared pieces they now call have unit tests (`Core.Tests` `ImporterHelpersTests`,
`Import.PyTorch.Tests` `ReadLogicalTests` / `TorchCheckpointOptionsTests`, `Import.Onnx.Tests` `OnnxProbeTests`).

## Done in #1535

| Duplicate | Copies before | Shared home now |
| --- | --- | --- |
| C1: JSON scalar getters with fallback (`Int` / `Float` / `Double` / `Bool` / `String`, nullable forms) | ~50 private statics and local functions in ~40 HF mappings / importers, StableAudio, VoxCpm, Diffusers' `JsonConfigExtensions`, HF's `JsonElementExtensions`, `HfPackedBits.Int` / `String` (47 callers) | `JsonElement` extension block in `Sharplight.Models.JsonValues` (Core): `Int` / `IntOrNull`, `Float` (GetSingle), `Double` / `DoubleOrNull`, `Bool` / `BoolOrNull` / `IsTrue`, `String` / `StringOrNull`, `Property`, `ArrayOrEmpty`, `FloatsOrNull`, `Ints` / `Strings` / `IntOrList`, `TypeName`; every read gives the fallback for a non-object element |
| C2: CLIP / ImageNet / 0.5 normalization constants | ~20 HF vision mappings, Core `MultiViewPreparation` / `TriplaneImagePreparation` | `Sharplight.Vision.ImageNormalization` (`ClipMean` / `ClipStd` / `ImageNetMean` / `ImageNetStd` / `Half`; fresh arrays) |
| C3: `image_mean` / `image_std` array readers | 11 private `Floats` / `SettingFloats` | `JsonValues` `FloatsOrNull` (GetSingle; `(float)GetDouble` gave the same floats for every `image_mean` / `image_std` value in the local model set). Each mapping keeps its own lookup order (preprocessor_config.json, processor_config.json, config.json) |
| C4: `model.` prefix stripping / re-rooting | ~25 expressions in HF mappings | `HfNames.StripPrefix` / `TryStripPrefix` / `Reroot` (Import.HuggingFace) |
| C5: per-folder `config.json` reads | 17 private `ReadJson` + 2 inline parse-and-clone blocks in Diffusers | `ComponentFolder.ReadConfig(root, component, file)` over Core `JsonValues.ReadFile(path)`; Qwen2.5-Omni's own index parse uses `SafetensorsCheckpoint.IndexedTensorNames` |

Left as small file-local wrappers on purpose (different semantics): required values with a model-specific error message (DeepSeek-OCR,
Inkling2 DSpark, Mistral3 `VisionInt`), first-present-of-several-keys reads (Kimi, Inkling2, `HfInspector.Int` which also skips
non-positive values), int lists with a fallback (Qwen2.5-Omni token2wav, Qwen3-TTS).

Verification: weights, attachments, paired models and metadata of 63 imports hashed through `ModelImporterCatalog` with the `main` build
(79362e170) and with the branch (after merging #1532) were identical. HF: Qwen3-TTS 0.6B, Moonshine tiny, SAM 2.1 tiny, ColPali 1.3,
tiny Mistral3-VL / InternVL (+RMS) / MiniCPM-V 2.5 + 4.6 / Kimi-VL + K2.5 / LFM2-VL / LFM3-VL / Inkling2 small / Qwen2-VL + Qwen2.5-VL /
Gemma 3 VL / DeepSeek-V4 / Zaya1 / DSpark target / Nemotron 3.5 ASR / Voxtral Realtime / Qwen2.5-Omni speech, ColModernVBert, Voxtral Mini 3B,
Parakeet ultra + CTC 0.6B, Canary 1B v2, GigaAM v3 CTC / RNNT / v4, MusicGen small, Chronos T5 tiny / Chronos-2 / Chronos-Bolt tiny,
MiniCPM-o 2.6 ChatTTS, GLiNER (3 tiny), answerai-colbert-small, GTE-ModernColBERT, Whisper tiny, BiRefNet, TripoSR; quantized: torchao
float8wo / int4-f8dyn / intx-4bit / int8wo, AQLM TinyLlama, EXL3 DeepSeek-V4-Flash cut, Qwen3-8B NVFP4 / FP8, Gemma 4 E4B w4a16
compressed-tensors, Qwen3.8-27B AWQ; Diffusers: tiny Flux schnell + ControlNet, Flux 2, SD3, SD 1.5, Z-Image, CogVideoX 2b / 5b, Wan.
Families without a local checkpoint (Bart, Cohere ASR, CSM, Qwen3-ASR, Florence-2, DA3, ConvNeXt, ResNet, MbConv, GLM-4V, PaddleOCR-VL,
CogVLM, HunyuanVL, GOT-OCR2, DeepSeek-OCR, Eagle3, DFlash, Dia, VoxCPM, Stable Audio, Krea2, Qwen-Image, Chroma, LTX, Mochi, HunyuanVideo)
were checked by an independent diff review for valid-input equivalence.

## Done in #1534 (graph builders)

The importers build no graphs; the builders they feed in `Sharplight.Core/Architectures` repeated small blocks.

| # | Duplicate | Copies before | Shared home now |
| --- | --- | --- | --- |
| G1 | `Linear` / `LayerNorm` / `Conv1d` module wrappers | private `Linear` in AceStep, HiggsAudioCodec, Hunyuan3D, Conformer encoder / ASR, Zapformer, `AudioTowerLayers.Linear`; ~20 LayerNorm wrappers (Da3, Hunyuan3D, Kokoro text, Higgs, SAM / SAM2, Vggt, TripoSR, SwinIR, Wav2Vec2, Stable Audio, Vocos, Chatterbox, MiniCPM-o token2wav, `TowerBlocks` / `DiffusionBlocks` / `SpanScoring.LayerNorm`); Conv1d wrappers in Dac, Higgs, Oobleck, SNAC, `KokoroBlocks.Conv` (Kokoro, Chatterbox), CosyVoice `Causal`, Chatterbox estimator / flow encoder, MiniCPM-o token2wav, Qwen3-TTS codec, Qwen2.5-Omni token2wav; identical 2-D `Conv` / `ConvTranspose` wrappers in Da3, Vggt, SAM2 image encoder, ConvNeXt, RRDBNet | `GraphBuilder` extension members `LinearModule`, `LayerNormModule` (bias when present), `Conv1dModule` (optional bias, symmetric or explicit padding, stride / dilation / groups / pad mode), `Conv2dModule`, `ConvTranspose2dModule` in `Graph/GraphBuilderModules.cs` |
| G2 | Snake epsilon + wrapper; SnakeBeta | `SnakeEpsilon` + wrapper in Dac, Higgs, AudioVaeV2, SNAC; SnakeBeta in Oobleck, Qwen3-TTS codec, Qwen2.5-Omni token2wav | `SnakeActivation.Apply(b, x, alphaName)` (`SnakeActivation.Epsilon`), `ApplyModule`, `ApplyBeta` |
| G3 | Snake residual blocks | `KokoroBlocks.SnakeResBlock` (AdaIN), Chatterbox / CosyVoice (causal) HiFT ResBlock1; the DAC residual unit in Dac, Higgs, Oobleck | `VocoderBlocks.SnakeResBlock` (alpha / conv name formats, pre-activation hook, causal flag), `VocoderBlocks.SnakeResidualUnit` |
| G4 | Hann / Hamming window constants | CosyVoice, Kokoro, Vocos, Chatterbox, WavTokenizer; hand-rolled Hamming in MiniCPM-o token2wav | `VocoderBlocks.HannWindow`, `Window.Hamming` |
| G5 | float[] → constant bytes | `KokoroBlocks.Bytes` (used by 10 graphs) and private copies in Da3, Conformer, DisentangledPositions, WavTokenizer, DETR, RF-DETR, RT-DETR (+ PP-DocLayout), VisionTower, Zapformer | `b.Constant(name, shape, ReadOnlySpan<float>)`, `WeightValues.ToBytes` |
| G6 | f32-only weight readers | MiniCpmoToken2WavVoice, Qwen25OmniToken2Wav (`IWeightSource`), SeedVrTransformerGraphBuilder | `WeightValues.ReadF32(IWeightSource)`, `WeightValues.ReadFloats` |

Graphs keep their nodes, inputs, value ids and constant data; Conv1d nodes may now carry their default attributes explicitly
(`stride` / `dilation` = 1) or drop explicit defaults (`groups` = 1, `pad_mode` = "zeros"), and Qwen2.5-Omni's SnakeBeta multiplies
`alpha · x` instead of `x · alpha`. Left alone: wrappers with model-specific logic (Chronos / T5 / TimesFM / Moirai f32-activation
MatMuls, Gemma 4 / vision-tower clamped linears, Mimi / Encodec / AudioVaeV2 streaming convolutions, 2-D convolutions with weight permutes, fused activations or a bias read first).

## Open (follow-up issues)

Rows are grouped by follow-up issue; each issue lists its files so they can run in parallel.

| # | Duplicate | Copies | Proposed shared home | Est. lines saved | Issue |
| --- | --- | --- | --- | --- | --- |
| N1 | bf16 round-to-nearest-even (NaN handling differs!) | ~11 copies in Core, Cpu, Distributed, HF quant files | `Core/Tensors` `BFloat16` helper | 50-60 | #1536 |
| N2 | E4M3 / E2M1 tables | `HfFpQuantWeights`, `HfFp4Weights`, `HfQuarkFloatWeights`, `Cpu/Quant.Fp8.cs` | `Fp8Codec` | 40-50 | #1536 |
| N3 | span / ranged f16-bf16 decoders | ~14 sites (HF quant, Gguf PrismHadamard / Nvfp4, Onnx OnnxConst, Diffusers LoraCheckpoint, Core synthesizers, HostTensor) | `WeightValues.Decode(type, bytes, span)` | 100-150 | #1536 |
| N4 | managed block decoders vs CPU reference paths | `Tensors/BlockDecoder*.cs`, `Cpu/Quant*.cs` | share reference paths only | unknown | #1536 |
| N5 | RoPE row permutation (interleaved ↔ rotate-half) | Gguf `DecoderGgufMapping` (+ Chameleon, GraniteSwitch), HF `MoshiImporter`, `Mistral3VisionHfMapping` | `RopePermutation` in Core/Models | 30-40 | #1536 |
| N6 | lazy 2-D transpose | Gpt2, OpenClip, CosyVoice ONNX mapping, Dia, VoxCpm2, Zapformer | `WeightTransforms.Transpose2D` | 70-90 | #1536 |

## Checked, no duplication

- Mel filter banks and STFT parameters: one implementation (`SlaneyMelFilterBank`, `HtkMelFilterBank` in
  `Core/Tasks/Audio`); importers only write metadata or ship the filters as attachments.
- Rotary tables: importers copy `rope_theta` into metadata; tables are built in Core.
- GPTQ / AWQ unpacking: one implementation each (Onnx and HF paths are different layouts).
- The GGUF and HF tokenizer paths share only the byte-level table (done above); `GgufMetadataView` and `HfConfig` are typed
  accessors of different file formats.
- `ClipVocabulary.ByteSymbols` (Diffusers) lists the byte symbols in CLIP's vocabulary order, not by byte value; it is not a
  copy of `ByteEncoding`.
