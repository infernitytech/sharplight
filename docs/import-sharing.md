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

Verification: weights, attachments, paired models and metadata of 64 models hashed through `ModelImporterCatalog` with the `main` build
and with the branch: HASHRESULT

## Open (follow-up issues)

Rows are grouped by follow-up issue; each issue lists its files so they can run in parallel.

| # | Duplicate | Copies | Proposed shared home | Est. lines saved | Issue |
| --- | --- | --- | --- | --- | --- |
| R1 | Safetensors reader (`SafetensorsFile` / `Tensor` / `Checkpoint`, `OpenTorch`) lives in HuggingFace; 9 importers reach it through InternalsVisibleTo (F5Tts, SeedVr only for this) | `Import.HuggingFace/Safetensors*.cs` | a small neutral checkpoint project (or Import.PyTorch) every importer may reference | 0 (de-borrowing) | #1532 |
| R2 | mmap file wrapper | `Onnx/MappedFile.cs`, `Gguf/GgufFile.cs`, `HuggingFace/SafetensorsFile.cs`, `PyTorch/TorchCheckpointFile.cs`, `WhisperCpp/WhisperCppFile.cs` | `Core/Storage/MappedFile.cs` | 100-130 | #1532 |
| R3 | torch tensor `IWeightSource` | `PyTorch/TorchTensorSource.cs`, `PyTorch/TorchTensorWeightSource.cs`, `Diffusers/TorchWeightSource.cs` | one class in Import.PyTorch | ~50 | #1532 |
| R4 | torch dtype → `DataType`, open-by-extension | `Diffusers/TorchCheckpoints.cs`, `Diffusers/CheckpointTensors.cs`, `HuggingFace/SafetensorsFile.cs`, `HfHiggsWeights.cs`, `HfVptqModule.cs`, `SeedVr/SeedVrFiles.cs` | `TorchDType.ToDataType()`, one `CheckpointFiles` helper | 60-80 | #1532 |
| P1 | DI registration of torch-checkpoint importers | 10 `DependencyInjection/*ServiceCollectionExtensions.cs` | `AddTorchModelImporter<T>` in Import.PyTorch | 80-120 | #1533 |
| P2 | dispose-on-failure + model name from path | 9 small `*Importer.cs` | `ImporterScope` in Core/Models | 70-90 | #1533 |
| P3 | weight_norm pair loop (gain/direction suffixes) | Chatterbox, CosyVoice, VoxCpm, Xtts, Kokoro, Snac, HF Wav2Vec2 / Oobleck / MiniCPM-o / StableAudio | `WeightNormFolding.Pairs` | 60-80 | #1533 |
| P4 | torch options boilerplate | Xtts (3×), SeedVr, VoxCpm, Chatterbox, AceStep, Qwen2.5-Omni talker, Hunyuan3D, Diffusers | `TorchCheckpointOptions.With(...)` | 60-80 | #1533 |
| P5 | read a torch tensor in logical order | AceStep, Chatterbox, Xtts | `TorchTensorEntry.ReadLogical` | ~30 | #1533 |
| P6 | tokenizer discovery + translator glue | AceStep, StableAudio, Chatterbox, VoxCpm, PocketTts, Qwen2.5-Omni talker, MiniCPM-o | `HfTokenizerTranslator.TryAddFromDirectory` | 40-60 | #1533 |
| P7 | ONNX-derived importer probe | SileroVad, Ultralytics | `OnnxProbe.TryProbe` | ~40 | #1533 |
| G1 | `Linear` / `LayerNorm` / `Conv` module wrappers | >20 private copies in Core/Architectures graph builders | graph-builder extension members | 60-100 | #1534 |
| G2 | Snake epsilon + wrapper | Dac, HiggsAudioCodec, AudioVaeV2, Qwen3TtsCodec, Qwen2.5-Omni token2wav graphs | `SnakeActivation.Apply(b, x, alphaName)` | 20-25 | #1534 |
| G3 | Snake residual unit of vocoders | Kokoro, Chatterbox (CosyVoice), AudioVaeV2, Dac | `VocoderBlocks` | 20-30 | #1534 |
| G4 | Hann / Hamming window constants | CosyVoice, Kokoro, Vocos, Chatterbox, WavTokenizer, MiniCPM-o token2wav | `Window` + one constant helper | 25-30 | #1534 |
| G5 | float[] → constant bytes | `KokoroBlocks.Bytes` and 5 private copies | `WeightValues.ToBytes` / builder overload | 25-30 | #1534 |
| G6 | f32-only weight readers in graph builders | MiniCpmoToken2WavVoice, Qwen25OmniToken2Wav, SeedVrTransformerGraphBuilder | `WeightValues.ReadFloats` | ~20 | #1534 |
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
