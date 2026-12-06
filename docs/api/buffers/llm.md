# Buffer inventory: Core LLM serving and tokenizers (`Tasks/Llm`, `Tokenizers`)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1512. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

Converted in #1512:

- `VisionEncoder.Encode(RgbImage)` returns `PooledBuffer<float>` rented from the model's pool (`TaskLoadOptions.BufferPool`, exposed as
  `VisionEncoder.BufferPool`); the caller disposes it. Internal callers that keep the rows (the serving engine's media cache, the
  single-session `Generator`, embedder / scorer batches) use the internal `EncodeToArray`, since a pooled buffer would only add a copy there;
  `ImagePrompts` holds a split video slice's rows in a pooled buffer and disposes it once its last part is copied out.
- `ITokenizer` gained `Encode(string, IBufferWriter<int>, bool, bool)` and `DecodeBytes(ReadOnlySpan<int>, IBufferWriter<byte>, bool)`
  (default implementations copy the array forms; the byte-level BPE tokenizer encodes through a pooled list straight into the writer, and the
  byte-level / SentencePiece / CLIP / RWKV tokenizers decode straight into it). `TokenBytes(int)` returns a `ReadOnlySpan<byte>` view of the
  vocabulary (computed once per token), so `StreamingDecoder` (the engine's streamed text) copies nothing per token: a token allocates only its
  text (21.8 B per token for the tiny BPE and SentencePiece vocabularies, `TokenizerBufferTests`; SentencePiece pieces allocated a string and a
  byte array per token before). Prompt encoding in `ModelService` keeps the array form: the engine keeps a request's `PromptTokens` for the
  sequence's lifetime (prefix cache, recomputation), so the array is the owner there.

Internal views (not scanned): `IBatchDecoder.Step` returns the step's logits as `IReadOnlyList<Memory<float>>` views of engine buffers, and
`HiddenStates` returns `ReadOnlyMemory<float>`. Both are **borrowed, valid until the next `Step`** (written into `IBatchDecoder`'s XML docs).
Debug builds guard them: the engine wraps each view (`StepViewGuard`), and reading one after the next step throws; Release builds pass them
through untouched. A forked follower's copy of its leader's logits row (`EngineSequence.ForkLogits`) is rented from `BufferPool.Shared`
and returned at the fork, and `Sampler` reuses its probability buffer (it allocated a top-k-sized array per token, the whole vocabulary
without top-k: 128 KB per token at 32k; now 0 B per token, `BorrowedStepViewTests`). The serving sampler (`RequestSampler`) and the
speculators already reuse their buffers.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `AudioData.Bytes` | `ReadOnlyMemory<byte>` | input | caller-supplied media |
| `ChatVideoSampling.FrameIndices(long, int)` | `int[]` | keep | a few frame indices |
| `CompletionRequest.PromptTokens` | `ReadOnlyMemory<int>` | input | caller-supplied prompt |
| `DiffusionBatchDecoder.Denoise(IReadOnlyList<DiffusionSequence>)` | `float[][]` | keep | per-request diffusion result rows, one array per sequence |
| `DiffusionBatchDecoder.Step(IReadOnlyList<SequenceInput>)` | `IReadOnlyList<Memory<float>>` | borrowed | engine logits views, valid until the next Step (IBatchDecoder contract) |
| `DiffusionSequence.Generated` | `ReadOnlyMemory<int>` | borrowed | view of the sequence's token array, valid while the sequence lives |
| `DiffusionSequence.Tokens` | `int[]` | keep | per-sequence token state |
| `DraftHeadPlan.TokenMap` | `int[]?` | keep | load-time vocabulary map |
| `EmbeddingRun.Values` | `ReadOnlyMemory<float>` | input | media embedding rows the caller hands in for one step |
| `EngineSequence.Input` | `int[]` | keep | per-sequence scheduler state |
| `EngineSequence.Prompt` | `int[]` | keep | per-sequence scheduler state |
| `EngineSequence.RawLogits` | `float[]?` | keep | per-sequence scratch, reused across steps |
| `EngineSequence.Replay` | `int[]?` | keep | per-sequence scheduler state |
| `GenerationRequest.PromptLookahead` | `ReadOnlyMemory<int>` | input |  |
| `GenerationRequest.PromptMediaWeights` | `ReadOnlyMemory<bool>` | input |  |
| `GenerationRequest.PromptPositions` | `ReadOnlyMemory<int>` | input |  |
| `GenerationRequest.PromptTokens` | `ReadOnlyMemory<int>` | input | caller-supplied prompt |
| `IBatchDecoder.HiddenStates(int, int)` | `ReadOnlyMemory<float>` | borrowed | engine buffer view, valid until the next Step |
| `IBatchDecoder.Step(IReadOnlyList<SequenceInput>)` | `IReadOnlyList<Memory<float>>` | borrowed | engine logits views, valid until the next Step |
| `IDeviceSamplingDecoder.Step(IReadOnlyList<SequenceInput>, IReadOnlyList<SamplingRow?>, Span<int>, Span<float>)` | `IReadOnlyList<Memory<float>>` | borrowed | engine logits views, valid until the next Step |
| `IMediaEncoder.Encode(IReadOnlyList<MediaContent>)` | `IReadOnlyList<float[]>` | keep | per-request media embeddings, cold path relative to decode |
| `ITokenizer.DecodeBytes(ReadOnlySpan<int>, bool)` | `byte[]` | keep | convenience; hot paths use `DecodeBytes(ReadOnlySpan<int>, IBufferWriter<byte>, bool)` (#1512) |
| `ITokenizer.Encode(string, bool, bool)` | `int[]` | keep | convenience (and the owner of a request's prompt tokens); hot paths use `Encode(string, IBufferWriter<int>, bool, bool)` (#1512) |
| `ITokenizer.TokenBytes(int)` | `ReadOnlySpan<byte>` | borrowed | view of the vocabulary, valid as long as the tokenizer; no copy per token (#1512) |
| `ImageData.Bytes` | `ReadOnlyMemory<byte>` | input | caller-supplied media |
| `ImagePrompts.Encode(IReadOnlyList<MediaContent>)` | `IReadOnlyList<float[]>` | keep | per-request media embeddings, cold path relative to decode |
| `MediaEmbeddingCache.Get(UInt128)` | `float[]?` | borrowed | cached embeddings, the cache owns them; callers do not modify |
| `PromptLayout.Rows(int)` | `float[]?` | keep | per-prompt media rows, built once per request |
| `SequenceInput.Lookahead` | `ReadOnlyMemory<int>` | input |  |
| `SequenceInput.MediaWeights` | `ReadOnlyMemory<bool>` | input |  |
| `SequenceInput.Positions` | `ReadOnlyMemory<int>` | input |  |
| `SequenceInput.Tokens` | `ReadOnlyMemory<int>` | input |  |
| `StepViewGuard.Guard(IReadOnlyList<Memory<float>>)` | `IReadOnlyList<Memory<float>>` | borrowed | debug guard over a step view, valid until the next Step |
| `StepViewGuard.Guard(ReadOnlyMemory<float>)` | `ReadOnlyMemory<float>` | borrowed | debug guard over a step view, valid until the next Step |
| `TextDiffusionGenerator.Generate(ReadOnlySpan<int>, TextGenerationOptions, Action<ReadOnlyMemory<int>>?)` | `int[]` | keep | generated tokens (hundreds); the callback's `ReadOnlyMemory<int>` is borrowed for the call only |
| `TokenMask.Words` | `ReadOnlySpan<uint>` | borrowed | view of the mask's bits; valid while the mask is |
| `TokenizerData.EosIds` | `int[]` | keep | a few ids |
| `TokenizerData.LstripIds` | `int[]?` | keep | vocabulary data, built once |
| `TokenizerData.RstripIds` | `int[]?` | keep | vocabulary data, built once |
| `TokenizerData.Scores` | `float[]?` | keep | vocabulary data, built once |
| `TokenizerData.SingleWordIds` | `int[]?` | keep | vocabulary data, built once |
| `TokenizerData.ToJson()` | `byte[]` | keep | serialization at package write, cold |
| `TokenizerData.TokenTypes` | `int[]?` | keep | vocabulary data, built once |
| `VideoData.Bytes` | `ReadOnlyMemory<byte>` | input | caller-supplied media |
<!-- inventory:end -->
