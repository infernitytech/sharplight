# Buffer inventory: Core LLM serving and tokenizers (`Tasks/Llm`, `Tokenizers`)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1512. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

Internal views with the same problem (not scanned): `IBatchDecoder.Step` returns the step's logits as
`IReadOnlyList<Memory<float>>` views of engine buffers, and `HiddenStates` returns `ReadOnlyMemory<float>`. They are borrowed and valid until the next
`Step`, but no contract says so yet.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `AudioData.Bytes` | `ReadOnlyMemory<byte>` | input | caller-supplied media |
| `ChatVideoSampling.FrameIndices(long, int)` | `int[]` | keep | a few frame indices |
| `CompletionRequest.PromptTokens` | `ReadOnlyMemory<int>` | input | caller-supplied prompt |
| `GenerationRequest.PromptTokens` | `ReadOnlyMemory<int>` | input | caller-supplied prompt |
| `ITokenizer.DecodeBytes(ReadOnlySpan<int>, bool)` | `byte[]` | caller-buffer | per streamed chunk: add `DecodeBytes(ReadOnlySpan<int>, IBufferWriter<byte>, bool)` |
| `ITokenizer.Encode(string, bool, bool)` | `int[]` | caller-buffer | per request: add `Encode(string, IBufferWriter<int>, ...)` (keep the array form as the convenience) |
| `ITokenizer.TokenBytes(int)` | `byte[]` | borrowed | should become a `ReadOnlySpan<byte>` view of the vocabulary (no copy per token) |
| `ImageData.Bytes` | `ReadOnlyMemory<byte>` | input | caller-supplied media |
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
| `VisionEncoder.Encode(RgbImage)` | `float[]` | owner | vision tower rows (tokens x hidden floats, MBs per image): pooled owner |
<!-- inventory:end -->
